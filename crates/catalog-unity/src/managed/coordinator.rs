//! Commits to a managed table through the Delta API of Unity Catalog.

use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use deltalake_core::DeltaResult;
use deltalake_core::kernel::transaction::TransactionError;
use deltalake_core::kernel::{Snapshot, Version};
use deltalake_core::logstore::object_store::{
    Error as ObjectStoreError, ObjectStoreExt as _, PutMode,
};
use deltalake_core::logstore::{
    CommitOrBytes, CommitResponse, Committer, LogStoreRef, ObjectStoreRef, PayloadKind,
    commit_uri_from_version, get_actions,
};
use tracing::warn;
use unity_catalog_delta_client_api::Commit;
use uuid::Uuid;

use super::updates::{CommitActions, metadata_updates, protocol_to_wire};
use super::{CatalogManagedError, ManagedTable, version_from_wire, version_to_wire};
use crate::catalog_managed::{
    CatalogManagedLogStore, CommitCoordinator, CommitList, classify_attempt, staged_commit_file,
    staged_commit_path,
};
use crate::delta::{
    DeltaCredentialOperation, DeltaTableReference, DeltaTableRequirement, DeltaTableUpdate,
    DeltaUpdateTableRequest,
};
use crate::{UnityCatalog, UnityCatalogError};

/// The catalog's answer when it holds as many unpublished commits as it accepts.
const TOO_MANY_UNPUBLISHED_COMMITS: &str = "ResourceExhaustedException";

/// Reads and extends the ratified commits of one managed table, with the access that the table was
/// opened with.
///
/// [`UnityCommitCoordinator`](crate::catalog_managed::UnityCommitCoordinator) cannot do this. The
/// client that it uses has no updates for the metadata and the protocol of a table, and it drops
/// the HTTP status of a refused commit.
#[derive(Debug, Clone)]
pub(super) struct TableCoordinator {
    catalog: Arc<UnityCatalog>,
    table: DeltaTableReference,
    access: DeltaCredentialOperation,
    /// Access to the files of the table. Its own commits are not used.
    storage: LogStoreRef,
    uuid: String,
    location: String,
}

impl TableCoordinator {
    pub(super) fn new(
        catalog: Arc<UnityCatalog>,
        table: DeltaTableReference,
        access: DeltaCredentialOperation,
        storage: LogStoreRef,
        managed: ManagedTable,
    ) -> Self {
        Self {
            catalog,
            table,
            access,
            storage,
            uuid: managed.uuid,
            location: managed.location,
        }
    }

    pub(super) fn into_log_store(self) -> LogStoreRef {
        Arc::new(CatalogManagedLogStore::new(
            self.storage.object_store(),
            self.storage.root_object_store(),
            self.storage.config().clone(),
            Arc::new(self),
        ))
    }

    /// The current state of the table that was opened. Fails if its name refers to another table.
    async fn load(&self) -> Result<ManagedTable, UnityCatalogError> {
        let managed = ManagedTable::try_from(self.catalog.load_delta_table(&self.table).await?)?;
        if managed.uuid != self.uuid {
            return Err(CatalogManagedError::TableIdentityChanged {
                expected: self.uuid.clone(),
                actual: managed.uuid,
            }
            .into());
        }
        if managed.location != self.location {
            return Err(CatalogManagedError::TableLocationChanged {
                expected: self.location.clone(),
                actual: managed.location,
            }
            .into());
        }
        Ok(managed)
    }

    async fn update(
        &self,
        requirements: Vec<DeltaTableRequirement>,
        updates: Vec<DeltaTableUpdate>,
    ) -> Result<(), UnityCatalogError> {
        let request = DeltaUpdateTableRequest {
            requirements,
            updates,
        };
        self.catalog
            .update_delta_table(&self.table, &request)
            .await
            .map(|_| ())
    }

    fn same_table(&self) -> DeltaTableRequirement {
        DeltaTableRequirement::AssertTableUuid {
            uuid: self.uuid.clone(),
        }
    }

    /// What the catalog must confirm to ratify `version`, or `None` if the table has this version
    /// already. A commit that changes the table must not overwrite the change of another client,
    /// so it also names the state that it follows.
    async fn requirements(
        &self,
        version: Version,
        changes_table: bool,
    ) -> Result<Option<Vec<DeltaTableRequirement>>, TransactionError> {
        let mut requirements = vec![self.same_table()];
        if changes_table {
            let managed = self.load().await.map_err(commit_failed)?;
            if version != managed.commits.max_version + 1 {
                return Ok(None);
            }
            requirements.push(DeltaTableRequirement::AssertEtag { etag: managed.etag });
        }
        Ok(Some(requirements))
    }

    /// The updates for the attributes that `commit` changes, as the commit of `version`.
    async fn table_updates(
        &self,
        version: Version,
        commit: CommitActions<'_>,
    ) -> Result<Vec<DeltaTableUpdate>, TransactionError> {
        let mut updates = Vec::new();
        if let Some(protocol) = commit.protocol {
            updates.push(DeltaTableUpdate::SetProtocol {
                protocol: protocol_to_wire(protocol),
            });
        }
        if let Some(metadata) = commit.metadata {
            let log_store = self.clone().into_log_store();
            let previous = Snapshot::try_new(log_store.as_ref(), version.checked_sub(1))
                .await
                .map_err(commit_failed)?;
            updates.extend(metadata_updates(previous.metadata(), metadata).map_err(commit_failed)?);
        }
        updates.extend(commit.domains);
        Ok(updates)
    }

    /// Write the commit where the catalog can ratify it. No reader sees it before that.
    async fn stage(
        &self,
        version: Version,
        timestamp: i64,
        bytes: Bytes,
    ) -> Result<Commit, TransactionError> {
        let (file_name, path) = staged_commit_file(version, Uuid::new_v4());
        let store = self.storage.object_store();
        store.put(&path, bytes.into()).await?;
        let file = store.head(&path).await?;
        Ok(Commit::new(
            version_to_wire(version).map_err(commit_failed)?,
            timestamp,
            file_name,
            file.size as i64,
            file.last_modified.timestamp_millis(),
        ))
    }

    /// Find out what became of the commit in `file_name`, after the catalog refused it or did not
    /// answer. The staged file stays, because the catalog may have ratified it.
    async fn outcome(
        &self,
        version: Version,
        file_name: &str,
        txn_id: Option<&str>,
        failure: UnityCatalogError,
    ) -> Result<CommitResponse, TransactionError> {
        let managed = match self.load().await {
            Ok(managed) => managed,
            Err(reload) => {
                return Err(commit_failed(CatalogManagedError::OutcomeUnknown {
                    source: Box::new(failure),
                    reload: Box::new(reload),
                }));
            }
        };
        let store = self.storage.object_store();
        classify_attempt(store.as_ref(), version, file_name, txn_id, &managed.commits)
            .await
            .ok_or_else(|| commit_failed(failure))
    }
}

#[async_trait]
impl Committer for TableCoordinator {
    async fn commit(
        &self,
        version: Version,
        payload: CommitOrBytes,
    ) -> Result<CommitResponse, TransactionError> {
        if self.access != DeltaCredentialOperation::ReadWrite {
            return Err(commit_failed(CatalogManagedError::ReadOnlyCommit));
        }
        let CommitOrBytes::LogBytes(bytes) = payload else {
            return Err(commit_failed(CatalogManagedError::InvalidCommitPayload));
        };
        let actions = get_actions(version, &bytes).map_err(commit_failed)?;
        let commit = CommitActions::try_new(&actions).map_err(commit_failed)?;
        let info = commit.commit_info;
        let timestamp = info
            .and_then(|info| info.in_commit_timestamp)
            .ok_or_else(|| commit_failed(CatalogManagedError::InCommitTimestampMissing))?;
        let txn_id = info.and_then(|info| info.txn_id.as_deref());

        let changes_table = commit.changes_table();
        let Some(requirements) = self.requirements(version, changes_table).await? else {
            return Ok(CommitResponse::Conflict { version });
        };
        let mut updates = self.table_updates(version, commit).await?;
        let staged = self.stage(version, timestamp, bytes).await?;
        updates.push(DeltaTableUpdate::AddCommit {
            commit: staged.clone(),
        });

        let mut result = self.update(requirements, updates.clone()).await;
        if result
            .as_ref()
            .is_err_and(|failure| failure.delta_error_type() == Some(TOO_MANY_UNPUBLISHED_COMMITS))
        {
            warn!(
                version,
                "publishing commits, because the catalog accepts no further one"
            );
            self.publish(&self.storage.object_store(), version.saturating_sub(1))
                .await
                .map_err(commit_failed)?;
            // The publication is a change of the table for the catalog, so its etag can be another
            // one now. If the table has the version already, it can be this commit: the catalog
            // refuses a repeated request as well.
            if let Some(requirements) = self.requirements(version, changes_table).await? {
                result = self.update(requirements, updates).await;
            }
        }
        match result {
            Ok(()) => Ok(CommitResponse::Committed),
            Err(failure) => {
                self.outcome(version, &staged.file_name, txn_id, failure)
                    .await
            }
        }
    }

    async fn abort(
        &self,
        _version: Version,
        _payload: CommitOrBytes,
    ) -> Result<(), TransactionError> {
        // The catalog may have ratified a commit although its answer was lost, so the staged file
        // can be the only copy of a valid commit.
        Ok(())
    }

    fn payload_kind(&self) -> PayloadKind {
        PayloadKind::Bytes
    }
}

#[async_trait]
impl CommitCoordinator for TableCoordinator {
    fn table_uuid(&self) -> &str {
        &self.uuid
    }

    async fn get_commits(&self) -> DeltaResult<CommitList> {
        Ok(self.load().await?.commits)
    }

    async fn publish(&self, store: &ObjectStoreRef, up_to: Version) -> DeltaResult<()> {
        let mut published = None;
        for commit in self.load().await?.commits.commits {
            let version = version_from_wire("commit", commit.version)?;
            if version > up_to {
                break;
            }
            publish_commit(store, version, &commit).await?;
            published = Some(commit.version);
        }
        let Some(latest_published_version) = published else {
            return Ok(());
        };
        self.update(
            vec![self.same_table()],
            vec![DeltaTableUpdate::SetLatestBackfilledVersion {
                latest_published_version,
            }],
        )
        .await?;
        Ok(())
    }
}

/// Copy a ratified commit to the place where readers without the catalog look for it.
async fn publish_commit(
    store: &ObjectStoreRef,
    version: Version,
    commit: &Commit,
) -> DeltaResult<()> {
    let staged = store.get(&staged_commit_path(&commit.file_name)?).await?;
    let staged = staged.bytes().await?;
    let path = commit_uri_from_version(Some(version));
    match store
        .put_opts(&path, staged.clone().into(), PutMode::Create.into())
        .await
    {
        Ok(_) => Ok(()),
        Err(ObjectStoreError::AlreadyExists { .. }) => {
            if store.get(&path).await?.bytes().await? == staged {
                Ok(())
            } else {
                Err(CatalogManagedError::PublishedCommitDiffers { version }.into())
            }
        }
        Err(error) => Err(error.into()),
    }
}

fn commit_failed(source: impl std::error::Error + Send + Sync + 'static) -> TransactionError {
    TransactionError::LogStoreError {
        msg: String::from("Unity Catalog managed commit failed"),
        source: Box::new(source),
    }
}
