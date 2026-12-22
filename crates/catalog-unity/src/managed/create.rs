//! Creation of managed tables through a staging table of Unity Catalog.

use std::collections::HashMap;
use std::sync::Arc;

use deltalake_core::kernel::transaction::PROTOCOL;
use deltalake_core::kernel::{
    Action, CommitInfo, Protocol, StructType, TableFeatures, protocol_with_table_features,
};
use deltalake_core::logstore::StorageConfig;
use deltalake_core::operations::create::CreateBuilder;
use deltalake_core::{DeltaResult, DeltaTable, crate_version};

use super::coordinator::TableCoordinator;
use super::updates::protocol_to_wire;
use super::{CatalogManagedError, ManagedTable, require_uuid, storage_at};
use crate::delta::{
    DeltaCreateTableRequest, DeltaCredentialOperation, DeltaCredentialsResponse, DeltaProtocol,
    DeltaTableReference, DeltaTableType, endpoint,
};
use crate::{UnityCatalog, UnityCatalogError};

/// A managed table to create.
#[derive(Debug, Clone)]
pub struct ManagedDeltaTableCreate {
    table: DeltaTableReference,
    schema: StructType,
    partition_columns: Vec<String>,
    properties: HashMap<String, String>,
    table_features: Vec<TableFeatures>,
    comment: Option<String>,
}

impl ManagedDeltaTableCreate {
    /// The catalog adds the protocol and the properties that it requires, and decides whether the
    /// name is valid.
    pub fn new(
        table: DeltaTableReference,
        schema: StructType,
        partition_columns: Vec<String>,
        properties: HashMap<String, String>,
        comment: Option<String>,
    ) -> Self {
        Self {
            table,
            schema,
            partition_columns,
            properties,
            table_features: Vec::new(),
            comment,
        }
    }

    /// Set the features that the table has next to those that the catalog requires.
    pub fn with_table_features(
        mut self,
        features: impl IntoIterator<Item = TableFeatures>,
    ) -> Self {
        self.table_features = features.into_iter().collect();
        self
    }

    /// The name of the table.
    pub fn table(&self) -> &DeltaTableReference {
        &self.table
    }
}

impl UnityCatalog {
    /// Create a managed table and open it for writing.
    ///
    /// The catalog allocates a staging table, [`CreateBuilder`] writes version zero to its
    /// location, and the catalog then creates the table from it.
    pub async fn create_managed_delta_table(
        self: &Arc<Self>,
        request: ManagedDeltaTableCreate,
        storage_config: &StorageConfig,
    ) -> DeltaResult<DeltaTable> {
        self.delta_catalog_config(request.table.catalog())
            .await?
            .require(&[
                endpoint::CREATE_STAGING_TABLE,
                endpoint::CREATE_TABLE,
                endpoint::STAGING_CREDENTIALS,
                endpoint::LOAD_TABLE,
                endpoint::TABLE_CREDENTIALS,
                endpoint::UPDATE_TABLE,
            ])?;

        let staging = self.create_delta_staging_table(&request.table).await?;
        if staging.table_type != DeltaTableType::Managed {
            return Err(CatalogManagedError::TableType {
                actual: staging.table_type,
            }
            .into());
        }
        require_uuid(&staging.table_id)?;
        let properties = required_properties(request.properties, &staging.required_properties)?;
        let protocol = protocol_with_table_features(
            protocol_from_wire(&staging.required_protocol)?,
            &request.table_features,
        );
        PROTOCOL.can_write_to_protocol(&protocol)?;

        let access = DeltaCredentialOperation::ReadWrite;
        let vended = DeltaCredentialsResponse {
            storage_credentials: staging.storage_credentials,
        };
        let vended = match vended.storage_options_for(&staging.location, access) {
            Ok(vended) => vended,
            Err(_) => self
                .delta_staging_credentials(&staging.table_id)
                .await?
                .storage_options_for(&staging.location, access)?,
        };
        let storage = storage_at(&staging.location, storage_config, vended.options())?;

        let timestamp = chrono::Utc::now().timestamp_millis();
        let commit_info = CommitInfo {
            timestamp: Some(timestamp),
            in_commit_timestamp: Some(timestamp),
            operation: Some(String::from("CREATE TABLE")),
            engine_info: Some(format!("delta-rs:{}", crate_version())),
            ..CommitInfo::default()
        };
        let mut create = CreateBuilder::new()
            .with_table_name(request.table.table())
            .with_log_store(storage.clone())
            .with_columns(request.schema.fields().cloned())
            .with_partition_columns(request.partition_columns)
            .with_configuration(
                properties
                    .into_iter()
                    .map(|(property, value)| (property, Some(value))),
            )
            .with_raise_if_key_not_exists(false)
            .with_actions([Action::Protocol(protocol), Action::CommitInfo(commit_info)]);
        if let Some(comment) = &request.comment {
            create = create.with_comment(comment.clone());
        }
        let created = create.commit_new_table_without_load().await?;

        let create_request = DeltaCreateTableRequest {
            name: request.table.table().to_owned(),
            location: staging.location.clone(),
            table_type: DeltaTableType::Managed,
            comment: request.comment,
            columns: created.metadata().parse_schema()?.into(),
            partition_columns: created.metadata().partition_columns().to_vec(),
            protocol: protocol_to_wire(created.protocol()),
            properties: created.metadata().configuration().clone(),
            last_commit_timestamp_ms: timestamp,
        };
        let managed = self.finalize(&request.table, &create_request).await?;
        require_allocation(&staging.table_id, &staging.location, &managed)?;

        let log_store =
            TableCoordinator::new(self.clone(), request.table, access, storage, managed)
                .into_log_store();
        let mut table = DeltaTable::new(log_store);
        table.load().await?;
        Ok(table)
    }

    /// Create the table from its staging table. If the catalog does not confirm it, the table may
    /// exist nevertheless.
    async fn finalize(
        &self,
        table: &DeltaTableReference,
        request: &DeltaCreateTableRequest,
    ) -> Result<ManagedTable, UnityCatalogError> {
        let load = match self.create_delta_table(table, request).await {
            Ok(load) => load,
            Err(failure) => match self.load_delta_table(table).await {
                Ok(load) => load,
                Err(reload) => {
                    return Err(CatalogManagedError::OutcomeUnknown {
                        source: Box::new(failure),
                        reload: Box::new(reload),
                    }
                    .into());
                }
            },
        };
        Ok(ManagedTable::try_from(load)?)
    }
}

/// The caller's properties together with those that the catalog requires.
fn required_properties(
    mut properties: HashMap<String, String>,
    required: &HashMap<String, Option<String>>,
) -> Result<HashMap<String, String>, CatalogManagedError> {
    for (key, required) in required {
        match (properties.get(key), required) {
            (Some(actual), Some(expected)) if actual != expected => {
                return Err(CatalogManagedError::RequiredPropertyConflict {
                    key: key.clone(),
                    expected: expected.clone(),
                    actual: actual.clone(),
                });
            }
            (_, Some(expected)) => {
                properties.insert(key.clone(), expected.clone());
            }
            (Some(_), None) => {}
            (None, None) => {
                return Err(CatalogManagedError::RequiredPropertyValueMissing { key: key.clone() });
            }
        }
    }
    Ok(properties)
}

fn protocol_from_wire(protocol: &DeltaProtocol) -> DeltaResult<Protocol> {
    Ok(serde_json::from_value(serde_json::json!({
        "minReaderVersion": protocol.min_reader_version,
        "minWriterVersion": protocol.min_writer_version,
        "readerFeatures": protocol.reader_features,
        "writerFeatures": protocol.writer_features,
    }))?)
}

/// Check that the catalog created the table that this client wrote. Another client can have taken
/// the name in the meantime.
fn require_allocation(
    table_id: &str,
    location: &str,
    managed: &ManagedTable,
) -> Result<(), CatalogManagedError> {
    if managed.uuid != table_id {
        return Err(CatalogManagedError::FinalizedIdentityMismatch {
            expected: table_id.to_owned(),
            actual: managed.uuid.clone(),
        });
    }
    if managed.location.trim_end_matches('/') != location.trim_end_matches('/') {
        return Err(CatalogManagedError::FinalizedLocationMismatch {
            expected: location.to_owned(),
            actual: managed.location.clone(),
        });
    }
    Ok(())
}
