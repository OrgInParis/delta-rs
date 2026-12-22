//! Managed tables that are opened with a declared access.
//!
//! A `uc://catalog.schema.table` location opens here if its storage options hold
//! [`UNITY_CATALOG_ACCESS_KEY`]. Unity Catalog alone then decides what the caller can do: it vends
//! storage credentials for exactly the declared access, a storage identity in the options is
//! refused, and every commit goes through the catalog's Delta API. Without the option, the location
//! opens as a table of an unknown kind, see [`UnityCatalogFactory`](crate::UnityCatalogFactory).

use std::collections::HashMap;
use std::str::FromStr as _;
use std::sync::Arc;

use deltalake_core::kernel::Version;
use deltalake_core::logstore::{LogStoreRef, StorageConfig};
use deltalake_core::{DeltaResult, DeltaTableBuilder, DeltaTableError, ensure_table_uri};
use reqwest::Url;
use unity_catalog_delta_client_api::Commit;
use uuid::Uuid;

use crate::catalog_managed::CommitList;
use crate::delta::{
    DeltaCredentialOperation, DeltaLoadTableResponse, DeltaTableReference, DeltaTableType,
    UNITY_CATALOG_ACCESS_KEY, endpoint,
};
use crate::storage_routes::{CatalogStorageRoutes, StorageRouteError, UNITY_STORAGE_ROUTES_KEY};
use crate::{UnityCatalogBuilder, UnityCatalogConfigKey, UnityCatalogError};
use coordinator::TableCoordinator;

pub use create::ManagedDeltaTableCreate;

mod coordinator;
mod create;
#[cfg(test)]
mod tests;
mod updates;

/// Storage options that name an identity of the caller. The catalog vends the only one.
const CALLER_IDENTITY_OPTIONS: [&str; 15] = [
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "AWS_IAM_ROLE_ARN",
    "AWS_IAM_ROLE_SESSION_NAME",
    "AWS_S3_ASSUME_ROLE_ARN",
    "AWS_S3_ROLE_SESSION_NAME",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
    "AWS_ROLE_SESSION_NAME",
    "AWS_FORCE_CREDENTIAL_LOAD",
    "AWS_ACCESS_KEY_ID_DYNAMODB",
    "AWS_SECRET_ACCESS_KEY_DYNAMODB",
    "AWS_SESSION_TOKEN_DYNAMODB",
];

/// A violated rule of the contract between the client, the catalog and a managed table.
#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum CatalogManagedError {
    /// Only managed tables have commits that the catalog ratifies.
    #[error("Unity Catalog returned table type {actual:?}; expected MANAGED")]
    TableType {
        /// Returned table type.
        actual: DeltaTableType,
    },
    /// The identity of a managed table must be a UUID.
    #[error("Unity Catalog returned the table identity {actual:?}, which is not a UUID")]
    InvalidIdentity {
        /// Returned identity.
        actual: String,
    },
    /// The answer for a managed table must hold its latest ratified version.
    #[error("Unity Catalog omitted latest-table-version for a managed table")]
    LatestVersionMissing,
    /// A version of the catalog is negative.
    #[error("Unity Catalog returned invalid {field} version {actual}")]
    InvalidVersion {
        /// Field that holds the version.
        field: &'static str,
        /// Returned version.
        actual: i64,
    },
    /// The catalog's versions are signed.
    #[error("delta-rs version {actual} exceeds the Delta Catalog int64 range")]
    VersionOutOfWireRange {
        /// The version that does not fit.
        actual: Version,
    },
    /// The name refers to another table than the one that was opened.
    #[error("Unity Catalog table identity changed from {expected} to {actual}")]
    TableIdentityChanged {
        /// Identity at open.
        expected: String,
        /// Identity now.
        actual: String,
    },
    /// The table moved after it was opened.
    #[error("Unity Catalog table location changed from {expected} to {actual}")]
    TableLocationChanged {
        /// Location at open.
        expected: String,
        /// Location now.
        actual: String,
    },
    /// The catalog's unpublished commits have a gap.
    #[error("the unpublished commit after version {previous} has version {actual}")]
    CommitGap {
        /// Version before the gap.
        previous: Version,
        /// Version after the gap.
        actual: Version,
    },
    /// The file of an unpublished commit is named by the version and a UUID.
    #[error("the unpublished commit {version} has the file name {file_name:?}")]
    StagedFileName {
        /// Version of the commit.
        version: Version,
        /// Name in the catalog.
        file_name: String,
    },
    /// The catalog's unpublished commits do not end at its latest version.
    #[error("the last unpublished commit has version {last}, but the latest version is {latest}")]
    IncompleteCommits {
        /// Version of the last unpublished commit.
        last: Version,
        /// Latest version of the table.
        latest: Version,
    },
    /// The log holds another commit under a version than the one that the catalog ratified.
    #[error("the published commit {version} differs from the one that Unity Catalog ratified")]
    PublishedCommitDiffers {
        /// Version of the commit.
        version: Version,
    },
    /// The table was opened with `READ` access.
    #[error("a READ Unity Catalog open cannot commit")]
    ReadOnlyCommit,
    /// The commit was not handed over as serialized actions.
    #[error("catalog-managed commits require serialized bytes")]
    InvalidCommitPayload,
    /// The catalog orders commits by their in-commit timestamp.
    #[error("catalog-managed commitInfo must contain inCommitTimestamp")]
    InCommitTimestampMissing,
    /// Neither the commit nor the catalog's state after it could be confirmed.
    #[error("the outcome of the commit is unknown: {source}; reloading the table failed: {reload}")]
    OutcomeUnknown {
        /// Failure of the commit.
        source: Box<UnityCatalogError>,
        /// Failure of the reload.
        reload: Box<UnityCatalogError>,
    },
    /// A commit can hold one action of this kind.
    #[error("catalog-managed commit contains multiple {action} actions")]
    DuplicateAction {
        /// Kind of the action.
        action: &'static str,
    },
    /// The Delta API has no update that clears a comment.
    #[error("Delta Catalog 1.0 cannot represent clearing an existing table comment")]
    CommentRemovalUnsupported,
    /// The Delta API has no update for this system domain.
    #[error("Delta Catalog 1.0 does not support system domain metadata {domain}")]
    DomainUnsupported {
        /// The domain.
        domain: String,
    },
    /// The configuration of a system domain does not have the JSON shape of that domain.
    #[error("Delta domain metadata {domain} is invalid: {source}")]
    InvalidDomainMetadata {
        /// The domain.
        domain: String,
        /// Reason from the JSON decoder.
        #[source]
        source: serde_json::Error,
    },
    /// The storage options name an identity next to the one that the catalog vends.
    #[error("caller-supplied storage identity option {option} is forbidden for uc:// access")]
    CallerStorageIdentity {
        /// The refused option.
        option: String,
    },
    /// The catalog requires a property and leaves its value to the client.
    #[error("Unity Catalog requires a value for property {key}, but neither side supplied one")]
    RequiredPropertyValueMissing {
        /// The property.
        key: String,
    },
    /// The caller asked for another value than the one that the catalog requires.
    #[error("property {key} must equal catalog-required value {expected}, got {actual}")]
    RequiredPropertyConflict {
        /// The property.
        key: String,
        /// Value of the catalog.
        expected: String,
        /// Value of the caller.
        actual: String,
    },
    /// The created table has another identity than its staging table.
    #[error("finalized table identity {actual} does not match staging identity {expected}")]
    FinalizedIdentityMismatch {
        /// Identity of the staging table.
        expected: String,
        /// Identity of the created table.
        actual: String,
    },
    /// The created table has another location than its staging table.
    #[error("finalized table location {actual} does not match staging location {expected}")]
    FinalizedLocationMismatch {
        /// Location of the staging table.
        expected: String,
        /// Location of the created table.
        actual: String,
    },
}

impl From<CatalogManagedError> for UnityCatalogError {
    fn from(error: CatalogManagedError) -> Self {
        Self::Generic {
            source: Box::new(error),
        }
    }
}

impl From<CatalogManagedError> for DeltaTableError {
    fn from(error: CatalogManagedError) -> Self {
        UnityCatalogError::from(error).into()
    }
}

/// What the catalog says about a managed table, from a single answer.
#[derive(Debug)]
struct ManagedTable {
    uuid: String,
    location: String,
    etag: String,
    /// The commits that are not published yet, in ascending order and without a gap.
    commits: CommitList,
}

impl TryFrom<DeltaLoadTableResponse> for ManagedTable {
    type Error = CatalogManagedError;

    fn try_from(load: DeltaLoadTableResponse) -> Result<Self, Self::Error> {
        let metadata = load.metadata;
        if metadata.table_type != DeltaTableType::Managed {
            return Err(CatalogManagedError::TableType {
                actual: metadata.table_type,
            });
        }
        require_uuid(&metadata.table_uuid)?;
        let latest = load
            .latest_table_version
            .ok_or(CatalogManagedError::LatestVersionMissing)?;
        Ok(Self {
            uuid: metadata.table_uuid,
            location: metadata.location,
            etag: metadata.etag,
            commits: unpublished_commits(load.commits, latest)?,
        })
    }
}

/// Order `commits`, and check that they lead to the version `latest` without a gap, each with a
/// file of its own version.
fn unpublished_commits(
    mut commits: Vec<Commit>,
    latest: i64,
) -> Result<CommitList, CatalogManagedError> {
    let max_version = version_from_wire("latest-table-version", latest)?;
    commits.sort_unstable_by_key(|commit| commit.version);
    let mut last = None;
    for commit in &commits {
        let version = version_from_wire("commit", commit.version)?;
        if !is_staged_commit(version, &commit.file_name) {
            return Err(CatalogManagedError::StagedFileName {
                version,
                file_name: commit.file_name.clone(),
            });
        }
        if let Some(previous) = last
            && version != previous + 1
        {
            return Err(CatalogManagedError::CommitGap {
                previous,
                actual: version,
            });
        }
        last = Some(version);
    }
    match last {
        Some(last) if last != max_version => Err(CatalogManagedError::IncompleteCommits {
            last,
            latest: max_version,
        }),
        Some(_) | None => Ok(CommitList {
            commits,
            max_version,
        }),
    }
}

/// Whether `file_name` has the form of [`staged_commit_file`](crate::catalog_managed) for `version`.
fn is_staged_commit(version: Version, file_name: &str) -> bool {
    let name = file_name.rsplit('/').next().unwrap_or(file_name);
    name.strip_prefix(&format!("{version:020}."))
        .and_then(|name| name.strip_suffix(".json"))
        .is_some_and(|identity| Uuid::parse_str(identity).is_ok())
}

fn require_uuid(identity: &str) -> Result<(), CatalogManagedError> {
    match Uuid::parse_str(identity) {
        Ok(_) => Ok(()),
        Err(_) => Err(CatalogManagedError::InvalidIdentity {
            actual: identity.to_owned(),
        }),
    }
}

fn version_from_wire(field: &'static str, actual: i64) -> Result<Version, CatalogManagedError> {
    Version::try_from(actual).map_err(|_| CatalogManagedError::InvalidVersion { field, actual })
}

fn version_to_wire(version: Version) -> Result<i64, CatalogManagedError> {
    i64::try_from(version)
        .map_err(|_| CatalogManagedError::VersionOutOfWireRange { actual: version })
}

/// The access that the storage options declare, if they do.
pub(crate) fn declared_access(
    options: &StorageConfig,
) -> Result<Option<DeltaCredentialOperation>, UnityCatalogError> {
    options
        .raw
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(UNITY_CATALOG_ACCESS_KEY))
        .map(|(_, access)| DeltaCredentialOperation::from_str(access))
        .transpose()
}

/// Open the managed table at `location` with `access` and nothing beyond it.
pub(crate) async fn open_table(
    location: &Url,
    options: &StorageConfig,
    access: DeltaCredentialOperation,
) -> DeltaResult<LogStoreRef> {
    let table = DeltaTableReference::try_from_uri(location.as_str())?;
    let catalog = UnityCatalogBuilder::from_env()
        .try_with_options(options.raw.iter())
        .and_then(UnityCatalogBuilder::build)
        .map_err(UnityCatalogError::from)?;
    let required_endpoints: &[&str] = match access {
        DeltaCredentialOperation::Read => &[endpoint::LOAD_TABLE, endpoint::TABLE_CREDENTIALS],
        DeltaCredentialOperation::ReadWrite => &[
            endpoint::LOAD_TABLE,
            endpoint::TABLE_CREDENTIALS,
            endpoint::UPDATE_TABLE,
        ],
    };
    catalog
        .delta_catalog_config(table.catalog())
        .await?
        .require(required_endpoints)?;

    let managed = ManagedTable::try_from(catalog.load_delta_table(&table).await?)?;
    let vended = catalog
        .delta_table_credentials(&table, access)
        .await?
        .storage_options_for(&managed.location, access)?;
    let storage = storage_at(&managed.location, options, vended.options())?;
    Ok(TableCoordinator::new(Arc::new(catalog), table, access, storage, managed).into_log_store())
}

/// The log store of the storage at `location`. It gives access to files, but cannot commit to a
/// managed table.
fn storage_at(
    location: &str,
    options: &StorageConfig,
    vended_options: &HashMap<String, String>,
) -> DeltaResult<LogStoreRef> {
    let mut storage_options = transport_options(options)?;
    if let Some(routes) = options.raw.get(UNITY_STORAGE_ROUTES_KEY) {
        storage_options.extend(route_options(routes, location).map_err(|error| {
            DeltaTableError::GenericError {
                source: Box::new(error),
            }
        })?);
    }
    storage_options.extend(vended_options.clone());

    let mut builder = DeltaTableBuilder::from_url(ensure_table_uri(location)?)?;
    if let Some(runtime) = &options.runtime {
        builder = builder.with_io_runtime(runtime.clone());
    }
    builder
        .with_storage_options(storage_options)
        .build_storage()
}

fn route_options(
    routes: &str,
    location: &str,
) -> Result<HashMap<String, String>, StorageRouteError> {
    let location = Url::parse(location).map_err(|_| StorageRouteError::Root)?;
    let routes = CatalogStorageRoutes::decode(routes)?;
    Ok(routes.for_location(&location)?.options())
}

/// The options that describe the transport to the storage: neither those of the catalog client nor
/// an identity.
fn transport_options(
    options: &StorageConfig,
) -> Result<HashMap<String, String>, CatalogManagedError> {
    let mut transport = HashMap::new();
    for (key, value) in &options.raw {
        let is_for_catalog = key.eq_ignore_ascii_case(UNITY_CATALOG_ACCESS_KEY)
            || key.eq_ignore_ascii_case(UNITY_STORAGE_ROUTES_KEY)
            || UnityCatalogConfigKey::from_str(key).is_ok();
        if is_for_catalog {
            continue;
        }
        if CALLER_IDENTITY_OPTIONS
            .iter()
            .any(|identity| key.eq_ignore_ascii_case(identity))
        {
            return Err(CatalogManagedError::CallerStorageIdentity {
                option: key.clone(),
            });
        }
        transport.insert(key.clone(), value.clone());
    }
    Ok(transport)
}
