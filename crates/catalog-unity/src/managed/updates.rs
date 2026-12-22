//! The changes in a Delta commit that Unity Catalog also keeps as attributes of the table.

use std::collections::HashMap;

use deltalake_core::DeltaResult;
use deltalake_core::kernel::{Action, CommitInfo, DomainMetadata, Metadata, Protocol};
use serde::de::DeserializeOwned;

use super::CatalogManagedError;
use crate::delta::{DeltaDomainMetadataUpdates, DeltaProtocol, DeltaTableUpdate};

const CLUSTERING_DOMAIN: &str = "delta.clustering";
const ROW_TRACKING_DOMAIN: &str = "delta.rowTracking";
/// Delta reserves the domains below this prefix for itself.
const SYSTEM_DOMAIN_PREFIX: &str = "delta.";

/// The actions of one commit that concern the catalog.
#[derive(Debug, Default)]
pub(super) struct CommitActions<'a> {
    pub(super) commit_info: Option<&'a CommitInfo>,
    pub(super) protocol: Option<&'a Protocol>,
    pub(super) metadata: Option<&'a Metadata>,
    /// The updates for the domains that the catalog keeps.
    pub(super) domains: Vec<DeltaTableUpdate>,
}

impl<'a> CommitActions<'a> {
    pub(super) fn try_new(actions: &'a [Action]) -> Result<Self, CatalogManagedError> {
        let mut commit = Self::default();
        let mut domains = Vec::new();
        for action in actions {
            match action {
                Action::CommitInfo(info) => set_once(&mut commit.commit_info, info, "commitInfo")?,
                Action::Protocol(protocol) => {
                    set_once(&mut commit.protocol, protocol, "protocol")?;
                }
                Action::Metadata(metadata) => {
                    set_once(&mut commit.metadata, metadata, "metadata")?;
                }
                Action::DomainMetadata(domain) => domains.push(domain),
                // Files and transaction identifiers stay in the Delta log. `Action` is
                // non-exhaustive, so an action of a later kind also ends here.
                _ => {}
            }
        }
        commit.domains = domain_updates(&domains)?;
        Ok(commit)
    }

    /// Whether the commit changes an attribute that the catalog keeps.
    pub(super) fn changes_table(&self) -> bool {
        self.protocol.is_some() || self.metadata.is_some() || !self.domains.is_empty()
    }
}

fn set_once<'a, T>(
    slot: &mut Option<&'a T>,
    value: &'a T,
    action: &'static str,
) -> Result<(), CatalogManagedError> {
    match slot.replace(value) {
        None => Ok(()),
        Some(_) => Err(CatalogManagedError::DuplicateAction { action }),
    }
}

/// The updates that turn `previous` into `metadata`.
///
/// The properties are compared with those of the previous Delta metadata. The catalog's own list
/// would not do, because it also holds properties that only the server can change.
pub(super) fn metadata_updates(
    previous: &Metadata,
    metadata: &Metadata,
) -> DeltaResult<Vec<DeltaTableUpdate>> {
    let mut updates = vec![
        DeltaTableUpdate::SetColumns {
            columns: metadata.parse_schema()?.into(),
        },
        DeltaTableUpdate::SetPartitionColumns {
            partition_columns: metadata.partition_columns().to_vec(),
        },
    ];
    match (previous.description(), metadata.description()) {
        (Some(_), None) => return Err(CatalogManagedError::CommentRemovalUnsupported.into()),
        (before, Some(comment)) if before != Some(comment) => {
            updates.push(DeltaTableUpdate::SetTableComment {
                comment: comment.to_owned(),
            });
        }
        (_, Some(_)) | (None, None) => {}
    }

    let properties: HashMap<String, String> = metadata
        .configuration()
        .iter()
        .filter(|(key, value)| previous.configuration().get(*key) != Some(*value))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    if !properties.is_empty() {
        updates.push(DeltaTableUpdate::SetProperties {
            updates: properties,
        });
    }
    let removals: Vec<String> = previous
        .configuration()
        .keys()
        .filter(|key| !metadata.configuration().contains_key(*key))
        .cloned()
        .collect();
    if !removals.is_empty() {
        updates.push(DeltaTableUpdate::RemoveProperties { removals });
    }
    Ok(updates)
}

/// The updates for the system domains among `domains`.
///
/// The Delta API has no place for the domains of applications. They stay in the Delta log, which
/// is where they are read.
fn domain_updates(
    domains: &[&DomainMetadata],
) -> Result<Vec<DeltaTableUpdate>, CatalogManagedError> {
    let mut set = DeltaDomainMetadataUpdates::default();
    let mut removed = Vec::new();
    for domain in domains {
        match domain.domain.as_str() {
            CLUSTERING_DOMAIN | ROW_TRACKING_DOMAIN if domain.removed => {
                removed.push(domain.domain.clone());
            }
            CLUSTERING_DOMAIN => set.clustering = Some(domain_configuration(domain)?),
            ROW_TRACKING_DOMAIN => set.row_tracking = Some(domain_configuration(domain)?),
            name if name.starts_with(SYSTEM_DOMAIN_PREFIX) => {
                return Err(CatalogManagedError::DomainUnsupported {
                    domain: domain.domain.clone(),
                });
            }
            _ => {}
        }
    }
    let mut updates = Vec::new();
    if set != DeltaDomainMetadataUpdates::default() {
        updates.push(DeltaTableUpdate::SetDomainMetadata { updates: set });
    }
    if !removed.is_empty() {
        updates.push(DeltaTableUpdate::RemoveDomainMetadata { domains: removed });
    }
    Ok(updates)
}

fn domain_configuration<T: DeserializeOwned>(
    domain: &DomainMetadata,
) -> Result<T, CatalogManagedError> {
    serde_json::from_str(&domain.configuration).map_err(|source| {
        CatalogManagedError::InvalidDomainMetadata {
            domain: domain.domain.clone(),
            source,
        }
    })
}

/// `protocol` as the Delta API writes it.
pub(super) fn protocol_to_wire(protocol: &Protocol) -> DeltaProtocol {
    let names = |features: &[_]| features.iter().map(ToString::to_string).collect();
    DeltaProtocol {
        min_reader_version: protocol.min_reader_version(),
        min_writer_version: protocol.min_writer_version(),
        reader_features: protocol.reader_features().map(names),
        writer_features: protocol.writer_features().map(names),
    }
}
