//! Changes of the attributes of a table that the catalog also keeps.

use deltalake_core::kernel::{MetadataExt as _, TableFeatures};
use deltalake_core::operations::update_table_metadata::TableMetadataUpdate;

use super::updates::metadata_updates;
use super::*;

fn names(updates: &[Value]) -> Vec<&str> {
    updates
        .iter()
        .map(|update| update["action"].as_str().unwrap())
        .collect()
}

/// The names of the updates that come from the metadata of a commit.
///
/// Some operations also write the protocol of the table again. Whether they do is random, because
/// they compare its lists of features after these went through a set.
fn names_for_metadata(updates: &[Value]) -> Vec<&str> {
    let mut names = names(updates);
    names.retain(|name| *name != "set-protocol");
    names
}

fn sorted(mut names: Value) -> Value {
    let list = names.as_array_mut().unwrap();
    list.sort_unstable_by_key(ToString::to_string);
    names
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_catalog_gets_new_columns_with_the_commit() {
    let (server, table) = Server::with_table().await;
    let etag = server.state().etag;
    let name = StructField::new("name", DataType::STRING, true);
    let table = table.add_columns().with_fields([name]).await.unwrap();
    assert_eq!(table.version(), Some(1));
    let columns = json!({"type": "struct", "fields": [
        {"name": "id", "type": "long", "nullable": true, "metadata": {}},
        {"name": "name", "type": "string", "nullable": true, "metadata": {}},
    ]});
    {
        let state = server.state();
        assert_eq!(state.attributes["columns"], columns);
        // The change must follow the state of the table that it was compared with.
        let changes = state.changes();
        let (requirements, updates) = &changes[0];
        assert_eq!(
            *requirements,
            json!([
                {"type": "assert-table-uuid", "uuid": TABLE_ID},
                {"type": "assert-etag", "etag": etag.to_string()},
            ])
        );
        assert_eq!(
            names_for_metadata(updates),
            ["set-columns", "set-partition-columns"]
        );
    }
    let opened = server.open("READ").await.unwrap();
    assert_eq!(opened.version(), Some(1));
    let schema = opened.snapshot().unwrap().schema();
    assert_eq!(serde_json::to_value(schema).unwrap(), columns);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_catalog_gets_properties_and_comment_only_if_they_change() {
    let (server, table) = Server::with_table().await;
    let properties = [("delta.appendOnly", "true")];
    let properties = properties.map(|(key, value)| (key.to_owned(), value.to_owned()));
    let table = table
        .set_tbl_properties()
        .with_properties(HashMap::from(properties))
        .await
        .unwrap();
    let table = table
        .update_table_metadata()
        .with_update(TableMetadataUpdate {
            name: None,
            description: Some(String::from("all orders")),
        })
        .await
        .unwrap();
    let name = StructField::new("name", DataType::STRING, true);
    let table = table.add_columns().with_fields([name]).await.unwrap();
    assert_eq!(table.version(), Some(3));

    let state = server.state();
    assert_eq!(state.attributes["comment"], "all orders");
    assert_eq!(
        state.attributes["properties"],
        json!({
            "delta.appendOnly": "true",
            "delta.enableInCommitTimestamps": "true",
            "io.unitycatalog.tableId": TABLE_ID,
        })
    );
    let changes = state.changes();
    let changes: Vec<Vec<&str>> = changes
        .iter()
        .map(|(_, updates)| names_for_metadata(updates))
        .filter(|names| names.contains(&"set-columns"))
        .collect();
    let columns = ["set-columns", "set-partition-columns"];
    assert_eq!(
        changes,
        [
            [&columns[..], &["set-properties"]].concat(),
            [&columns[..], &["set-table-comment"]].concat(),
            columns.to_vec(),
        ]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_catalog_gets_a_new_protocol() {
    let (server, table) = Server::with_table().await;
    table
        .add_feature()
        .with_feature(TableFeatures::DeletionVectors)
        .await
        .unwrap();
    let mut protocol = server.state().attributes["protocol"].clone();
    for features in ["reader-features", "writer-features"] {
        protocol[features] = sorted(protocol[features].take());
    }
    assert_eq!(
        protocol,
        json!({
            "min-reader-version": 3,
            "min-writer-version": 7,
            "reader-features": ["catalogManaged", "deletionVectors"],
            "writer-features": ["catalogManaged", "deletionVectors", "inCommitTimestamp"],
        })
    );
}

fn domain(name: &str, configuration: &str, removed: bool) -> Value {
    json!({"domainMetadata": {"domain": name, "configuration": configuration, "removed": removed}})
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_catalog_gets_the_domains_that_it_knows() {
    let (server, _) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    let clustering = r#"{"clusteringColumns":[["id"],["address","city"]]}"#;
    let actions = [
        domain("delta.clustering", clustering, false),
        domain("delta.rowTracking", r#"{"rowIdHighWaterMark":12}"#, false),
        domain("application.position", "7", false),
    ];
    let response = writer.commit(1, payload(1, "txn", &actions)).await.unwrap();
    assert_eq!(response, CommitResponse::Committed);
    assert_eq!(
        server.state().attributes["domains"],
        json!({
            "delta.clustering": {"clusteringColumns": [["id"], ["address", "city"]]},
            "delta.rowTracking": {"rowIdHighWaterMark": 12},
        })
    );

    let actions = [
        domain("delta.clustering", "", true),
        domain("delta.rowTracking", r#"{"rowIdHighWaterMark":20}"#, false),
        domain("application.position", "", true),
    ];
    writer.commit(2, payload(2, "txn", &actions)).await.unwrap();
    assert_eq!(
        server.state().attributes["domains"],
        json!({"delta.rowTracking": {"rowIdHighWaterMark": 20}})
    );

    // A domain of an application alone is no change of the table for the catalog.
    let actions = [domain("application.position", "8", false)];
    writer.commit(3, payload(3, "txn", &actions)).await.unwrap();
    let changes = server.state().changes();
    let (requirements, updates) = changes.last().unwrap();
    assert_eq!(requirements.as_array().unwrap().len(), 1);
    assert_eq!(names(updates), Vec::<&str>::new());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_that_the_catalog_cannot_keep_is_refused_before_a_request() {
    let (server, _) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    let requests = server.state().requests.len();
    let refuse = async |actions: &[Value]| {
        writer
            .commit(1, payload(1, "txn", actions))
            .await
            .unwrap_err()
    };

    let error = refuse(&[domain("delta.liquid", "{}", false)]).await;
    assert!(
        matches!(find::<CatalogManagedError>(&error),
            Some(CatalogManagedError::DomainUnsupported { domain }) if domain == "delta.liquid"),
        "{error:?}"
    );
    let error = refuse(&[domain("delta.rowTracking", "{}", false)]).await;
    assert!(
        matches!(find::<CatalogManagedError>(&error),
            Some(CatalogManagedError::InvalidDomainMetadata { domain, .. })
                if domain == "delta.rowTracking"),
        "{error:?}"
    );
    let protocol = json!({"protocol": {"minReaderVersion": 1, "minWriterVersion": 2}});
    for (kind, action) in [("metadata", metadata([])), ("protocol", protocol)] {
        let error = refuse(&[action.clone(), action]).await;
        assert!(
            matches!(find::<CatalogManagedError>(&error),
                Some(CatalogManagedError::DuplicateAction { action }) if *action == kind),
            "{error:?}"
        );
    }
    let info = json!({"commitInfo": {"timestamp": 1, "inCommitTimestamp": 1}});
    let error = refuse(&[info]).await;
    assert!(
        matches!(
            find::<CatalogManagedError>(&error),
            Some(CatalogManagedError::DuplicateAction {
                action: "commitInfo"
            })
        ),
        "{error:?}"
    );
    assert_eq!(server.state().requests.len(), requests);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_of_an_older_table_is_a_conflict() {
    let (server, _) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    commit(&writer, 1, "first").await.unwrap();
    let requests = server.state().count(UPDATE);
    let change = [metadata([("delta.appendOnly", "true")])];
    let response = writer.commit(1, payload(1, "second", &change)).await;
    assert_eq!(response.unwrap(), CommitResponse::Conflict { version: 1 });
    assert_eq!(server.state().count(UPDATE), requests);
    let staged = std::fs::read_dir(server.state().root.join("_delta_log/_staged_commits"));
    assert_eq!(staged.unwrap().count(), 1, "nothing was staged for it");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_does_not_overwrite_one_that_was_made_meanwhile() {
    let (server, _) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    server.state().is_changed_after_load = true;
    let change = [metadata([("delta.appendOnly", "true")])];
    let error = writer
        .commit(1, payload(1, "txn", &change))
        .await
        .unwrap_err();
    let error = find::<UnityCatalogError>(&error).unwrap();
    assert_eq!(
        error.delta_error_type(),
        Some("UpdateRequirementConflictException"),
        "{error}"
    );
    assert_eq!(server.state().latest, json!(0));
}

/// The catalog accepts no commit until the first one is published, and the publication gives the
/// table another etag.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_follows_the_etag_after_a_publication() {
    let (server, _) = Server::with_table().await;
    server.state().commit_limit = 1;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    commit(&writer, 1, "txn").await.unwrap();
    let etag = server.state().etag;
    let change = [metadata([
        ("delta.appendOnly", "true"),
        ("delta.enableInCommitTimestamps", "true"),
        ("io.unitycatalog.tableId", TABLE_ID),
    ])];
    let response = writer.commit(2, payload(2, "txn", &change)).await.unwrap();
    assert_eq!(response, CommitResponse::Committed);
    let state = server.state();
    assert!(state.published(1).exists() && !state.published(2).exists());
    assert_eq!(state.latest, json!(2));
    assert_eq!(state.attributes["properties"]["delta.appendOnly"], "true");
    let changes = state.changes();
    let (requirements, _) = changes.last().unwrap();
    assert_eq!(requirements[1]["etag"], (etag + 1).to_string());
}

#[test]
fn the_updates_are_the_difference_of_two_metadata_actions() {
    let metadata = |properties: &[(&str, &str)]| {
        new_metadata(&schema(), ["id"], properties.iter().copied()).unwrap()
    };
    let previous = metadata(&[("kept", "1"), ("changed", "1"), ("removed", "1")]);
    let current = metadata(&[("kept", "1"), ("changed", "2"), ("added", "1")]);
    let updates = serde_json::to_value(metadata_updates(&previous, &current).unwrap()).unwrap();
    let columns = json!({"type": "struct", "fields": [
        {"name": "id", "type": "long", "nullable": true, "metadata": {}},
    ]});
    assert_eq!(
        updates,
        json!([
            {"action": "set-columns", "columns": columns},
            {"action": "set-partition-columns", "partition-columns": ["id"]},
            {"action": "set-properties", "updates": {"changed": "2", "added": "1"}},
            {"action": "remove-properties", "removals": ["removed"]},
        ])
    );

    let commented = previous
        .clone()
        .with_description(String::from("all orders"))
        .unwrap();
    let updates = serde_json::to_value(metadata_updates(&previous, &commented).unwrap()).unwrap();
    assert_eq!(
        updates[2],
        json!({"action": "set-table-comment", "comment": "all orders"})
    );
    assert_eq!(updates.as_array().unwrap().len(), 3);
    assert_eq!(metadata_updates(&commented, &commented).unwrap().len(), 2);
    let error = metadata_updates(&commented, &previous).unwrap_err();
    assert!(matches!(
        find::<CatalogManagedError>(&error),
        Some(CatalogManagedError::CommentRemovalUnsupported)
    ));
}
