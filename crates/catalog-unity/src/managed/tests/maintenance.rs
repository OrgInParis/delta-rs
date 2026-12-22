//! Publication of commits, and operations that rewrite or delete files.

use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn commits_are_published_up_to_the_requested_version() {
    let (server, _) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    for version in 1..=3 {
        commit(&writer, version, &format!("txn-{version}"))
            .await
            .unwrap();
    }
    let log_store = writer.into_log_store();
    log_store.publish_logs(0).await.unwrap();
    assert_eq!(server.state().count(UPDATE), 3);

    log_store.publish_logs(2).await.unwrap();
    let state = server.state();
    assert!(state.published(1).exists() && state.published(2).exists());
    assert!(!state.published(3).exists());
    let published = json!({
        "action": "set-latest-backfilled-version",
        "latest-published-version": 2,
    });
    let same_table = json!([{"type": "assert-table-uuid", "uuid": TABLE_ID}]);
    assert_eq!(state.changes().last(), Some(&(same_table, vec![published])));
    let log = std::fs::read_to_string(state.published(2)).unwrap();
    assert!(log.contains("txn-2"), "{log}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_published_commit_must_be_the_ratified_one() {
    let (server, _) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    commit(&writer, 1, "txn").await.unwrap();
    let commits = server.state().commits.clone();
    server.state().publish_all();
    // Another client has copied the file, but has not told the catalog yet.
    server.state().commits = commits.clone();
    let log_store = writer.into_log_store();
    log_store.publish_logs(1).await.unwrap();
    assert!(server.state().commits.is_empty());

    server.state().commits = commits;
    let store = log_store.object_store();
    let published = commit_uri_from_version(Some(1));
    store.put(&published, "{}".into()).await.unwrap();
    let error = log_store.publish_logs(1).await.unwrap_err();
    assert!(
        matches!(
            find::<CatalogManagedError>(&error),
            Some(CatalogManagedError::PublishedCommitDiffers { version: 1 })
        ),
        "{}",
        chain(&error)
    );
    assert_eq!(server.state().commits.len(), 1);
}

fn paths(table: &DeltaTable) -> Vec<String> {
    let mut paths: Vec<String> = table.get_file_uris().unwrap().collect();
    paths.sort_unstable();
    paths
}

/// The table with the rows 1, 2 and 3 in two files.
async fn two_files() -> (Server, DeltaTable) {
    let (server, table) = Server::with_table().await;
    let table = table.write([ids(&[1, 2])]).await.unwrap();
    let table = table.write([ids(&[3])]).await.unwrap();
    assert_eq!(paths(&table).len(), 2);
    (server, table)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn optimize_needs_the_permission_of_the_catalog() {
    let (server, table) = two_files().await;
    let requests = server.state().count(UPDATE);
    for optimize in [
        table.clone().optimize(),
        table.clone().optimize().with_catalog_permission(false),
    ] {
        let error = optimize.await.unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("Generic DeltaTable error: OPTIMIZE is not allowed"),
            "{error}"
        );
    }
    assert_eq!(server.state().count(UPDATE), requests);
    let opened = server.open("READ").await.unwrap();
    assert_eq!(opened.version(), Some(2));
    assert_eq!(paths(&opened), paths(&table));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_permitted_optimize_commits_through_the_catalog() {
    let (server, table) = two_files().await;
    let (table, metrics) = table
        .optimize()
        .with_catalog_permission(true)
        .await
        .unwrap();
    assert_eq!((metrics.num_files_removed, metrics.num_files_added), (2, 1));
    assert_eq!(table.version(), Some(3));

    let opened = server.open("READ").await.unwrap();
    assert_eq!(opened.version(), Some(3));
    assert_eq!(paths(&opened).len(), 1);
    assert_eq!(read(&opened).await, [1, 2, 3]);
    let state = server.state();
    assert_eq!(state.latest, json!(3));
    // The compaction changes no attribute of the table, so the catalog gets the commit alone.
    let ratified = state
        .changes()
        .into_iter()
        .filter(|(_, updates)| updates.is_empty())
        .count();
    assert_eq!(ratified, 3);
    let log = std::fs::read_to_string(state.published(3)).unwrap();
    assert!(log.contains("\"operation\":\"OPTIMIZE\""), "{log}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vacuum_only_lists_the_files_that_it_would_delete() {
    let (server, table) = two_files().await;
    let table = table.optimize().with_catalog_permission(true);
    let (table, _) = table.await.unwrap();
    let vacuum = |is_dry_run| {
        table
            .clone()
            .vacuum()
            .with_retention_period(chrono::Duration::zero())
            .with_enforce_retention_duration(false)
            .with_dry_run(is_dry_run)
    };
    let (_, metrics) = vacuum(true).await.unwrap();
    assert_eq!(metrics.files_deleted.len(), 2);
    let error = vacuum(false).await.unwrap_err();
    assert!(
        error.to_string().contains("VACUUM is not allowed"),
        "{error}"
    );
    // The two files that the compaction replaced are still there.
    let files = std::fs::read_dir(&server.state().root).unwrap();
    let data = files.filter(|file| {
        let name = file.as_ref().unwrap().file_name();
        name.to_string_lossy().ends_with(".parquet")
    });
    assert_eq!(data.count(), 3);
}
