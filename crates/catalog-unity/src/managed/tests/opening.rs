//! Which tables open, and with which access.

use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_opened_table_has_the_physical_location_and_the_commits_of_the_catalog() {
    let (server, _) = Server::with_table().await;
    let table = server.open("READ").await.unwrap();
    let location = server.state().location.clone();
    assert_eq!(table.table_url().as_str().trim_end_matches('/'), location);
    assert_eq!(table.version(), Some(0));
    assert!(table.log_store().is_catalog_managed());

    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    commit(&writer, 1, "txn").await.unwrap();
    let table = server.open("READ").await.unwrap();
    assert_eq!(table.version(), Some(1));
    assert!(!server.state().published(1).exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_open_asks_for_credentials_of_exactly_the_declared_access() {
    let (server, _) = Server::with_table().await;
    server.state().credentials.remove(0);
    server.open("READ_WRITE").await.unwrap();
    let error = server.open("READ").await.unwrap_err();
    let error = find::<UnityCatalogError>(&error).unwrap();
    assert!(
        matches!(
            error,
            UnityCatalogError::InvalidDeltaCredential {
                reason: "no_matching_unexpired_credential"
            }
        ),
        "{error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_access_that_the_catalog_does_not_know_is_refused() {
    let (server, _) = Server::with_table().await;
    let error = server.open("WRITE").await.unwrap_err();
    let error = find::<UnityCatalogError>(&error).unwrap();
    assert!(
        matches!(error, UnityCatalogError::InvalidDeltaAccessIntent { actual } if actual == "WRITE"),
        "{error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_open_requires_the_endpoints_of_its_access() {
    let (server, _) = Server::with_table().await;
    server
        .state()
        .endpoints
        .retain(|endpoint| *endpoint != endpoint::UPDATE_TABLE);
    server.open("READ").await.unwrap();
    let error = server.open("READ_WRITE").await.unwrap_err();
    let error = find::<UnityCatalogError>(&error).unwrap();
    assert!(
        matches!(error, UnityCatalogError::MissingDeltaEndpoint { endpoint } if *endpoint == endpoint::UPDATE_TABLE),
        "{error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_open_refuses_an_identity_of_the_caller() {
    let (server, _) = Server::with_table().await;
    for option in CALLER_IDENTITY_OPTIONS {
        let mut options = server.options("READ");
        options.insert(option.to_lowercase(), String::from("own"));
        let error = server.open_with(options).await.unwrap_err();
        let error = find::<CatalogManagedError>(&error).unwrap();
        assert!(
            matches!(error, CatalogManagedError::CallerStorageIdentity { option: refused }
                if *refused == option.to_lowercase()),
            "{error}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_storage_gets_its_route_but_no_option_of_the_catalog() {
    crate::register_handlers(None);
    let routes = json!([{
        "root": "s3://lake/tables/",
        "endpoint": "https://storage.example",
        "region": "eu-west-3",
        "virtual_hosted": false,
    }]);
    let options = StorageConfig::parse_options([
        (UNITY_CATALOG_ACCESS_KEY, "READ"),
        ("databricks_token", "token"),
        (UNITY_STORAGE_ROUTES_KEY, &routes.to_string()),
        ("AWS_ALLOW_HTTP", "false"),
    ])
    .unwrap();
    let vended = [
        ("AWS_ACCESS_KEY_ID", "vended"),
        ("AWS_SECRET_ACCESS_KEY", "vended-secret"),
    ];
    let vended = HashMap::from(vended.map(|(key, value)| (key.to_owned(), value.to_owned())));
    let storage = storage_at("s3://lake/tables/orders", &options, &vended).unwrap();
    let raw = &storage.config().options().raw;
    assert_eq!(raw["AWS_ACCESS_KEY_ID"], "vended");
    assert_eq!(raw["AWS_ALLOW_HTTP"], "false");
    assert_eq!(raw["AWS_ENDPOINT_URL"], "https://storage.example");
    assert_eq!(raw["AWS_REGION"], "eu-west-3");
    for option in [
        UNITY_CATALOG_ACCESS_KEY,
        UNITY_STORAGE_ROUTES_KEY,
        "databricks_token",
    ] {
        assert!(!raw.contains_key(option), "{option}");
    }

    let error = storage_at("s3://other/orders", &options, &vended).unwrap_err();
    assert!(find::<StorageRouteError>(&error).is_some(), "{error}");
}

#[test]
fn a_table_must_be_managed_and_identified() {
    let load = |change: fn(&mut Value)| {
        let mut table = json!({
            "metadata": {
                "etag": "1",
                "table-type": "MANAGED",
                "table-uuid": TABLE_ID,
                "location": "s3://lake/orders",
                "created-time": 0,
                "updated-time": 0,
                "columns": {},
                "properties": {},
            },
            "latest-table-version": 4,
        });
        change(&mut table);
        ManagedTable::try_from(serde_json::from_value::<DeltaLoadTableResponse>(table).unwrap())
    };
    let table = load(|_| {}).unwrap();
    assert_eq!(table.uuid, TABLE_ID);
    assert_eq!(table.location, "s3://lake/orders");
    assert_eq!(table.etag, "1");
    assert_eq!(table.commits.max_version, 4);

    let error = load(|table| table["metadata"]["table-type"] = json!("EXTERNAL")).unwrap_err();
    assert!(
        matches!(
            error,
            CatalogManagedError::TableType {
                actual: DeltaTableType::External
            }
        ),
        "{error}"
    );
    let error = load(|table| table["metadata"]["table-uuid"] = json!("orders")).unwrap_err();
    assert!(
        matches!(&error, CatalogManagedError::InvalidIdentity { actual } if actual == "orders"),
        "{error}"
    );
    let error = load(|table| table["latest-table-version"] = Value::Null).unwrap_err();
    assert!(
        matches!(error, CatalogManagedError::LatestVersionMissing),
        "{error}"
    );
    let error = load(|table| table["latest-table-version"] = json!(-1)).unwrap_err();
    assert!(
        matches!(
            error,
            CatalogManagedError::InvalidVersion {
                field: "latest-table-version",
                actual: -1
            }
        ),
        "{error}"
    );
}

fn staged_name(version: i64) -> String {
    format!("{version:020}.{OTHER_ID}.json")
}

#[test]
fn the_unpublished_commits_must_lead_to_the_latest_version() {
    let commits = |versions: &[i64]| {
        versions
            .iter()
            .map(|version| Commit::new(*version, 0, staged_name(*version), 1, 0))
            .collect::<Vec<_>>()
    };
    let list = unpublished_commits(commits(&[5, 3, 4]), 5).unwrap();
    assert_eq!(list.max_version, 5);
    let versions: Vec<i64> = list.commits.iter().map(|commit| commit.version).collect();
    assert_eq!(versions, [3, 4, 5]);
    assert_eq!(unpublished_commits(Vec::new(), 7).unwrap().max_version, 7);

    let error = unpublished_commits(commits(&[3, 5]), 5).unwrap_err();
    assert!(
        matches!(
            error,
            CatalogManagedError::CommitGap {
                previous: 3,
                actual: 5
            }
        ),
        "{error}"
    );
    let error = unpublished_commits(commits(&[3, 3]), 3).unwrap_err();
    assert!(
        matches!(
            error,
            CatalogManagedError::CommitGap {
                previous: 3,
                actual: 3
            }
        ),
        "{error}"
    );
    for latest in [3, 5] {
        let error = unpublished_commits(commits(&[3, 4]), latest).unwrap_err();
        assert!(
            matches!(error, CatalogManagedError::IncompleteCommits { last: 4, latest: actual }
                if actual == latest as u64),
            "{error}"
        );
    }
    let error = unpublished_commits(commits(&[-1]), 0).unwrap_err();
    assert!(
        matches!(
            error,
            CatalogManagedError::InvalidVersion {
                field: "commit",
                actual: -1
            }
        ),
        "{error}"
    );
}

#[test]
fn a_staged_file_is_named_by_its_version_and_a_uuid() {
    for name in [
        staged_name(3),
        format!("_delta_log/_staged_commits/{}", staged_name(3)),
    ] {
        unpublished_commits(vec![Commit::new(3, 0, name, 1, 0)], 3).unwrap();
    }
    for name in [
        staged_name(4),
        format!("3.{OTHER_ID}.json"),
        format!("{:020}.json", 3),
        format!("{:020}.orders.json", 3),
        format!("{:020}.{OTHER_ID}.parquet", 3),
        String::new(),
    ] {
        let commit = Commit::new(3, 0, name.clone(), 1, 0);
        let error = unpublished_commits(vec![commit], 3).unwrap_err();
        assert!(
            matches!(&error, CatalogManagedError::StagedFileName { version: 3, file_name }
                if *file_name == name),
            "{error}"
        );
    }
}

/// A list that misses a commit would hide the rows of that commit, or show an older table.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_table_does_not_load_with_an_incomplete_list_of_commits() {
    let (server, mut table) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    for version in 1..=3 {
        commit(&writer, version, "txn").await.unwrap();
    }
    let commits = server.state().commits.clone();
    let without = |version: i64| {
        let mut commits = commits.clone();
        commits.retain(|commit| commit["version"] != version);
        commits
    };

    server.state().commits = without(2);
    for error in [
        server.open("READ").await.unwrap_err(),
        table.update_state().await.unwrap_err(),
    ] {
        let error = find::<CatalogManagedError>(&error).unwrap();
        assert!(
            matches!(
                error,
                CatalogManagedError::CommitGap {
                    previous: 1,
                    actual: 3
                }
            ),
            "{error}"
        );
    }
    server.state().commits = without(3);
    for error in [
        server.open("READ").await.unwrap_err(),
        table.update_state().await.unwrap_err(),
    ] {
        let error = find::<CatalogManagedError>(&error).unwrap();
        assert!(
            matches!(
                error,
                CatalogManagedError::IncompleteCommits { last: 2, latest: 3 }
            ),
            "{error}"
        );
    }
    server.state().commits = commits;
    assert_eq!(server.open("READ").await.unwrap().version(), Some(3));
    table.update_state().await.unwrap();
    assert_eq!(table.version(), Some(3));
}

#[test]
fn versions_outside_of_the_wire_format_are_refused() {
    assert_eq!(version_to_wire(i64::MAX as u64).unwrap(), i64::MAX);
    let error = version_to_wire(i64::MAX as u64 + 1).unwrap_err();
    assert!(
        matches!(error, CatalogManagedError::VersionOutOfWireRange { actual } if actual == 1 << 63),
        "{error}"
    );
}
