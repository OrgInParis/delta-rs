//! Creation of a table through a staging table.

use deltalake_core::kernel::TableFeatures;

use super::create::{require_allocation, required_properties};
use super::*;

fn properties<const N: usize>(properties: [(&str, &str); N]) -> HashMap<String, String> {
    properties
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .into()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_table_has_the_attributes_of_its_request_and_those_that_the_catalog_requires() {
    let server = Server::start().await;
    let fields = [
        StructField::new("id", DataType::LONG, true),
        StructField::new("region", DataType::STRING, true),
    ];
    let request = ManagedDeltaTableCreate::new(
        reference(),
        StructType::try_new(fields).unwrap(),
        vec![String::from("region")],
        properties([("delta.enableChangeDataFeed", "true"), ("owner", "sales")]),
        Some(String::from("all orders")),
    )
    .with_table_features([TableFeatures::DomainMetadata]);
    assert_eq!(request.table(), &reference());
    let table = server.create(request).await.unwrap();
    assert_eq!(table.version(), Some(0));

    let log = {
        let state = server.state();
        let staging = json!({"name": "orders"});
        assert_eq!(state.requests[1].1, staging, "{:?}", state.requests[1]);
        std::fs::read_to_string(state.published(0)).unwrap()
    };
    let actions: Vec<Value> = log
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let action = |kind: &str| actions.iter().find_map(|action| action.get(kind)).unwrap();
    let created = action("commitInfo")["inCommitTimestamp"].as_i64().unwrap();
    assert_eq!(action("commitInfo")["operation"], "CREATE TABLE");
    assert_eq!(action("metaData")["description"], "all orders");
    assert_eq!(action("metaData")["name"], "orders");

    let mut attributes = server.state().attributes.clone();
    let mut features = attributes["protocol"]["writer-features"].take();
    features
        .as_array_mut()
        .unwrap()
        .sort_unstable_by_key(ToString::to_string);
    attributes["protocol"]["writer-features"] = features;
    assert_eq!(
        attributes,
        json!({
            "name": "orders",
            "location": server.state().location,
            "table-type": "MANAGED",
            "comment": "all orders",
            "columns": {"type": "struct", "fields": [
                {"name": "id", "type": "long", "nullable": true, "metadata": {}},
                {"name": "region", "type": "string", "nullable": true, "metadata": {}},
            ]},
            "partition-columns": ["region"],
            "protocol": {
                "min-reader-version": 3,
                "min-writer-version": 7,
                "reader-features": ["catalogManaged"],
                "writer-features": [
                    "catalogManaged", "changeDataFeed", "domainMetadata", "inCommitTimestamp",
                ],
            },
            "properties": {
                "delta.enableChangeDataFeed": "true",
                "delta.enableInCommitTimestamps": "true",
                "io.unitycatalog.tableId": TABLE_ID,
                "owner": "sales",
            },
            "last-commit-timestamp-ms": created,
        })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_table_can_be_written_at_once() {
    let (server, table) = Server::with_table().await;
    let table = table.write([ids(&[1])]).await.unwrap();
    assert_eq!(table.version(), Some(1));
    assert_eq!(read(&server.open("READ").await.unwrap()).await, [1]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nothing_is_requested_from_a_catalog_that_lacks_an_endpoint() {
    for missing in [
        endpoint::LOAD_TABLE,
        endpoint::UPDATE_TABLE,
        endpoint::TABLE_CREDENTIALS,
        endpoint::CREATE_STAGING_TABLE,
        endpoint::CREATE_TABLE,
        endpoint::STAGING_CREDENTIALS,
    ] {
        let server = Server::start().await;
        server
            .state()
            .endpoints
            .retain(|endpoint| *endpoint != missing);
        let error = server.create(request()).await.unwrap_err();
        assert!(
            matches!(find::<UnityCatalogError>(&error),
                Some(UnityCatalogError::MissingDeltaEndpoint { endpoint }) if *endpoint == missing),
            "{error:?}"
        );
        let state = server.state();
        assert_eq!(state.requests.len(), 1, "{:?}", state.requests);
        assert_eq!(state.count("GET config"), 1);
    }
}

/// Check that a creation fails before it writes a file, and return the error.
async fn refused_before_a_file(
    request: ManagedDeltaTableCreate,
    change: impl FnOnce(&mut State),
) -> CatalogManagedError {
    let server = Server::start().await;
    change(&mut server.state());
    let error = server.create(request).await.unwrap_err();
    let state = server.state();
    assert_eq!(state.count(CREATE), 0);
    assert_eq!(std::fs::read_dir(&state.root).unwrap().count(), 0);
    match error {
        DeltaTableError::GenericError { source } => {
            match *source.downcast::<UnityCatalogError>().unwrap() {
                UnityCatalogError::Generic { source } => *source.downcast().unwrap(),
                error => panic!("{error:?}"),
            }
        }
        error => panic!("{error:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_staging_table_must_be_managed_and_identified() {
    let error = refused_before_a_file(request(), |state| state.table_type = "EXTERNAL").await;
    assert!(
        matches!(
            error,
            CatalogManagedError::TableType {
                actual: DeltaTableType::External
            }
        ),
        "{error}"
    );
    let error = refused_before_a_file(request(), |state| state.table_id = "orders".into()).await;
    assert!(
        matches!(&error, CatalogManagedError::InvalidIdentity { actual } if actual == "orders"),
        "{error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_property_of_the_catalog_cannot_be_replaced() {
    let timestamps = "delta.enableInCommitTimestamps";
    let own = properties([(timestamps, "false")]);
    let request = ManagedDeltaTableCreate::new(reference(), schema(), Vec::new(), own, None);
    let error = refused_before_a_file(request, |_| {}).await;
    assert!(
        matches!(&error, CatalogManagedError::RequiredPropertyConflict { key, expected, actual }
            if key == timestamps && expected == "true" && actual == "false"),
        "{error}"
    );
}

#[test]
fn required_properties_are_added_and_open_ones_need_a_value() {
    let required = HashMap::from([
        (String::from("fixed"), Some(String::from("required"))),
        (String::from("open"), None),
    ]);
    for own in [
        properties([("open", "value"), ("other", "1")]),
        properties([("open", "value"), ("other", "1"), ("fixed", "required")]),
    ] {
        assert_eq!(
            required_properties(own, &required).unwrap(),
            properties([("fixed", "required"), ("open", "value"), ("other", "1")])
        );
    }
    let error = required_properties(HashMap::new(), &required).unwrap_err();
    assert!(
        matches!(&error, CatalogManagedError::RequiredPropertyValueMissing { key } if key == "open"),
        "{error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_protocol_that_this_version_cannot_write_is_refused_before_a_file() {
    let server = Server::start().await;
    let features = json!(["catalogManaged", "inCommitTimestamp", "futureFeature"]);
    server.state().required_protocol["writer-features"] = features;
    let error = server.create(request()).await.unwrap_err();
    assert!(chain(&error).contains("futureFeature"), "{error:?}");
    let state = server.state();
    assert_eq!(state.count(CREATE), 0);
    assert_eq!(std::fs::read_dir(&state.root).unwrap().count(), 0);
}

/// The catalog orders the commits of a table by these timestamps, from version zero on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_table_without_commit_timestamps_is_not_created() {
    let server = Server::start().await;
    {
        let mut state = server.state();
        state.required_protocol["writer-features"] = json!(["catalogManaged"]);
        state.required_properties = json!({"io.unitycatalog.tableId": TABLE_ID});
    }
    let error = server.create(request()).await.unwrap_err();
    assert!(
        matches!(
            find::<CatalogManagedError>(&error),
            Some(CatalogManagedError::InCommitTimestampMissing)
        ),
        "{error:?}"
    );
    assert_eq!(server.state().count(CREATE), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn credentials_are_requested_if_the_staging_table_came_without() {
    let request_credentials = format!("GET staging-tables/{TABLE_ID}/credentials");
    let (server, _) = Server::with_table().await;
    assert_eq!(server.state().count(&request_credentials), 0);

    let server = Server::start().await;
    server.state().staging_credentials.clear();
    let table = server.create(request()).await.unwrap();
    assert_eq!(table.version(), Some(0));
    assert_eq!(server.state().count(&request_credentials), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_table_is_opened_if_the_answer_to_its_creation_was_lost() {
    let server = Server::start().await;
    server.state().faults.push_back(Fault::LoseAnswer);
    let table = server.create(request()).await.unwrap();
    assert_eq!(table.version(), Some(0));
    // The client repeated the request, and the catalog refused it because the table exists.
    assert_eq!(server.state().count(CREATE), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_table_of_another_client_is_not_returned_as_the_new_one() {
    let server = Server::start().await;
    server.state().faults.push_back(Fault::TakeName);
    let error = server.create(request()).await.unwrap_err();
    assert!(
        matches!(find::<CatalogManagedError>(&error),
            Some(CatalogManagedError::FinalizedIdentityMismatch { expected, actual })
                if expected == TABLE_ID && actual == OTHER_ID),
        "{error:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_creation_that_cannot_be_confirmed_has_an_unknown_outcome() {
    let server = Server::start().await;
    let refusal = Fault::Refuse((400, "InvalidParameterValueException"));
    server.state().faults.push_back(refusal);
    let error = server.create(request()).await.unwrap_err();
    let Some(CatalogManagedError::OutcomeUnknown { source, reload }) =
        find::<CatalogManagedError>(&error)
    else {
        panic!("{error:?}");
    };
    assert_eq!(
        source.delta_error_type(),
        Some("InvalidParameterValueException")
    );
    assert_eq!(reload.delta_error_type(), Some("NoSuchTableException"));
}

#[test]
fn a_created_table_is_the_allocated_one() {
    let managed = |uuid: &str, location: &str| ManagedTable {
        uuid: uuid.to_owned(),
        location: location.to_owned(),
        etag: String::from("1"),
        commits: unpublished_commits(Vec::new(), 0).unwrap(),
    };
    for (allocated, created) in [
        ("s3://lake/orders", "s3://lake/orders"),
        ("s3://lake/orders/", "s3://lake/orders"),
        ("s3://lake/orders", "s3://lake/orders/"),
    ] {
        require_allocation(TABLE_ID, allocated, &managed(TABLE_ID, created)).unwrap();
    }
    let location = "s3://lake/orders";
    let error = require_allocation(TABLE_ID, location, &managed(OTHER_ID, location)).unwrap_err();
    assert!(
        matches!(&error, CatalogManagedError::FinalizedIdentityMismatch { expected, actual }
            if expected == TABLE_ID && actual == OTHER_ID),
        "{error}"
    );
    let other = "s3://lake/orders-2";
    let error = require_allocation(TABLE_ID, location, &managed(TABLE_ID, other)).unwrap_err();
    assert!(
        matches!(&error, CatalogManagedError::FinalizedLocationMismatch { expected, actual }
            if expected == location && actual == other),
        "{error}"
    );
}
