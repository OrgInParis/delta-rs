//! Tests against a Unity Catalog that keeps the state of one table in memory and its files in a
//! directory.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use deltalake_core::arrow::array::{Array as _, Int64Array, RecordBatch};
use deltalake_core::arrow::datatypes::{DataType as ArrowType, Field, Schema};
use deltalake_core::kernel::transaction::TransactionError;
use deltalake_core::kernel::{DataType, StructField, StructType};
use deltalake_core::logstore::object_store::ObjectStoreExt as _;
use deltalake_core::logstore::object_store::path::Path;
use deltalake_core::logstore::{
    CommitOrBytes, CommitResponse, Committer as _, commit_uri_from_version,
};
use deltalake_core::{DeltaTable, DeltaTableBuilder};
use httpmock::{HttpMockRequest, HttpMockResponse, MockServer};
use serde_json::{Value, json};
use tempfile::TempDir;

use super::*;
use crate::UnityCatalog;

const TABLE_ID: &str = "7c9e6679-7425-40de-944b-e07fc1f90ae7";
const OTHER_ID: &str = "0b0c8d9e-1c1f-4c43-8e0d-3a5a0e6d8f11";
const API: &str = "/api/2.1/unity-catalog/delta/v1/";
const TABLE: &str = "POST catalogs/main/schemas/sales/tables/orders";

/// What the catalog does with the next request that changes the table.
#[derive(Debug, Clone, PartialEq)]
enum Fault {
    /// Apply it, but answer that the gateway timed out.
    LoseAnswer,
    /// Apply it, publish the commit, and answer that the gateway timed out.
    LoseAnswerAfterPublication,
    /// Refuse it.
    Refuse(u16, &'static str),
}

/// The state of the catalog. The answers follow the Delta API of Unity Catalog.
#[derive(Debug)]
struct State {
    root: PathBuf,
    table_id: String,
    location: String,
    table_type: &'static str,
    etag: u32,
    /// Whether the table exists, that is, whether its creation is complete.
    exists: bool,
    /// Commits that are not published yet, the latest first.
    commits: Vec<Value>,
    latest: Value,
    /// The number of unpublished commits that the catalog accepts.
    commit_limit: usize,
    credentials: Vec<Value>,
    staging_credentials: Vec<Value>,
    required_properties: Value,
    endpoints: Vec<&'static str>,
    faults: VecDeque<Fault>,
    load_faults: VecDeque<(u16, &'static str)>,
    /// All requests as `METHOD path`, with their bodies.
    requests: Vec<(String, Value)>,
}

impl State {
    fn new(root: &TempDir) -> Self {
        let location = Url::from_directory_path(root.path()).unwrap().to_string();
        let location = location.trim_end_matches('/').to_owned();
        Self {
            root: root.path().to_owned(),
            table_id: TABLE_ID.to_owned(),
            credentials: vec![
                credential(&location, "READ"),
                credential(&location, "READ_WRITE"),
            ],
            staging_credentials: vec![credential(&location, "READ_WRITE")],
            location,
            table_type: "MANAGED",
            etag: 1,
            exists: false,
            commits: Vec::new(),
            latest: json!(0),
            commit_limit: 50,
            required_properties: json!({
                "delta.enableInCommitTimestamps": "true",
                "io.unitycatalog.tableId": TABLE_ID,
            }),
            endpoints: vec![
                endpoint::LOAD_TABLE,
                endpoint::UPDATE_TABLE,
                endpoint::TABLE_CREDENTIALS,
                endpoint::CREATE_STAGING_TABLE,
                endpoint::CREATE_TABLE,
                endpoint::STAGING_CREDENTIALS,
            ],
            faults: VecDeque::new(),
            load_faults: VecDeque::new(),
            requests: Vec::new(),
        }
    }

    fn answer(&mut self, request: &HttpMockRequest) -> HttpMockResponse {
        let uri = request.uri();
        let path = uri.path().strip_prefix(API).unwrap().to_owned();
        let name = format!("{} {path}", request.method_str());
        let body = serde_json::from_slice(request.body_ref()).unwrap_or(Value::Null);
        self.requests.push((name.clone(), body.clone()));
        match name.as_str() {
            "GET config" => {
                success(&json!({"endpoints": self.endpoints, "protocol-version": "1.0"}))
            }
            "GET catalogs/main/schemas/sales/tables/orders" => match self.load_faults.pop_front() {
                Some((status, error_type)) => failure(status, error_type),
                None if self.exists => success(&self.table()),
                None => failure(404, "NoSuchTableException"),
            },
            "GET catalogs/main/schemas/sales/tables/orders/credentials" => {
                let operation = &request.query_params_map()["operation"];
                let matching: Vec<&Value> = self
                    .credentials
                    .iter()
                    .filter(|credential| credential["operation"] == **operation)
                    .collect();
                success(&json!({"storage-credentials": matching}))
            }
            "POST catalogs/main/schemas/sales/staging-tables" => success(&json!({
                "table-id": self.table_id,
                "table-type": self.table_type,
                "location": self.location,
                "storage-credentials": self.staging_credentials,
                "required-protocol": {
                    "min-reader-version": 3,
                    "min-writer-version": 7,
                    "reader-features": ["catalogManaged"],
                    "writer-features": ["catalogManaged", "inCommitTimestamp"],
                },
                "required-properties": self.required_properties,
            })),
            "GET staging-tables/7c9e6679-7425-40de-944b-e07fc1f90ae7/credentials" => {
                success(&json!({"storage-credentials": [credential(&self.location, "READ_WRITE")]}))
            }
            "POST catalogs/main/schemas/sales/tables" => self.change(|state| {
                state.exists = true;
                Ok(())
            }),
            TABLE => self.change(|state| state.update(&body)),
            _ => panic!("unexpected request {name}"),
        }
    }

    fn table(&self) -> Value {
        json!({
            "metadata": {
                "etag": self.etag.to_string(),
                "table-type": self.table_type,
                "table-uuid": self.table_id,
                "location": self.location,
                "created-time": 0,
                "updated-time": 0,
                "columns": {"type": "struct", "fields": []},
                "properties": {},
            },
            "commits": self.commits,
            "latest-table-version": self.latest,
        })
    }

    fn change(
        &mut self,
        change: impl FnOnce(&mut Self) -> Result<(), (u16, &'static str)>,
    ) -> HttpMockResponse {
        let fault = self.faults.pop_front();
        if let Some(Fault::Refuse(status, error_type)) = fault {
            return failure(status, error_type);
        }
        if let Err((status, error_type)) = change(self) {
            return failure(status, error_type);
        }
        match fault {
            None => success(&self.table()),
            Some(Fault::LoseAnswerAfterPublication) => {
                self.publish_all();
                failure(504, "GatewayTimeout")
            }
            Some(_) => failure(504, "GatewayTimeout"),
        }
    }

    /// Check the requirements of `request`, then apply its updates.
    fn update(&mut self, request: &Value) -> Result<(), (u16, &'static str)> {
        for requirement in request["requirements"].as_array().unwrap() {
            let holds = match requirement["type"].as_str().unwrap() {
                "assert-table-uuid" => requirement["uuid"] == *self.table_id,
                "assert-etag" => requirement["etag"] == self.etag.to_string(),
                requirement => panic!("unknown requirement {requirement}"),
            };
            if !holds {
                return Err((409, "UpdateRequirementConflictException"));
            }
        }
        for update in request["updates"].as_array().unwrap() {
            match update["action"].as_str().unwrap() {
                "add-commit" => self.ratify(&update["commit"])?,
                "set-latest-backfilled-version" => {
                    let published = update["latest-published-version"].as_i64().unwrap();
                    self.commits
                        .retain(|commit| commit["version"].as_i64().unwrap() > published);
                }
                _ => self.etag += 1,
            }
        }
        Ok(())
    }

    fn ratify(&mut self, commit: &Value) -> Result<(), (u16, &'static str)> {
        if commit["version"].as_i64().unwrap() != self.latest.as_i64().unwrap() + 1 {
            return Err((409, "CommitVersionConflictException"));
        }
        if self.commits.len() >= self.commit_limit {
            return Err((429, "ResourceExhaustedException"));
        }
        let staged = std::fs::metadata(self.staged(commit)).expect("the commit is staged");
        assert_eq!(commit["file-size"].as_u64(), Some(staged.len()));
        self.latest = commit["version"].clone();
        self.commits.insert(0, commit.clone());
        Ok(())
    }

    fn staged(&self, commit: &Value) -> PathBuf {
        self.root
            .join("_delta_log/_staged_commits")
            .join(commit["file-name"].as_str().unwrap())
    }

    fn published(&self, version: i64) -> PathBuf {
        self.root.join(format!("_delta_log/{version:020}.json"))
    }

    /// Publish the commits as another client would.
    fn publish_all(&mut self) {
        for commit in std::mem::take(&mut self.commits) {
            let target = self.published(commit["version"].as_i64().unwrap());
            std::fs::copy(self.staged(&commit), target).unwrap();
        }
    }

    /// The updates of all requests that changed the table, without the commits themselves.
    fn updates(&self) -> Vec<Value> {
        self.requests
            .iter()
            .filter(|(name, _)| name == TABLE)
            .flat_map(|(_, body)| body["updates"].as_array().unwrap().clone())
            .filter(|update| update["action"] != "add-commit")
            .collect()
    }

    fn count(&self, name: &str) -> usize {
        self.requests
            .iter()
            .filter(|(request, _)| request == name)
            .count()
    }
}

fn credential(prefix: &str, operation: &str) -> Value {
    json!({
        "prefix": prefix,
        "operation": operation,
        "config": {
            "s3.access-key-id": "key",
            "s3.secret-access-key": "secret",
            "s3.session-token": "token",
        },
        "expiration-time-ms": i64::MAX,
    })
}

fn success(body: &Value) -> HttpMockResponse {
    HttpMockResponse::builder()
        .status(200)
        .body(body.to_string())
        .build()
}

fn failure(status: u16, error_type: &str) -> HttpMockResponse {
    let error = json!({"message": "refused by the test", "type": error_type, "code": status});
    HttpMockResponse::builder()
        .status(status)
        .body(json!({"error": error}).to_string())
        .build()
}

struct Server {
    http: MockServer,
    state: Arc<Mutex<State>>,
    _root: TempDir,
}

impl Server {
    async fn start() -> Self {
        crate::register_handlers(None);
        let root = tempfile::tempdir().unwrap();
        let state = Arc::new(Mutex::new(State::new(&root)));
        let http = MockServer::start_async().await;
        let shared = state.clone();
        http.mock_async(|when, then| {
            when.path_includes("/");
            then.respond_with(move |request| shared.lock().unwrap().answer(request));
        })
        .await;
        Self {
            http,
            state,
            _root: root,
        }
    }

    /// A catalog that has the table `main.sales.orders` with the column `id` and no rows.
    async fn with_table() -> (Self, DeltaTable) {
        let server = Self::start().await;
        let table = server.create(request()).await.unwrap();
        (server, table)
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }

    fn options(&self, access: &str) -> HashMap<String, String> {
        HashMap::from([
            (UNITY_CATALOG_ACCESS_KEY.to_owned(), access.to_owned()),
            (String::from("databricks_host"), self.http.base_url()),
            (String::from("databricks_token"), String::from("token")),
            (String::from("unity_allow_http_url"), String::from("true")),
        ])
    }

    fn catalog(&self) -> Arc<UnityCatalog> {
        Arc::new(
            UnityCatalogBuilder::builder()
                .build()
                .try_with_options(self.options("READ_WRITE"))
                .unwrap()
                .build()
                .unwrap(),
        )
    }

    async fn create(&self, request: ManagedDeltaTableCreate) -> DeltaResult<DeltaTable> {
        self.catalog()
            .create_managed_delta_table(request, &StorageConfig::default())
            .await
    }

    async fn open(&self, access: &str) -> DeltaResult<DeltaTable> {
        self.open_with(self.options(access)).await
    }

    /// Opening a table blocks the thread, so it needs a runtime with several.
    async fn open_with(&self, options: HashMap<String, String>) -> DeltaResult<DeltaTable> {
        DeltaTableBuilder::from_url(Url::parse("uc://main.sales.orders").unwrap())?
            .with_storage_options(options)
            .load()
            .await
    }

    /// The coordinator that a writer uses, without the retries of a commit loop.
    async fn coordinator(&self, access: DeltaCredentialOperation) -> TableCoordinator {
        let catalog = self.catalog();
        let table = reference();
        let managed =
            ManagedTable::try_from(catalog.load_delta_table(&table).await.unwrap()).unwrap();
        let storage = storage_at(
            &managed.location,
            &StorageConfig::default(),
            &HashMap::new(),
        )
        .unwrap();
        TableCoordinator::new(catalog, table, access, storage, managed)
    }
}

fn reference() -> DeltaTableReference {
    DeltaTableReference::try_from_uri("uc://main.sales.orders").unwrap()
}

fn schema() -> StructType {
    StructType::try_new([StructField::new("id", DataType::LONG, true)]).unwrap()
}

fn request() -> ManagedDeltaTableCreate {
    ManagedDeltaTableCreate::new(reference(), schema(), Vec::new(), HashMap::new(), None)
}

fn ids(ids: &[i64]) -> RecordBatch {
    let schema = Schema::new(vec![Field::new("id", ArrowType::Int64, true)]);
    RecordBatch::try_new(
        Arc::new(schema),
        vec![Arc::new(Int64Array::from(ids.to_vec()))],
    )
    .unwrap()
}

/// The ids in `table`, in ascending order.
async fn read(table: &DeltaTable) -> Vec<i64> {
    use futures::TryStreamExt as _;
    let (_, rows) = table.clone().scan_table().await.unwrap();
    let batches: Vec<RecordBatch> = rows.try_collect().await.unwrap();
    let mut ids: Vec<i64> = batches
        .iter()
        .flat_map(|batch| {
            let ids = batch.column(0).as_any().downcast_ref::<Int64Array>();
            ids.unwrap().values().to_vec()
        })
        .collect();
    ids.sort_unstable();
    ids
}

/// All errors in the source chain of `error`, joined.
fn chain(error: &(dyn std::error::Error + 'static)) -> String {
    std::iter::successors(Some(error), |error| error.source())
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" <- ")
}

/// The first error of type `E` in the source chain of `error`.
fn find<'e, E: std::error::Error + 'static>(
    error: &'e (dyn std::error::Error + 'static),
) -> Option<&'e E> {
    std::iter::successors(Some(error), |error| error.source())
        .find_map(|error| error.downcast_ref::<E>())
}

// Opening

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
    let vended = HashMap::from([(String::from("AWS_ACCESS_KEY_ID"), String::from("vended"))]);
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

#[test]
fn the_unpublished_commits_must_lead_to_the_latest_version() {
    let commits = |versions: &[i64]| {
        versions
            .iter()
            .map(|version| Commit::new(*version, 0, format!("{version}.json"), 1, 0))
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_gap_in_the_commits_is_refused_when_a_table_is_opened() {
    let (server, _) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    for version in 1..=3 {
        commit(&writer, version, "txn").await.unwrap();
    }
    server.state().commits.remove(1);
    let error = server.open("READ").await.unwrap_err();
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

#[test]
fn versions_outside_of_the_wire_format_are_refused() {
    assert_eq!(version_to_wire(i64::MAX as u64).unwrap(), i64::MAX);
    let error = version_to_wire(i64::MAX as u64 + 1).unwrap_err();
    assert!(
        matches!(error, CatalogManagedError::VersionOutOfWireRange { actual } if actual == 1 << 63),
        "{error}"
    );
}

// Commits

/// The serialized commit `version` with the transaction `txn_id` and further `actions`.
fn payload(version: Version, txn_id: &str, actions: &[Value]) -> CommitOrBytes {
    let info = json!({"commitInfo": {
        "timestamp": version,
        "inCommitTimestamp": 1000 + version,
        "operation": "WRITE",
        "txnId": txn_id,
    }});
    let lines: Vec<String> = std::iter::once(&info)
        .chain(actions)
        .map(ToString::to_string)
        .collect();
    CommitOrBytes::LogBytes(lines.join("\n").into())
}

async fn commit(
    writer: &TableCoordinator,
    version: Version,
    txn_id: &str,
) -> Result<CommitResponse, TransactionError> {
    writer.commit(version, payload(version, txn_id, &[])).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_that_are_written_can_be_read_and_the_commits_are_published() {
    let (server, table) = Server::with_table().await;
    let table = table.write([ids(&[1, 2])]).await.unwrap();
    let table = table.write([ids(&[3])]).await.unwrap();
    assert_eq!(table.version(), Some(2));
    assert_eq!(read(&table).await, [1, 2, 3]);
    let opened = server.open("READ").await.unwrap();
    assert_eq!(read(&opened).await, [1, 2, 3]);

    let state = server.state();
    assert!(state.published(1).exists() && state.published(2).exists());
    assert!(state.commits.is_empty(), "{:?}", state.commits);
    // A commit that only adds files does not load the table first.
    let commits: Vec<&Value> = state
        .requests
        .iter()
        .filter(|(name, _)| name == TABLE)
        .map(|(_, body)| body)
        .filter(|body| body["updates"][0]["action"] == "add-commit")
        .collect();
    assert_eq!(commits.len(), 2);
    for commit in commits {
        let same_table = json!([{"type": "assert-table-uuid", "uuid": TABLE_ID}]);
        assert_eq!(commit["requirements"], same_table);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_table_opened_for_reading_cannot_commit() {
    let (server, _) = Server::with_table().await;
    let table = server.open("READ").await.unwrap();
    let error = table.write([ids(&[1])]).await.unwrap_err();
    assert!(
        matches!(
            find::<CatalogManagedError>(&error),
            Some(CatalogManagedError::ReadOnlyCommit)
        ),
        "{}",
        chain(&error)
    );
    assert_eq!(server.state().count(TABLE), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn writers_that_meet_both_keep_their_rows() {
    let (server, first) = Server::with_table().await;
    let second = server.open("READ_WRITE").await.unwrap();
    first.write([ids(&[1])]).await.unwrap();
    let table = second.write([ids(&[2])]).await.unwrap();
    assert_eq!(table.version(), Some(2));
    assert_eq!(read(&table).await, [1, 2]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_commit_of_another_writer_is_a_conflict() {
    let (server, _) = Server::with_table().await;
    let first = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    let second = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    commit(&first, 1, "first").await.unwrap();
    let conflict = CommitResponse::Conflict { version: 1 };
    assert_eq!(commit(&second, 1, "second").await.unwrap(), conflict);
    // The winner is known by its transaction once its commit is published.
    server.state().publish_all();
    assert_eq!(commit(&second, 1, "second").await.unwrap(), conflict);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_commit_whose_answer_was_lost_is_not_written_again() {
    for fault in [Fault::LoseAnswer, Fault::LoseAnswerAfterPublication] {
        let (server, table) = Server::with_table().await;
        server.state().faults.push_back(fault.clone());
        let table = table.write([ids(&[1])]).await.unwrap();
        assert_eq!(table.version(), Some(1), "{fault:?}");
        let opened = server.open("READ").await.unwrap();
        assert_eq!(read(&opened).await, [1], "{fault:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_outcome_that_cannot_be_confirmed_is_reported_as_unknown() {
    let (server, _) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    {
        let mut state = server.state();
        state
            .faults
            .push_back(Fault::Refuse(403, "PermissionDeniedException"));
        state.load_faults.push_back((401, "NotAuthorizedException"));
    }
    let error = commit(&writer, 1, "txn").await.unwrap_err();
    let error = find::<CatalogManagedError>(&error).unwrap();
    let CatalogManagedError::OutcomeUnknown { source, reload } = error else {
        panic!("{error}");
    };
    assert_eq!(source.delta_error_type(), Some("PermissionDeniedException"));
    assert_eq!(reload.delta_error_type(), Some("NotAuthorizedException"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_commit_keeps_the_answer_of_the_catalog() {
    let (server, _) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    let refusal = Fault::Refuse(400, "InvalidParameterValueException");
    server.state().faults.push_back(refusal);
    let error = commit(&writer, 1, "txn").await.unwrap_err();
    assert!(matches!(error, TransactionError::LogStoreError { .. }));
    let error = find::<UnityCatalogError>(&error).unwrap();
    assert!(
        matches!(error, UnityCatalogError::DeltaApi { status: 400, .. }),
        "{error}"
    );
    assert_eq!(server.state().latest, json!(0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn commits_are_published_if_the_catalog_accepts_no_further_one() {
    let (server, _) = Server::with_table().await;
    server.state().commit_limit = 2;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    for version in 1..=5 {
        let response = commit(&writer, version, "txn").await.unwrap();
        assert_eq!(response, CommitResponse::Committed, "{version}");
    }
    let state = server.state();
    assert_eq!(state.latest, json!(5));
    assert!(state.published(4).exists() && !state.published(5).exists());
    assert_eq!(state.commits.len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_commit_needs_serialized_actions_and_a_timestamp() {
    let (server, _) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    let error = writer
        .commit(1, CommitOrBytes::TmpCommit(Path::from("_delta_log/tmp")))
        .await
        .unwrap_err();
    assert!(matches!(
        find::<CatalogManagedError>(&error),
        Some(CatalogManagedError::InvalidCommitPayload)
    ));
    for actions in [
        "{\"commitInfo\":{\"timestamp\":1}}",
        "{\"txn\":{\"appId\":\"a\",\"version\":1}}",
    ] {
        let bytes = CommitOrBytes::LogBytes(actions.into());
        let error = writer.commit(1, bytes).await.unwrap_err();
        assert!(matches!(
            find::<CatalogManagedError>(&error),
            Some(CatalogManagedError::InCommitTimestampMissing)
        ));
    }
    assert_eq!(server.state().count(TABLE), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_aborted_commit_keeps_its_staged_file() {
    let (server, _) = Server::with_table().await;
    let writer = server
        .coordinator(DeltaCredentialOperation::ReadWrite)
        .await;
    commit(&writer, 1, "txn").await.unwrap();
    writer.abort(1, payload(1, "txn", &[])).await.unwrap();
    let state = server.state();
    assert!(state.staged(&state.commits[0]).exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_name_that_refers_to_another_table_is_refused() {
    let (server, table) = Server::with_table().await;
    server.state().table_id = OTHER_ID.to_owned();
    let error = table.write([ids(&[1])]).await.unwrap_err();
    assert!(
        matches!(find::<CatalogManagedError>(&error),
            Some(CatalogManagedError::TableIdentityChanged { expected, actual })
                if expected == TABLE_ID && actual == OTHER_ID),
        "{}",
        chain(&error)
    );
    assert_eq!(server.state().latest, json!(0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_table_that_moved_is_refused() {
    let (server, table) = Server::with_table().await;
    server.state().location.push_str("-moved");
    let error = table.log_store().catalog_log_tail().await.err().unwrap();
    assert!(
        matches!(find::<CatalogManagedError>(&error),
            Some(CatalogManagedError::TableLocationChanged { expected, actual })
                if *actual == format!("{expected}-moved")),
        "{}",
        chain(&error)
    );
}

// Publication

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
    assert_eq!(server.state().updates(), Vec::<Value>::new());

    log_store.publish_logs(2).await.unwrap();
    let state = server.state();
    assert!(state.published(1).exists() && state.published(2).exists());
    assert!(!state.published(3).exists());
    assert_eq!(
        state.updates(),
        [json!({"action": "set-latest-backfilled-version", "latest-published-version": 2})]
    );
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
