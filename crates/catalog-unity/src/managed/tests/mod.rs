//! A Unity Catalog that keeps the state of one table in memory and its files in a directory, and
//! the tests against it.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use deltalake_core::arrow::array::{Array as _, Int64Array, RecordBatch};
use deltalake_core::arrow::datatypes::{DataType as ArrowType, Field, Schema};
use deltalake_core::kernel::transaction::TransactionError;
use deltalake_core::kernel::{Action, DataType, StructField, StructType, new_metadata};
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

mod changes;
mod commits;
mod creation;
mod maintenance;
mod opening;

const TABLE_ID: &str = "7c9e6679-7425-40de-944b-e07fc1f90ae7";
const OTHER_ID: &str = "0b0c8d9e-1c1f-4c43-8e0d-3a5a0e6d8f11";
const API: &str = "/api/2.1/unity-catalog/delta/v1/";
const CREATE: &str = "POST catalogs/main/schemas/sales/tables";
const UPDATE: &str = "POST catalogs/main/schemas/sales/tables/orders";

/// The HTTP status and the error type of a refused request.
type Refusal = (u16, &'static str);

const TOO_MANY_COMMITS: Refusal = (429, "ResourceExhaustedException");
/// How often the client repeats a request that failed with a status like 429 or 504.
const CLIENT_RETRIES: usize = 3;

/// What the catalog does with the next request that creates or changes the table.
#[derive(Debug, Clone, PartialEq)]
enum Fault {
    /// Apply it, but answer that the gateway timed out.
    LoseAnswer,
    /// Apply it, publish the commit, and answer that the gateway timed out.
    LoseAnswerAfterPublication,
    Refuse(Refusal),
    /// Refuse it, because another client has just created a table with the same name.
    TakeName,
}

/// The state of the catalog. The answers follow the Delta API of Unity Catalog.
#[derive(Debug)]
struct State {
    root: PathBuf,
    table_id: String,
    location: String,
    table_type: &'static str,
    etag: u32,
    /// Whether another client changes the table right after the next answer about it.
    is_changed_after_load: bool,
    /// Whether the table exists, that is, whether its creation is complete.
    exists: bool,
    /// The columns, properties and so on, as the last requests set them.
    attributes: Value,
    /// Commits that are not published yet, the latest first.
    commits: Vec<Value>,
    latest: Value,
    /// The number of unpublished commits that the catalog accepts.
    commit_limit: usize,
    credentials: Vec<Value>,
    staging_credentials: Vec<Value>,
    required_protocol: Value,
    required_properties: Value,
    endpoints: Vec<&'static str>,
    faults: VecDeque<Fault>,
    load_faults: VecDeque<Refusal>,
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
            is_changed_after_load: false,
            exists: false,
            attributes: json!({"columns": {"type": "struct", "fields": []}, "properties": {}}),
            commits: Vec::new(),
            latest: json!(0),
            commit_limit: 50,
            required_protocol: json!({
                "min-reader-version": 3,
                "min-writer-version": 7,
                "reader-features": ["catalogManaged"],
                "writer-features": ["catalogManaged", "inCommitTimestamp"],
            }),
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
                Some(refusal) => failure(refusal),
                None if self.exists => {
                    let table = success(&self.table());
                    if std::mem::take(&mut self.is_changed_after_load) {
                        self.etag += 1;
                    }
                    table
                }
                None => failure((404, "NoSuchTableException")),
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
                "required-protocol": self.required_protocol,
                "required-properties": self.required_properties,
            })),
            "GET staging-tables/7c9e6679-7425-40de-944b-e07fc1f90ae7/credentials" => {
                success(&json!({"storage-credentials": [credential(&self.location, "READ_WRITE")]}))
            }
            CREATE => self.change(|state| state.create(&body)),
            UPDATE => self.change(|state| state.update(&body)),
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
                "columns": self.attributes["columns"],
                "properties": self.attributes["properties"],
            },
            "commits": self.commits,
            "latest-table-version": self.latest,
        })
    }

    fn change(
        &mut self,
        change: impl FnOnce(&mut Self) -> Result<(), Refusal>,
    ) -> HttpMockResponse {
        let fault = self.faults.pop_front();
        match fault {
            Some(Fault::Refuse(refusal)) => return failure(refusal),
            Some(Fault::TakeName) => {
                self.exists = true;
                self.table_id = OTHER_ID.to_owned();
                return failure((409, "TableAlreadyExistsException"));
            }
            Some(Fault::LoseAnswer | Fault::LoseAnswerAfterPublication) | None => {}
        }
        if let Err(refusal) = change(self) {
            return failure(refusal);
        }
        self.etag += 1;
        if fault.is_none() {
            return success(&self.table());
        }
        if fault == Some(Fault::LoseAnswerAfterPublication) {
            self.publish_all();
        }
        failure((504, "GatewayTimeout"))
    }

    fn create(&mut self, request: &Value) -> Result<(), Refusal> {
        if self.exists {
            return Err((409, "TableAlreadyExistsException"));
        }
        assert_eq!(request["location"], *self.location);
        assert!(self.published(0).exists(), "the table has a version 0");
        self.exists = true;
        self.attributes = request.clone();
        Ok(())
    }

    /// Check the requirements of `request`, then apply its updates.
    fn update(&mut self, request: &Value) -> Result<(), Refusal> {
        for requirement in request["requirements"].as_array().unwrap() {
            let holds = match requirement["type"].as_str().unwrap() {
                "assert-table-uuid" => requirement["uuid"] == *self.table_id,
                "assert-etag" => requirement["etag"] == json!(self.etag.to_string()),
                requirement => panic!("unknown requirement {requirement}"),
            };
            if !holds {
                return Err((409, "UpdateRequirementConflictException"));
            }
        }
        let updates = request["updates"].as_array().unwrap();
        for update in updates {
            if update["action"] == "add-commit" {
                self.ratify(&update["commit"])?;
            }
        }
        for update in updates {
            self.apply(update);
        }
        Ok(())
    }

    fn apply(&mut self, update: &Value) {
        let attributes = self.attributes.as_object_mut().unwrap();
        let mut set = |attribute: &str| {
            attributes.insert(attribute.to_owned(), update[attribute].clone());
        };
        match update["action"].as_str().unwrap() {
            "add-commit" => {}
            "set-latest-backfilled-version" => {
                let published = update["latest-published-version"].as_i64().unwrap();
                self.commits
                    .retain(|commit| commit["version"].as_i64().unwrap() > published);
            }
            "set-columns" => set("columns"),
            "set-partition-columns" => set("partition-columns"),
            "set-table-comment" => set("comment"),
            "set-protocol" => set("protocol"),
            "set-properties" => extend(&mut self.attributes["properties"], &update["updates"]),
            "set-domain-metadata" => extend(&mut self.attributes["domains"], &update["updates"]),
            "remove-properties" => remove(&mut self.attributes["properties"], &update["removals"]),
            "remove-domain-metadata" => {
                remove(&mut self.attributes["domains"], &update["domains"]);
            }
            action => panic!("unknown update {action}"),
        }
    }

    fn ratify(&mut self, commit: &Value) -> Result<(), Refusal> {
        if commit["version"].as_i64().unwrap() != self.latest.as_i64().unwrap() + 1 {
            return Err((409, "CommitVersionConflictException"));
        }
        if self.commits.len() >= self.commit_limit {
            return Err(TOO_MANY_COMMITS);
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

    /// The requirements and the updates of each request that asked for a change of the table. The
    /// updates are given without a commit.
    fn changes(&self) -> Vec<(Value, Vec<Value>)> {
        self.requests
            .iter()
            .filter(|(name, _)| name == UPDATE)
            .map(|(_, body)| {
                let mut updates = body["updates"].as_array().unwrap().clone();
                updates.retain(|update| update["action"] != "add-commit");
                (body["requirements"].clone(), updates)
            })
            .collect()
    }

    fn count(&self, name: &str) -> usize {
        self.requests
            .iter()
            .filter(|(request, _)| request == name)
            .count()
    }
}

fn extend(object: &mut Value, entries: &Value) {
    if object.is_null() {
        *object = json!({});
    }
    let entries = entries.as_object().unwrap().clone();
    object.as_object_mut().unwrap().extend(entries);
}

fn remove(object: &mut Value, keys: &Value) {
    let object = object.as_object_mut().unwrap();
    for key in keys.as_array().unwrap() {
        object.remove(key.as_str().unwrap()).unwrap();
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

fn failure((status, error_type): Refusal) -> HttpMockResponse {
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

/// A metadata action for the table of [`schema`] with `properties`.
fn metadata<const N: usize>(properties: [(&str, &str); N]) -> Value {
    let metadata = new_metadata(&schema(), Vec::<String>::new(), properties).unwrap();
    serde_json::to_value(Action::Metadata(metadata)).unwrap()
}
