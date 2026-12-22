use std::fmt::{Display, Formatter};
use std::ops::Range;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use dashmap::DashMap;
use datafusion::common::Result as DataFusionResult;
use datafusion::execution::object_store::{
    DefaultObjectStoreRegistry as DataFusionObjectStoreRegistry, ObjectStoreRegistry,
};
use futures::StreamExt;
use futures::stream::{self, BoxStream};
use object_store::path::Path;
use object_store::{
    CopyOptions, Error as ObjectStoreError, GetOptions, GetResult, ListResult, MultipartUpload,
    ObjectMeta, ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as ObjectStoreResult,
};
use thiserror::Error;
use url::Url;

/// A URL that has a store in every [`ScopedObjectStoreRegistry`] and in no other registry.
const MARKER_URL: &str = "delta-scoped://registry/";
const MAXIMUM_CONCURRENT_DELETES: usize = 10;
const SCOPED_STORE_NAME: &str = "DeltaScopedObjectStore";

#[derive(Debug, Error)]
enum ScopedObjectStoreError {
    #[error("No table-scoped object store is registered for {operation} at {path}.")]
    Unregistered {
        operation: &'static str,
        path: String,
    },
    #[error(
        "Object-store {operation} cannot cross table credential scopes from {source_path} to {destination_path}."
    )]
    CrossScope {
        operation: &'static str,
        source_path: String,
        destination_path: String,
    },
}

impl From<ScopedObjectStoreError> for ObjectStoreError {
    fn from(error: ScopedObjectStoreError) -> Self {
        Self::Generic {
            store: SCOPED_STORE_NAME,
            source: Box::new(error),
        }
    }
}

fn origin_key(url: &Url) -> String {
    format!(
        "{}://{}",
        url.scheme(),
        &url[url::Position::BeforeHost..url::Position::AfterPort]
    )
}

/// A registered table path and its store.
struct TableScope {
    prefix: Path,
    store: Arc<dyn ObjectStore>,
}

/// The stores of the tables of one origin, by the path of the table.
#[derive(Debug, Clone)]
struct TableScopedObjectStore {
    origin: String,
    stores: Arc<DashMap<Path, Arc<dyn ObjectStore>>>,
}

impl TableScopedObjectStore {
    fn new(origin: String) -> Self {
        Self {
            origin,
            stores: Arc::default(),
        }
    }

    /// The longest registered path that is `location` or lies above it.
    fn resolve(&self, operation: &'static str, location: &Path) -> ObjectStoreResult<TableScope> {
        std::iter::successors(Some(location.clone()), Path::parent)
            .find_map(|prefix| {
                let store = Arc::clone(self.stores.get(&prefix)?.value());
                Some(TableScope { prefix, store })
            })
            .ok_or_else(|| {
                ScopedObjectStoreError::Unregistered {
                    operation,
                    path: location.to_string(),
                }
                .into()
            })
    }

    fn resolve_pair(
        &self,
        operation: &'static str,
        source_path: &Path,
        destination_path: &Path,
    ) -> ObjectStoreResult<Arc<dyn ObjectStore>> {
        let source = self.resolve(operation, source_path)?;
        let destination = self.resolve(operation, destination_path)?;
        if source.prefix != destination.prefix {
            return Err(ScopedObjectStoreError::CrossScope {
                operation,
                source_path: source_path.to_string(),
                destination_path: destination_path.to_string(),
            }
            .into());
        }
        Ok(source.store)
    }
}

impl Display for TableScopedObjectStore {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "TableScopedObjectStore({})", self.origin)
    }
}

#[async_trait]
#[deny(clippy::missing_trait_methods)]
impl ObjectStore for TableScopedObjectStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        let scope = self.resolve("put", location)?;
        scope.store.put_opts(location, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        let scope = self.resolve("put_multipart", location)?;
        scope.store.put_multipart_opts(location, options).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> ObjectStoreResult<GetResult> {
        let scope = self.resolve("get", location)?;
        scope.store.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> ObjectStoreResult<Vec<Bytes>> {
        let scope = self.resolve("get_ranges", location)?;
        scope.store.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<Path>>,
    ) -> BoxStream<'static, ObjectStoreResult<Path>> {
        let stores = self.clone();
        locations
            .map(move |location| {
                let stores = stores.clone();
                async move {
                    let location = location?;
                    let scope = stores.resolve("delete", &location)?;
                    scope.store.delete(&location).await?;
                    Ok(location)
                }
            })
            .buffered(MAXIMUM_CONCURRENT_DELETES)
            .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        match self.resolve("list", prefix.unwrap_or(&Path::ROOT)) {
            Ok(scope) => scope.store.list(prefix),
            Err(error) => stream::iter([Err(error)]).boxed(),
        }
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        match self.resolve("list_with_offset", prefix.unwrap_or(&Path::ROOT)) {
            Ok(scope) => scope.store.list_with_offset(prefix, offset),
            Err(error) => stream::iter([Err(error)]).boxed(),
        }
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> ObjectStoreResult<ListResult> {
        let scope = self.resolve("list_with_delimiter", prefix.unwrap_or(&Path::ROOT))?;
        scope.store.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> ObjectStoreResult<()> {
        let store = self.resolve_pair("copy", from, to)?;
        store.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> ObjectStoreResult<()> {
        let store = self.resolve_pair("rename", from, to)?;
        store.rename_opts(from, to, options).await
    }
}

/// An object store registry that has a store for each registered path.
#[derive(Debug, Default)]
pub(super) struct ScopedObjectStoreRegistry {
    fallback: DataFusionObjectStoreRegistry,
    stores: DashMap<String, Arc<TableScopedObjectStore>>,
}

/// Whether `registry` is a [`ScopedObjectStoreRegistry`] or a wrapper around one.
///
/// A runtime shows its registry only as a trait object. So this asks for the store of
/// [`MARKER_URL`], which no other registry has.
pub(super) fn keeps_table_stores(registry: &dyn ObjectStoreRegistry) -> bool {
    Url::parse(MARKER_URL).is_ok_and(|url| registry.get_store(&url).is_ok())
}

impl ObjectStoreRegistry for ScopedObjectStoreRegistry {
    fn register_store(
        &self,
        url: &Url,
        store: Arc<dyn ObjectStore>,
    ) -> Option<Arc<dyn ObjectStore>> {
        let prefix = Path::from_url_path(url.path()).ok()?;
        let origin = origin_key(url);
        self.stores
            .entry(origin.clone())
            .or_insert_with(|| Arc::new(TableScopedObjectStore::new(origin)))
            .stores
            .insert(prefix, store)
    }

    fn get_store(&self, url: &Url) -> DataFusionResult<Arc<dyn ObjectStore>> {
        let origin = origin_key(url);
        if let Some(stores) = self.stores.get(&origin) {
            return Ok(Arc::clone(stores.value()) as Arc<dyn ObjectStore>);
        }
        if url.as_str() == MARKER_URL {
            return Ok(Arc::new(TableScopedObjectStore::new(origin)));
        }
        self.fallback.get_store(url)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use futures::TryStreamExt;
    use object_store::memory::InMemory;
    use tokio::sync::mpsc::unbounded_channel;

    use crate::test_utils::object_store::{
        RecordedObjectStoreOperation as Recorded, RecordedPathKind, RecordingObjectStore,
        drain_recorded_object_store_operations,
    };

    fn url(url: &str) -> Url {
        Url::parse(url).unwrap()
    }

    fn memory() -> Arc<dyn ObjectStore> {
        Arc::new(InMemory::new())
    }

    /// The store of the bucket in which each URL has its own store.
    fn bucket<const N: usize>(tables: [(&str, &Arc<dyn ObjectStore>); N]) -> Arc<dyn ObjectStore> {
        let registry = ScopedObjectStoreRegistry::default();
        for (table, store) in tables {
            assert!(
                registry
                    .register_store(&url(table), Arc::clone(store))
                    .is_none()
            );
        }
        registry.get_store(&url("s3://bucket")).unwrap()
    }

    async fn read(store: &dyn ObjectStore, path: &str) -> Option<Bytes> {
        match store.get(&Path::from(path)).await {
            Ok(object) => Some(object.bytes().await.unwrap()),
            Err(ObjectStoreError::NotFound { .. }) => None,
            Err(error) => panic!("{error}"),
        }
    }

    async fn locations(
        objects: BoxStream<'static, ObjectStoreResult<ObjectMeta>>,
    ) -> ObjectStoreResult<Vec<String>> {
        objects
            .map_ok(|object| object.location.to_string())
            .try_collect()
            .await
    }

    #[tokio::test]
    async fn every_operation_reaches_the_store_of_the_table() {
        let (table, other) = (memory(), memory());
        let (sender, mut operations) = unbounded_channel();
        let recording: Arc<dyn ObjectStore> = Arc::new(RecordingObjectStore::with_operations(
            Arc::clone(&table),
            sender,
        ));
        let bucket = bucket([
            ("s3://bucket/tenant/one", &recording),
            ("s3://bucket/tenant/two", &other),
        ]);
        let [a, b, c, d] = ["a", "b", "c", "d"].map(|name| Path::from("tenant/one").join(name));

        bucket.put(&a, "first".into()).await.unwrap();
        assert_eq!(
            read(table.as_ref(), a.as_ref()).await.unwrap(),
            "first".as_bytes()
        );
        let mut upload = bucket.put_multipart(&b).await.unwrap();
        upload.put_part("second".into()).await.unwrap();
        upload.complete().await.unwrap();
        assert_eq!(
            read(table.as_ref(), b.as_ref()).await.unwrap(),
            "second".as_bytes()
        );
        bucket.copy(&b, &c).await.unwrap();
        bucket.rename(&a, &d).await.unwrap();

        assert_eq!(
            read(bucket.as_ref(), d.as_ref()).await.unwrap(),
            "first".as_bytes()
        );
        assert_eq!(read(bucket.as_ref(), a.as_ref()).await, None);
        drain_recorded_object_store_operations(&mut operations).await;
        let ranges = [0..2, 4..6];
        assert_eq!(
            bucket.get_ranges(&c, &ranges).await.unwrap(),
            ["se".as_bytes(), "nd".as_bytes()]
        );
        let prefix = Path::from("tenant/one");
        assert_eq!(
            locations(bucket.list(Some(&prefix))).await.unwrap(),
            ["tenant/one/b", "tenant/one/c", "tenant/one/d"]
        );
        assert_eq!(
            locations(bucket.list_with_offset(Some(&prefix), &b))
                .await
                .unwrap(),
            ["tenant/one/c", "tenant/one/d"]
        );
        // The store itself starts the listing after the offset and reads both ranges in one call.
        assert_eq!(
            drain_recorded_object_store_operations(&mut operations).await,
            [
                Recorded::GetRanges(RecordedPathKind::Other, ranges.to_vec()),
                Recorded::List(RecordedPathKind::Other),
                Recorded::ListWithOffset(RecordedPathKind::Other),
            ]
        );
        let listed = bucket.list_with_delimiter(Some(&prefix)).await.unwrap();
        assert_eq!(listed.objects.len(), 3);
        assert_eq!(listed.common_prefixes, []);

        bucket.delete(&b).await.unwrap();
        assert_eq!(
            locations(table.list(None)).await.unwrap(),
            ["tenant/one/c", "tenant/one/d"]
        );
        assert_eq!(
            locations(other.list(None)).await.unwrap(),
            Vec::<String>::new()
        );
    }

    #[tokio::test]
    async fn a_path_belongs_to_the_nearest_table_above_it() {
        let [root, outer, inner] = [memory(), memory(), memory()];
        let bucket = bucket([
            ("s3://bucket", &root),
            ("s3://bucket/a%20b/table", &outer),
            ("s3://bucket/a%20b/table/nested/", &inner),
        ]);

        for (path, store) in [
            ("file", &root),
            ("a b/file", &root),
            ("a b/table-two/file", &root),
            ("a b/table", &outer),
            ("a b/table/file", &outer),
            ("a b/table/nested-two/file", &outer),
            ("a b/table/nested/file", &inner),
            ("a b/table/nested/deeper/file", &inner),
        ] {
            bucket.put(&Path::from(path), path.into()).await.unwrap();
            assert_eq!(
                read(store.as_ref(), path).await.unwrap(),
                path.as_bytes(),
                "{path}"
            );
        }
        assert_eq!(locations(root.list(None)).await.unwrap().len(), 3);
        assert_eq!(locations(outer.list(None)).await.unwrap().len(), 3);
        assert_eq!(locations(inner.list(None)).await.unwrap().len(), 2);
    }

    fn scope_error(error: ObjectStoreError) -> ScopedObjectStoreError {
        let ObjectStoreError::Generic { store, source } = error else {
            panic!("{error} is not an error of the scoped store");
        };
        assert_eq!(store, SCOPED_STORE_NAME);
        *source.downcast().unwrap()
    }

    #[tokio::test]
    async fn every_operation_refuses_a_path_without_a_store() {
        let bucket = bucket([("s3://bucket/tenant/one", &memory())]);
        let path = Path::from("tenant/two/file");
        let own = Path::from("tenant/one/file");
        let above = Path::from("tenant");

        let refusals = [
            (
                "put",
                &path,
                bucket.put(&path, "".into()).await.unwrap_err(),
            ),
            (
                "put_multipart",
                &path,
                bucket.put_multipart(&path).await.unwrap_err(),
            ),
            ("get", &path, bucket.get(&path).await.unwrap_err()),
            (
                "get_ranges",
                &path,
                bucket
                    .get_ranges(&path, std::slice::from_ref(&(0..1)))
                    .await
                    .unwrap_err(),
            ),
            ("delete", &path, bucket.delete(&path).await.unwrap_err()),
            (
                "list",
                &above,
                locations(bucket.list(Some(&above))).await.unwrap_err(),
            ),
            (
                "list",
                &Path::ROOT,
                locations(bucket.list(None)).await.unwrap_err(),
            ),
            (
                "list_with_offset",
                &above,
                locations(bucket.list_with_offset(Some(&above), &own))
                    .await
                    .unwrap_err(),
            ),
            (
                "list_with_delimiter",
                &Path::ROOT,
                bucket.list_with_delimiter(None).await.unwrap_err(),
            ),
            ("copy", &path, bucket.copy(&path, &own).await.unwrap_err()),
            ("copy", &path, bucket.copy(&own, &path).await.unwrap_err()),
            (
                "rename",
                &path,
                bucket.rename(&own, &path).await.unwrap_err(),
            ),
        ];

        for (expected_operation, expected_path, error) in refusals {
            let ScopedObjectStoreError::Unregistered { operation, path } = scope_error(error)
            else {
                panic!("{expected_operation} is refused for another reason");
            };
            assert_eq!(operation, expected_operation);
            assert_eq!(path, expected_path.as_ref());
        }
    }

    #[tokio::test]
    async fn copy_and_rename_stay_in_one_table() {
        let bucket = bucket([
            ("s3://bucket/one", &memory()),
            ("s3://bucket/two", &memory()),
        ]);
        let (from, to) = (Path::from("one/file"), Path::from("two/file"));
        bucket.put(&from, "row".into()).await.unwrap();

        for (expected, error) in [
            ("copy", bucket.copy(&from, &to).await.unwrap_err()),
            ("rename", bucket.rename(&from, &to).await.unwrap_err()),
        ] {
            let ScopedObjectStoreError::CrossScope {
                operation,
                source_path,
                destination_path,
            } = scope_error(error)
            else {
                panic!("{expected} is refused for another reason");
            };
            assert_eq!(operation, expected);
            assert_eq!(source_path, "one/file");
            assert_eq!(destination_path, "two/file");
        }
        assert_eq!(
            read(bucket.as_ref(), "one/file").await.unwrap(),
            "row".as_bytes()
        );
        assert_eq!(read(bucket.as_ref(), "two/file").await, None);
    }

    #[tokio::test]
    async fn a_delete_continues_after_a_path_without_a_store() {
        let table = memory();
        let bucket = bucket([("s3://bucket/one", &table)]);
        for path in ["one/a", "one/b", "one/c"] {
            bucket.put(&Path::from(path), "".into()).await.unwrap();
        }

        let paths = ["one/a", "two/a", "one/c"].map(|path| Ok(Path::from(path)));
        let results: Vec<_> = bucket
            .delete_stream(stream::iter(paths).boxed())
            .map(|result| result.map(|path| path.to_string()).map_err(scope_error))
            .collect()
            .await;

        let [Ok(first), Err(refused), Ok(last)] = results.as_slice() else {
            panic!("{results:?}");
        };
        assert_eq!([first, last], ["one/a", "one/c"]);
        assert!(
            matches!(refused, ScopedObjectStoreError::Unregistered { path, .. } if path == "two/a")
        );
        assert_eq!(locations(table.list(None)).await.unwrap(), ["one/b"]);
    }

    #[tokio::test]
    async fn a_new_store_replaces_only_the_store_of_its_path() {
        let registry = ScopedObjectStoreRegistry::default();
        let [first, second, other] = [memory(), memory(), memory()];
        let table = url("s3://bucket/one");
        registry.register_store(&table, Arc::clone(&first));
        registry.register_store(&url("s3://bucket/two"), Arc::clone(&other));
        let bucket = registry.get_store(&table).unwrap();

        let replaced = registry.register_store(&table, Arc::clone(&second));

        assert!(Arc::ptr_eq(&replaced.unwrap(), &first));
        for path in ["one/file", "two/file"] {
            bucket.put(&Path::from(path), "".into()).await.unwrap();
        }
        assert_eq!(
            locations(first.list(None)).await.unwrap(),
            Vec::<String>::new()
        );
        assert_eq!(locations(second.list(None)).await.unwrap(), ["one/file"]);
        assert_eq!(locations(other.list(None)).await.unwrap(), ["two/file"]);
    }

    #[test]
    fn each_origin_has_its_own_store() {
        let registry = ScopedObjectStoreRegistry::default();
        for table in ["s3://bucket/table", "s3://bucket:9000/table"] {
            registry.register_store(&url(table), memory());
        }

        let names = ["s3://bucket/x", "s3://bucket:9000/"]
            .map(|origin| registry.get_store(&url(origin)).unwrap().to_string());
        assert_eq!(
            names,
            [
                "TableScopedObjectStore(s3://bucket)",
                "TableScopedObjectStore(s3://bucket:9000)"
            ]
        );
        assert!(registry.get_store(&url("s3://other/table")).is_err());
        assert!(registry.get_store(&url("gs://bucket/table")).is_err());
        // DataFusion's registry gives the local file system.
        assert!(registry.get_store(&url("file:///table")).is_ok());
    }

    /// A registry of an application, which passes everything on.
    #[derive(Debug)]
    struct Wrapper(Arc<dyn ObjectStoreRegistry>);

    impl ObjectStoreRegistry for Wrapper {
        fn register_store(
            &self,
            url: &Url,
            store: Arc<dyn ObjectStore>,
        ) -> Option<Arc<dyn ObjectStore>> {
            self.0.register_store(url, store)
        }

        fn get_store(&self, url: &Url) -> DataFusionResult<Arc<dyn ObjectStore>> {
            self.0.get_store(url)
        }
    }

    #[test]
    fn a_registry_with_table_stores_is_recognized_behind_a_wrapper() {
        let scoped = Arc::new(ScopedObjectStoreRegistry::default());
        let default = Arc::new(DataFusionObjectStoreRegistry::new());
        assert!(keeps_table_stores(scoped.as_ref()));
        assert!(!keeps_table_stores(default.as_ref()));
        assert!(keeps_table_stores(&Wrapper(scoped)));
        assert!(!keeps_table_stores(&Wrapper(default)));
    }
}
