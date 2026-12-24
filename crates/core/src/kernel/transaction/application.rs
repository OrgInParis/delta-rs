#[cfg(feature = "datafusion")]
#[cfg(test)]
mod tests {
    use delta_kernel::table_features::TableFeature;
    use futures::TryStreamExt as _;

    use crate::{
        DeltaResult, DeltaTable, DeltaTableBuilder, DeltaTableError, checkpoints, ensure_table_uri,
        kernel::{
            Action, Add, DataType, DomainMetadata, Protocol, TableFeatures, Transaction, Version,
            transaction::{
                CommitBuilder, CommitConflictError, CommitOrder, CommitProperties, Succession,
                TransactionError,
            },
        },
        protocol::{DeltaOperation, SaveMode},
        writer::test_utils::get_record_batch,
    };

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_app_txn_workload() {
        // Test that the transaction ids can be read from different scenarios
        // 1. Write new table to storage
        // 2. Read new table
        // 3. Write to table a new txn id and then update a different table state that uses the same underlying table
        // 4. Write a checkpoint and read that checkpoint.

        let tmp_dir = tempfile::tempdir().unwrap();
        let tmp_path = std::fs::canonicalize(tmp_dir.path()).unwrap();

        let batch = get_record_batch(None, false);
        let table = DeltaTable::try_from_url(ensure_table_uri(tmp_path.to_str().unwrap()).unwrap())
            .await
            .unwrap()
            .write(vec![batch.clone()])
            .with_save_mode(SaveMode::ErrorIfExists)
            .with_partition_columns(["modified"])
            .with_commit_properties(
                CommitProperties::default()
                    .with_application_transaction(Transaction::new("my-app", 1)),
            )
            .await
            .unwrap();
        let state = table.snapshot().unwrap();
        assert_eq!(state.version(), 0);
        assert_eq!(state.log_data().num_files(), 2);

        let app_txn = table
            .snapshot()
            .unwrap()
            .transaction_version(&table.log_store(), "my-app")
            .await
            .unwrap();
        assert_eq!(app_txn, Some(1));

        let log_store = table.log_store();
        let txn_version = table
            .snapshot()
            .unwrap()
            .transaction_version(log_store.as_ref(), "my-app")
            .await
            .unwrap();
        assert_eq!(txn_version, Some(1));

        // Test Txn Id can be read from existing table

        let mut table2 =
            DeltaTableBuilder::from_url(ensure_table_uri(tmp_path.to_str().unwrap()).unwrap())
                .unwrap()
                .load()
                .await
                .unwrap();
        let app_txn2 = table2
            .snapshot()
            .unwrap()
            .transaction_version(&table2.log_store(), "my-app")
            .await
            .unwrap();

        assert_eq!(app_txn2, Some(1));
        let txn_version = table2
            .snapshot()
            .unwrap()
            .transaction_version(log_store.as_ref(), "my-app")
            .await
            .unwrap();
        assert_eq!(txn_version, Some(1));

        // Write new data to the table and check that `update` functions work

        let table = table
            .write(vec![get_record_batch(None, false)])
            .with_commit_properties(
                CommitProperties::default()
                    .with_application_transaction(Transaction::new("my-app", 3)),
            )
            .await
            .unwrap();

        assert_eq!(table.version(), Some(1));
        let app_txn = table
            .snapshot()
            .unwrap()
            .transaction_version(&table.log_store(), "my-app")
            .await
            .unwrap();
        assert_eq!(app_txn, Some(3));
        let txn_version = table
            .snapshot()
            .unwrap()
            .transaction_version(log_store.as_ref(), "my-app")
            .await
            .unwrap();
        assert_eq!(txn_version, Some(3));

        table2.update_incremental(None).await.unwrap();
        assert_eq!(table2.version(), Some(1));
        let app_txn2 = table2
            .snapshot()
            .unwrap()
            .transaction_version(&table2.log_store(), "my-app")
            .await
            .unwrap();
        assert_eq!(app_txn2, Some(3));
        let txn_version = table2
            .snapshot()
            .unwrap()
            .transaction_version(log_store.as_ref(), "my-app")
            .await
            .unwrap();
        assert_eq!(txn_version, Some(3));

        // Create a checkpoint and then load
        checkpoints::create_checkpoint(&table).await.unwrap();
        let table3 =
            DeltaTableBuilder::from_url(ensure_table_uri(tmp_path.to_str().unwrap()).unwrap())
                .unwrap()
                .load()
                .await
                .unwrap();
        let app_txn3 = table3
            .snapshot()
            .unwrap()
            .transaction_version(&table3.log_store(), "my-app")
            .await
            .unwrap();
        assert_eq!(app_txn3, Some(3));
        assert_eq!(table3.version(), Some(1));
        let txn_version = table3
            .snapshot()
            .unwrap()
            .transaction_version(log_store.as_ref(), "my-app")
            .await
            .unwrap();
        assert_eq!(txn_version, Some(3));
    }

    fn domain(name: &str) -> DomainMetadata {
        DomainMetadata {
            domain: name.to_owned(),
            configuration: String::from("{\"position\":1}"),
            removed: false,
        }
    }

    #[tokio::test]
    async fn a_commit_that_adds_the_feature_can_hold_domain_metadata() {
        let table = DeltaTable::new_in_memory()
            .write(vec![get_record_batch(None, false)])
            .await
            .unwrap();
        let protocol: Protocol = serde_json::from_value(serde_json::json!({
            "minReaderVersion": 1,
            "minWriterVersion": 7,
            "writerFeatures": ["domainMetadata"]
        }))
        .unwrap();
        let operation = DeltaOperation::AddFeature {
            name: vec![TableFeatures::DomainMetadata],
        };
        let properties = CommitProperties::default().with_domain_metadata([domain("a")]);
        let commit = CommitBuilder::from(properties)
            .with_actions(vec![Action::Protocol(protocol)])
            .build(
                Some(table.snapshot().unwrap()),
                table.log_store(),
                operation,
            )
            .await
            .unwrap();
        let committed = commit.snapshot();
        let configuration = committed.domain_metadata(&table.log_store(), "a").await;
        assert_eq!(configuration.unwrap().as_deref(), Some("{\"position\":1}"));
    }

    #[tokio::test]
    async fn domain_metadata_is_checked_when_a_table_is_created() {
        let create = |features: &[&str], domains: Vec<DomainMetadata>| {
            let protocol: Protocol = serde_json::from_value(serde_json::json!({
                "minReaderVersion": 1,
                "minWriterVersion": 7,
                "writerFeatures": features
            }))
            .unwrap();
            DeltaTable::new_in_memory()
                .create()
                .with_column("id", DataType::LONG, true, None)
                .with_actions([Action::Protocol(protocol)])
                .with_commit_properties(CommitProperties::default().with_domain_metadata(domains))
        };

        let error = create(&["appendOnly"], vec![domain("a")])
            .await
            .unwrap_err();
        assert!(
            matches!(
                &error,
                DeltaTableError::Transaction {
                    source: TransactionError::TableFeaturesRequired(TableFeature::DomainMetadata)
                }
            ),
            "{error:?}"
        );
        let error = create(
            &["domainMetadata"],
            vec![domain("a"), domain("b"), domain("a")],
        )
        .await
        .unwrap_err();
        assert!(
            matches!(
                &error,
                DeltaTableError::Transaction {
                    source: TransactionError::ConflictingDomainMetadata { domain }
                } if domain == "a"
            ),
            "{error:?}"
        );

        let table = create(&["domainMetadata"], vec![domain("a"), domain("b")])
            .await
            .unwrap();
        for name in ["a", "b"] {
            let created = table.snapshot().unwrap();
            let configuration = created.domain_metadata(&table.log_store(), name).await;
            assert_eq!(
                configuration.unwrap().as_deref(),
                Some("{\"position\":1}"),
                "{name}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn user_domain_metadata_requires_the_feature_and_survives_a_checkpoint() {
        let temporary = tempfile::tempdir().unwrap();
        let location = std::fs::canonicalize(temporary.path()).unwrap();
        let batch = get_record_batch(None, false);
        let table = DeltaTable::try_from_url(ensure_table_uri(location.to_str().unwrap()).unwrap())
            .await
            .unwrap()
            .write(vec![batch.clone()])
            .await
            .unwrap();
        let domain = domain("application.position");

        let refused = table
            .clone()
            .write(vec![batch.clone()])
            .with_commit_properties(
                CommitProperties::default().with_domain_metadata([domain.clone()]),
            )
            .await;
        assert!(matches!(
            refused,
            Err(DeltaTableError::Transaction {
                source: TransactionError::TableFeaturesRequired(TableFeature::DomainMetadata)
            })
        ));

        let table = table
            .add_feature()
            .with_feature(TableFeatures::DomainMetadata)
            .with_allow_protocol_versions_increase(true)
            .await
            .unwrap()
            .write(vec![batch])
            .with_commit_properties(CommitProperties::default().with_domain_metadata([domain]))
            .await
            .unwrap();
        let persisted = table
            .snapshot()
            .unwrap()
            .domain_metadata(&table.log_store(), "application.position")
            .await
            .unwrap();
        assert_eq!(persisted.as_deref(), Some("{\"position\":1}"));

        checkpoints::create_checkpoint(&table).await.unwrap();
        let reopened =
            DeltaTableBuilder::from_url(ensure_table_uri(location.to_str().unwrap()).unwrap())
                .unwrap()
                .load()
                .await
                .unwrap();
        let checkpointed = reopened
            .snapshot()
            .unwrap()
            .domain_metadata(&reopened.log_store(), "application.position")
            .await
            .unwrap();
        assert_eq!(checkpointed.as_deref(), Some("{\"position\":1}"));
    }

    /// A commit that follows the version it is told, with the position and the transaction of
    /// that version.
    #[derive(Debug)]
    struct After(tokio::sync::watch::Receiver<Option<Version>>);

    #[async_trait::async_trait]
    impl CommitOrder for After {
        async fn follow(&self) -> DeltaResult<Succession> {
            let mut made = self.0.clone();
            let predecessor = made.wait_for(Option::is_some).await;
            let predecessor = predecessor
                .ok()
                .and_then(|version| *version)
                .ok_or_else(|| DeltaTableError::generic("the commit before failed"))?;
            let mut position = domain("position");
            position.configuration = predecessor.to_string();
            Ok(Succession {
                predecessor,
                metadata: [("after".to_owned(), predecessor.into())].into(),
                app_transactions: vec![Transaction::new("writer", predecessor as i64)],
                domain_metadata: vec![position],
            })
        }
    }

    /// A table with two partitions of `modified`, at version 1
    async fn partitioned() -> DeltaTable {
        DeltaTable::new_in_memory()
            .write(vec![get_record_batch(None, false)])
            .with_partition_columns(["modified"])
            .await
            .unwrap()
            .add_feature()
            .with_feature(TableFeatures::DomainMetadata)
            .with_allow_protocol_versions_increase(true)
            .await
            .unwrap()
    }

    async fn increment(
        table: &DeltaTable,
        day: &str,
        made: &tokio::sync::watch::Receiver<Option<Version>>,
    ) -> DeltaResult<DeltaTable> {
        let order = std::sync::Arc::new(After(made.clone()));
        table
            .clone()
            .update()
            .with_predicate(format!("modified = '{day}'"))
            .with_update("value", "value + 100")
            .with_commit_properties(
                CommitProperties::default()
                    .with_max_retries(0)
                    .with_order(order),
            )
            .await
            .map(|(table, _)| table)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn operations_side_by_side_commit_in_their_order() {
        let table = partitioned().await;
        let (first_made, first) = tokio::sync::watch::channel(Some(1));
        let (second_made, second) = tokio::sync::watch::channel(None);

        // The second operation reads version 1, as the first one does.
        let follower = {
            let table = table.clone();
            tokio::spawn(async move { increment(&table, "2021-02-02", &second).await })
        };
        let leader = increment(&table, "2021-02-01", &first).await.unwrap();
        assert_eq!(leader.version(), Some(2));
        assert!(!follower.is_finished());
        second_made.send(leader.version()).unwrap();
        let mut both = follower.await.unwrap().unwrap();
        drop(first_made);

        assert_eq!(both.version(), Some(3));
        for _ in 0..2 {
            let state = both.snapshot().unwrap();
            let position = state.domain_metadata(&both.log_store(), "position").await;
            assert_eq!(position.unwrap().as_deref(), Some("2"));
            let writer = state
                .transaction_version(both.log_store().as_ref(), "writer")
                .await;
            assert_eq!(writer.unwrap(), Some(2));
            let values = values(&both).await;
            assert!(values.iter().all(|value| *value > 100), "{values:?}");
            // What the operation returns is what a reader finds.
            both = DeltaTable::new(both.log_store());
            both.load().await.unwrap();
        }
        let last = both.history(Some(1)).try_next().await.unwrap().unwrap();
        assert_eq!(last.info["after"], serde_json::json!(2));
        assert_eq!(last.read_version, Some(1));
    }

    async fn values(table: &DeltaTable) -> Vec<i32> {
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int32Type;
        let session = datafusion::prelude::SessionContext::new();
        let provider = table.table_provider().await.unwrap();
        let rows = session.read_table(provider).unwrap();
        let batches = rows.select_columns(&["value"]).unwrap().collect().await;
        batches
            .unwrap()
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect()
    }

    #[tokio::test]
    async fn a_commit_in_order_still_checks_for_conflicts() {
        let table = partitioned().await;
        let (_made, first) = tokio::sync::watch::channel(Some(1));
        let (_made, second) = tokio::sync::watch::channel(Some(2));
        increment(&table, "2021-02-01", &first).await.unwrap();
        // It changes the files that the commit before replaced.
        let error = increment(&table, "2021-02-01", &second).await.unwrap_err();
        assert!(
            matches!(
                &error,
                DeltaTableError::Transaction {
                    source: TransactionError::CommitConflict(_)
                }
            ),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn an_append_that_read_no_file_does_not_conflict_with_a_removal() {
        let table = partitioned().await;
        let (_made, first) = tokio::sync::watch::channel(Some(1));
        increment(&table, "2021-02-01", &first).await.unwrap();
        // Each append was planned on version 1, before the update replaced its files.
        let append = |properties: CommitProperties| {
            table
                .clone()
                .write(vec![get_record_batch(None, false)])
                .with_save_mode(SaveMode::Append)
                .with_commit_properties(properties)
        };
        let read: Vec<Add> = table
            .snapshot()
            .unwrap()
            .log_data()
            .iter()
            .map(|file| file.add_action())
            .collect();
        assert!(!read.is_empty());

        let unknown = CommitProperties::default();
        let known = CommitProperties::default().with_read_files(read);
        for properties in [unknown, known] {
            let error = append(properties).await.unwrap_err();
            assert!(
                matches!(
                    &error,
                    DeltaTableError::Transaction {
                        source: TransactionError::CommitConflict(
                            CommitConflictError::ConcurrentDeleteRead
                        )
                    }
                ),
                "{error:?}"
            );
        }

        let none = CommitProperties::default().with_read_files(Vec::new());
        let appended = append(none).await.unwrap();
        assert_eq!(appended.version(), Some(3));
        let table_rows = values(&table).await.len();
        assert_eq!(values(&appended).await.len(), 2 * table_rows);
    }

    #[tokio::test]
    async fn a_commit_follows_its_predecessor_or_fails() {
        let table = partitioned().await;
        let latest = |table: &DeltaTable| {
            let log = table.log_store();
            async move { log.get_latest_version(0).await.unwrap() }
        };
        for predecessor in [0, 1, 3] {
            // Version 2 is made by a writer that the order does not know.
            let (_made, order) = tokio::sync::watch::channel(Some(predecessor));
            if predecessor == 1 {
                let (_made, first) = tokio::sync::watch::channel(Some(1));
                increment(&table, "2021-02-01", &first).await.unwrap();
            }
            let before = latest(&table).await;
            let error = increment(&table, "2021-02-02", &order).await.unwrap_err();
            assert!(
                matches!(
                    &error,
                    DeltaTableError::Transaction {
                        source: TransactionError::MaxCommitAttempts(_)
                    }
                ),
                "{predecessor}: {error:?}"
            );
            assert_eq!(latest(&table).await, before, "{predecessor}");
        }

        let (made, order) = tokio::sync::watch::channel(None);
        drop(made);
        let error = increment(&table, "2021-02-02", &order).await.unwrap_err();
        assert!(error.to_string().contains("the commit before failed"));
        assert_eq!(latest(&table).await, 2);
    }
}
