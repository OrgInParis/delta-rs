#[cfg(feature = "datafusion")]
#[cfg(test)]
mod tests {
    use delta_kernel::table_features::TableFeature;

    use crate::{
        DeltaTable, DeltaTableBuilder, DeltaTableError, checkpoints, ensure_table_uri,
        kernel::{
            Action, DataType, DomainMetadata, Protocol, TableFeatures, Transaction,
            transaction::{CommitBuilder, CommitProperties, TransactionError},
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
}
