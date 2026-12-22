//! What becomes of a commit.

use crate::catalog_managed::CommitCoordinator as _;

use super::*;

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
        .filter(|(name, _)| name == UPDATE)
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
    assert_eq!(server.state().count(UPDATE), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_coordinator_names_its_table() {
    let (server, _) = Server::with_table().await;
    let coordinator = server.coordinator(DeltaCredentialOperation::Read).await;
    assert_eq!(coordinator.table_uuid(), server.state().table_id);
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
            .push_back(Fault::Refuse((403, "PermissionDeniedException")));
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
    let refusal = Fault::Refuse((400, "InvalidParameterValueException"));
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
    assert_eq!(server.state().count(UPDATE), 0);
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

/// The catalog applied a commit, its answer was lost, and it then refuses each repetition because
/// the commit was the last one that it accepts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_commit_that_filled_the_catalog_is_not_a_conflict_with_itself() {
    for actions in [Vec::new(), vec![metadata([("delta.appendOnly", "true")])]] {
        let (server, _) = Server::with_table().await;
        let writer = server
            .coordinator(DeltaCredentialOperation::ReadWrite)
            .await;
        let refusals = std::iter::repeat_n(Fault::Refuse(TOO_MANY_COMMITS), CLIENT_RETRIES);
        let faults = std::iter::once(Fault::LoseAnswer).chain(refusals);
        server.state().faults.extend(faults);
        let response = writer.commit(1, payload(1, "txn", &actions)).await.unwrap();
        assert_eq!(response, CommitResponse::Committed, "{actions:?}");
        assert_eq!(server.state().latest, json!(1));
    }
}
