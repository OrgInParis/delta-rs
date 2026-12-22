//! Writer settings that leave this process as JSON.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray, StructArray};
use arrow_schema::{DataType, Field, SchemaRef};
use object_store::path::Path;
use parquet::arrow::ArrowWriter;
use parquet::column::page_store::InMemoryPageStoreFactory;
use parquet::file::properties::{CdcOptions, WriterPropertiesBuilder};
use rstest::rstest;
use serde_json::{Value, json};

use super::*;
use crate::datafile::{FileContext, WriterPropertiesLayer};

/// 200 rows of the columns `a`, `b` and `nested`, whose field has a dot in its name.
fn batch() -> RecordBatch {
    let texts = (0..200).map(|row| format!("text {}", row % 7));
    let nested = StructArray::from(vec![(
        Arc::new(Field::new("x.y", DataType::Utf8, false)),
        Arc::new(StringArray::from_iter_values(texts)) as ArrayRef,
    )]);
    RecordBatch::try_from_iter([
        (
            "a",
            Arc::new(Int64Array::from_iter_values(0..200)) as ArrayRef,
        ),
        (
            "b",
            Arc::new(Int64Array::from_iter_values((0..200).map(|row| row % 3))),
        ),
        ("nested", Arc::new(nested)),
    ])
    .unwrap()
}

fn schema() -> SchemaRef {
    batch().schema()
}

fn column(parts: &[&str]) -> ColumnPath {
    ColumnPath::new(parts.iter().map(|part| part.to_string()).collect())
}

/// Parquet settings, none of which is Parquet's default.
fn parquet_properties() -> WriterProperties {
    let (a, nested) = (column(&["a"]), column(&["nested", "x.y"]));
    let bloom = |fpp, ndv| {
        BloomFilterProperties::builder()
            .with_fpp(fpp)
            .with_max_ndv(ndv)
            .build()
    };
    let packing = |block_size, mini_blocks| {
        DeltaBinaryPackedEncoderOptions::try_new(block_size, mini_blocks).unwrap()
    };
    WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_write_batch_size(17)
        .set_max_row_group_row_count(Some(40))
        .set_max_row_group_bytes(Some(1_000_000))
        .set_bloom_filter_position(BloomFilterPosition::End)
        .set_bloom_filter_for_dictionary_encoded_chunks(false)
        .set_created_by("a test".into())
        .set_offset_index_disabled(true)
        .set_key_value_metadata(Some(vec![
            KeyValue::new("origin".into(), "here".to_string()),
            KeyValue::new("empty".into(), None),
        ]))
        .set_sorting_columns(Some(vec![SortingColumn {
            column_idx: 1,
            descending: true,
            nulls_first: false,
        }]))
        .set_column_index_truncate_length(Some(7))
        .set_statistics_truncate_length(None)
        .set_coerce_types(true)
        .set_write_row_group_number_distinct_values(true)
        .set_write_path_in_schema(false)
        .set_content_defined_chunking(Some(CdcOptions {
            min_chunk_size: 100,
            max_chunk_size: 900,
            norm_level: -2,
        }))
        // Every column
        .set_encoding(Encoding::PLAIN)
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(5).unwrap()))
        .set_dictionary_enabled(false)
        .set_dictionary_page_size_limit(1001)
        .set_data_page_size_limit(2002)
        .set_data_page_row_count_limit(303)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_write_page_header_statistics(true)
        .set_bloom_filter_properties(bloom(0.01, 99))
        .set_data_page_v2_compression_ratio_threshold(2.5)
        .set_delta_binary_packed_encoder_options(packing(256, 4))
        // The exceptions
        .set_column_encoding(a.clone(), Encoding::DELTA_BINARY_PACKED)
        .set_column_compression(a.clone(), Compression::SNAPPY)
        .set_column_dictionary_page_size_limit(a.clone(), 11)
        .set_column_data_page_size_limit(a.clone(), 22)
        .set_column_data_page_row_count_limit(a.clone(), 33)
        .set_column_statistics_enabled(a.clone(), EnabledStatistics::None)
        .set_column_write_page_header_statistics(a.clone(), false)
        .set_column_bloom_filter_properties(a.clone(), bloom(0.5, 1234))
        .set_column_data_page_v2_compression_ratio_threshold(a.clone(), 0.5)
        .set_column_delta_binary_packed_encoder_options(a, packing(512, 8))
        .set_column_encoding(nested.clone(), Encoding::DELTA_BYTE_ARRAY)
        .set_column_dictionary_enabled(nested.clone(), true)
        .set_column_bloom_filter_properties(nested, bloom(0.2, 7))
        .build()
}

fn capture(properties: &DeltaWriterProperties) -> Value {
    serde_json::to_value(WriterSettings::capture(properties, &schema()).unwrap()).unwrap()
}

fn restore(settings: &Value) -> DeltaResult<DeltaWriterProperties> {
    serde_json::from_value::<WriterSettings>(settings.clone())?.restore()
}

fn file(properties: &WriterProperties) -> Vec<u8> {
    let mut writer = ArrowWriter::try_new(Vec::new(), schema(), Some(properties.clone())).unwrap();
    writer.write(&batch()).unwrap();
    writer.into_inner().unwrap()
}

#[test]
fn every_setting_of_parquet_reaches_the_other_process() {
    let original = parquet_properties();
    let settings =
        capture(&DeltaWriterProperties::default().with_parquet_properties(original.clone()));

    let every_column = json!({
        "path": [],
        "encoding": "PLAIN",
        "compression": {"Zstd": 5},
        "dictionary": false,
        "dictionary_page_bytes": 1001,
        "page_bytes": 2002,
        "page_rows": 303,
        "statistics": "Chunk",
        "page_statistics": true,
        "bloom": [0.01, 99],
        "compression_threshold": 2.5,
        "delta_packing": [256, 4],
    });
    let mut b = every_column.clone();
    b["path"] = json!(["b"]);
    let mut nested = every_column.clone();
    nested["path"] = json!(["nested", "x.y"]);
    nested["encoding"] = json!("DELTA_BYTE_ARRAY");
    nested["dictionary"] = json!(true);
    nested["bloom"] = json!([0.2, 7]);
    let a = json!({
        "path": ["a"],
        "encoding": "DELTA_BINARY_PACKED",
        "compression": "Snappy",
        "dictionary": false,
        "dictionary_page_bytes": 11,
        "page_bytes": 22,
        "page_rows": 33,
        "statistics": "None",
        "page_statistics": false,
        "bloom": [0.5, 1234],
        "compression_threshold": 0.5,
        "delta_packing": [512, 8],
    });
    assert_eq!(
        settings,
        json!({
            "parquet": {
                "version": "PARQUET_2_0",
                "batch_rows": 17,
                "group_rows": 40,
                "group_bytes": 1_000_000,
                "bloom_position": "End",
                "bloom_for_dictionary_chunks": false,
                "created_by": "a test",
                "offset_index_disabled": true,
                "metadata": [["origin", "here"], ["empty", null]],
                "sorting": [[1, true, false]],
                "index_truncate": 7,
                "statistics_truncate": null,
                "coerce_types": true,
                "distinct_counts": true,
                "path_in_schema": false,
                "chunking": {"min_chunk_size": 100, "max_chunk_size": 900, "norm_level": -2},
                "columns": [every_column, a, b, nested],
            },
            "arrow": null,
            "target_file_size": null,
            "write_batch_size": null,
            "stats": null,
            "layers": [],
        })
    );

    let restored = restore(&settings).unwrap();
    assert_eq!(capture(&restored), settings);
    let restored = restored.parquet_properties().unwrap();
    assert!(file(restored) == file(&original), "the files differ");
}

#[test]
fn a_file_with_the_defaults_of_parquet_is_the_same_file() {
    let original = WriterProperties::default();
    let settings =
        capture(&DeltaWriterProperties::default().with_parquet_properties(original.clone()));
    let restored = restore(&settings).unwrap();
    assert_eq!(capture(&restored), settings);
    let restored = restored.parquet_properties().unwrap();
    assert!(file(restored) == file(&original), "the files differ");
}

#[rstest]
#[case::statistics_of_all_columns(
    DataSkippingNumIndexedCols::AllColumns,
    json!({"indexed_columns": null, "columns": ["a", "nested"]}),
)]
#[case::statistics_of_some_columns(
    DataSkippingNumIndexedCols::NumColumns(5),
    json!({"indexed_columns": 5, "columns": ["a", "nested"]}),
)]
#[tokio::test]
async fn every_setting_of_delta_reaches_the_other_process(
    #[case] indexed_columns: DataSkippingNumIndexedCols,
    #[case] stats: Value,
) {
    let chunks = CdcOptions {
        min_chunk_size: 100,
        max_chunk_size: 900,
        norm_level: 2,
    };
    let original = DeltaWriterProperties::default()
        .with_arrow_options(
            ArrowWriterOptions::new()
                .with_skip_arrow_metadata(true)
                .with_enable_parallel_encoding(false),
        )
        .with_target_file_size(NonZeroU64::new(123_456))
        .with_write_batch_size(77)
        .with_stats_config(WriterStatsConfig::new(
            indexed_columns,
            Some(vec!["a".into(), "nested".into()]),
        ))
        .with_layer(ContentDefinedChunking::try_new(chunks).unwrap());

    let settings = capture(&original);
    assert_eq!(
        settings,
        json!({
            "parquet": null,
            "arrow": {"skip_arrow_metadata": true, "parallel_encoding": false},
            "target_file_size": 123_456,
            "write_batch_size": 77,
            "stats": stats,
            "layers": [{"min_chunk_size": 100, "max_chunk_size": 900, "norm_level": 2}],
        })
    );
    let restored = restore(&settings).unwrap();
    assert_eq!(capture(&restored), settings);
    let (path, schema) = (Path::from("a.parquet"), schema());
    let file = restored.resolve(&path, &schema).await.unwrap();
    assert_eq!(file.content_defined_chunking(), Some(&chunks));
}

#[test]
fn settings_that_nobody_chose_stay_open() {
    let settings = capture(&DeltaWriterProperties::default());
    let open = json!({
        "parquet": null,
        "arrow": null,
        "target_file_size": null,
        "write_batch_size": null,
        "stats": null,
        "layers": [],
    });
    assert_eq!(settings, open);
    assert_eq!(capture(&restore(&settings).unwrap()), open);

    let defaults = DeltaWriterProperties::default().with_arrow_options(ArrowWriterOptions::new());
    assert_eq!(
        capture(&defaults)["arrow"],
        json!({"skip_arrow_metadata": false, "parallel_encoding": true})
    );
}

#[rstest]
#[case(Compression::UNCOMPRESSED, json!("Uncompressed"))]
#[case(Compression::SNAPPY, json!("Snappy"))]
#[case(Compression::GZIP(GzipLevel::try_new(3).unwrap()), json!({"Gzip": 3}))]
#[case(Compression::LZO, json!("Lzo"))]
#[case(Compression::BROTLI(BrotliLevel::try_new(4).unwrap()), json!({"Brotli": 4}))]
#[case(Compression::LZ4, json!("Lz4"))]
#[case(Compression::ZSTD(ZstdLevel::try_new(-5).unwrap()), json!({"Zstd": -5}))]
#[case(Compression::LZ4_RAW, json!("Lz4Raw"))]
fn a_codec_keeps_its_level(#[case] codec: Compression, #[case] form: Value) {
    let settings = CompressionSettings::from(codec);
    assert_eq!(serde_json::to_value(&settings).unwrap(), form);
    assert_eq!(settings.restore().unwrap(), codec);
}

#[test]
fn a_page_store_stays_in_its_process() {
    let options =
        ArrowWriterOptions::new().with_page_store_factory(Arc::new(InMemoryPageStoreFactory));
    let properties = DeltaWriterProperties::default().with_arrow_options(options);
    assert_eq!(
        WriterSettings::capture(&properties, &schema())
            .unwrap_err()
            .to_string(),
        "Generic DeltaTable error: Delta writer settings: a page store factory cannot leave its process"
    );
}

#[test]
fn a_layer_of_another_crate_stays_in_its_process() {
    #[derive(Debug)]
    struct Foreign;

    #[async_trait::async_trait]
    impl WriterPropertiesLayer for Foreign {
        async fn apply(
            &self,
            builder: WriterPropertiesBuilder,
            _file: FileContext<'_>,
        ) -> DeltaResult<WriterPropertiesBuilder> {
            Ok(builder)
        }
    }

    let properties = DeltaWriterProperties::default().with_layer(Foreign);
    assert_eq!(
        WriterSettings::capture(&properties, &schema())
            .unwrap_err()
            .to_string(),
        "Generic DeltaTable error: Delta writer settings: a properties layer cannot leave its process"
    );
}

/// Parquet's setters panic on most of these values.
#[rstest]
#[case::zero_threshold("compression_threshold", json!(0.0), "a compression threshold must be positive")]
#[case::negative_threshold("compression_threshold", json!(-1.0), "a compression threshold must be positive")]
#[case::dictionary("encoding", json!("RLE_DICTIONARY"), "a dictionary encoding cannot be a fallback")]
#[case::old_dictionary("encoding", json!("PLAIN_DICTIONARY"), "a dictionary encoding cannot be a fallback")]
#[case::unknown_encoding("encoding", json!("MORSE"), "unknown encoding: MORSE")]
#[case::gzip_level("compression", json!({"Gzip": 10}), "valid compression range 0..=9 exceeded")]
#[case::brotli_level("compression", json!({"Brotli": 12}), "valid compression range 0..=11 exceeded")]
#[case::zstd_level("compression", json!({"Zstd": 23}), "..=22 exceeded")]
#[case::empty_page("page_rows", json!(0), "nonzero")]
#[case::certain_bloom("bloom", json!([0.0, 9]), "fpp must be between 0.0 and 1.0 exclusive")]
#[case::useless_bloom("bloom", json!([1.0, 9]), "fpp must be between 0.0 and 1.0 exclusive")]
#[case::packing("delta_packing", json!([100, 4]), "block")]
fn a_column_setting_that_parquet_refuses(
    #[case] name: &str,
    #[case] value: Value,
    #[case] reason: &str,
) {
    let properties =
        DeltaWriterProperties::default().with_parquet_properties(WriterProperties::default());
    let mut settings = capture(&properties);
    settings["parquet"]["columns"][1][name] = value;
    let error = restore(&settings).unwrap_err().to_string();
    assert!(error.contains(reason), "{error}");
}

/// JSON has no form for these numbers.
#[rstest]
#[case(f64::INFINITY)]
#[case(f64::NAN)]
fn a_compression_threshold_is_a_finite_number(#[case] threshold: f64) {
    let properties =
        DeltaWriterProperties::default().with_parquet_properties(WriterProperties::default());
    let mut settings = WriterSettings::capture(&properties, &schema()).unwrap();
    settings.parquet.as_mut().unwrap().columns[0].compression_threshold = threshold;
    let error = settings.restore().unwrap_err().to_string();
    assert!(error.contains("a compression threshold must be positive"));
}

#[rstest]
#[case::empty(0, 900)]
#[case::equal(900, 900)]
#[case::reversed(900, 100)]
fn chunk_sizes_that_parquet_refuses(#[case] min_chunk_size: usize, #[case] max_chunk_size: usize) {
    let sizes = json!({
        "min_chunk_size": min_chunk_size,
        "max_chunk_size": max_chunk_size,
        "norm_level": 0,
    });
    let mut settings = capture(&DeltaWriterProperties::default());
    settings["layers"] = json!([sizes]);
    let error = restore(&settings).unwrap_err().to_string();
    assert!(
        error.contains("Invalid content-defined chunking sizes"),
        "{error}"
    );
}
