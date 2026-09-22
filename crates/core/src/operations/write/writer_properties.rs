//! Lossless effective Parquet settings for the columns a native write emits.
//!
//! Parquet 59 exposes getters/builders but not serde for WriterProperties.
//! DataFusion's TableParquetOptions converts in the other direction and cannot
//! represent all of these settings. Use Parquet's own Arrow schema conversion
//! to enumerate leaf paths, including nested/list/map fields. Overrides for
//! columns absent from this write are immaterial; no writer behavior is copied.
use arrow_schema::Schema;
use parquet::{
    arrow::ArrowSchemaConverter,
    basic::{BrotliLevel, Compression, GzipLevel, ZstdLevel},
    file::{
        metadata::{KeyValue, SortingColumn},
        properties::{
            BloomFilterPosition, CdcOptions, EnabledStatistics, WriterProperties, WriterVersion,
        },
    },
    schema::types::ColumnPath,
};
use serde::{Deserialize, Serialize};

use crate::{DeltaResult, DeltaTableError};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct ParquetSettings {
    page_rows: usize,
    batch_rows: usize,
    group_rows: Option<usize>,
    group_bytes: Option<usize>,
    bloom_at_end: bool,
    version_two: bool,
    created_by: String,
    offset_index_disabled: bool,
    metadata: Option<Vec<(String, Option<String>)>>,
    sorting: Option<Vec<(i32, bool, bool)>>,
    index_truncate: Option<usize>,
    statistics_truncate: Option<usize>,
    coerce_types: bool,
    write_path_in_schema: bool,
    chunking: Option<(usize, usize, i32)>,
    columns: Vec<ColumnSettings>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ColumnSettings {
    path: Vec<String>,
    encoding: Option<String>,
    compression: CompressionSettings,
    dictionary: bool,
    dictionary_page_bytes: usize,
    page_bytes: usize,
    statistics: u8,
    page_statistics: bool,
    bloom: Option<(f64, u64)>,
    compression_threshold: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum CompressionSettings {
    Uncompressed,
    Snappy,
    Gzip(u32),
    Lzo,
    Brotli(u32),
    Lz4,
    Zstd(i32),
    Lz4Raw,
}

fn invalid(message: impl std::fmt::Display) -> DeltaTableError {
    DeltaTableError::Generic(format!("Delta writer settings: {message}"))
}

impl ParquetSettings {
    pub(super) fn capture(properties: &WriterProperties, schema: &Schema) -> DeltaResult<Self> {
        let parquet_schema = ArrowSchemaConverter::new()
            .with_coerce_types(properties.coerce_types())
            .convert(schema)?;
        let columns = parquet_schema
            .columns()
            .iter()
            .map(|column| {
                let path = column.path();
                let compression = match properties.compression(path) {
                    Compression::UNCOMPRESSED => CompressionSettings::Uncompressed,
                    Compression::SNAPPY => CompressionSettings::Snappy,
                    Compression::GZIP(level) => {
                        CompressionSettings::Gzip(level.compression_level())
                    }
                    Compression::LZO => CompressionSettings::Lzo,
                    Compression::BROTLI(level) => {
                        CompressionSettings::Brotli(level.compression_level())
                    }
                    Compression::LZ4 => CompressionSettings::Lz4,
                    Compression::ZSTD(level) => {
                        CompressionSettings::Zstd(level.compression_level())
                    }
                    Compression::LZ4_RAW => CompressionSettings::Lz4Raw,
                };
                ColumnSettings {
                    path: path.parts().to_vec(),
                    encoding: properties
                        .encoding(path)
                        .map(|encoding| format!("{encoding:?}")),
                    compression,
                    dictionary: properties.dictionary_enabled(path),
                    dictionary_page_bytes: properties.column_dictionary_page_size_limit(path),
                    page_bytes: properties.column_data_page_size_limit(path),
                    statistics: match properties.statistics_enabled(path) {
                        EnabledStatistics::None => 0,
                        EnabledStatistics::Chunk => 1,
                        EnabledStatistics::Page => 2,
                    },
                    page_statistics: properties.write_page_header_statistics(path),
                    bloom: properties
                        .bloom_filter_properties(path)
                        .map(|bloom| (bloom.fpp(), bloom.ndv())),
                    compression_threshold: properties
                        .column_data_page_v2_compression_ratio_threshold(path),
                }
            })
            .collect();
        Ok(Self {
            page_rows: properties.data_page_row_count_limit(),
            batch_rows: properties.write_batch_size(),
            group_rows: properties.max_row_group_row_count(),
            group_bytes: properties.max_row_group_bytes(),
            bloom_at_end: properties.bloom_filter_position() == BloomFilterPosition::End,
            version_two: properties.writer_version() == WriterVersion::PARQUET_2_0,
            created_by: properties.created_by().into(),
            offset_index_disabled: properties.offset_index_disabled(),
            metadata: properties.key_value_metadata().map(|values| {
                values
                    .iter()
                    .map(|kv| (kv.key.clone(), kv.value.clone()))
                    .collect()
            }),
            sorting: properties.sorting_columns().map(|values| {
                values
                    .iter()
                    .map(|c| (c.column_idx, c.descending, c.nulls_first))
                    .collect()
            }),
            index_truncate: properties.column_index_truncate_length(),
            statistics_truncate: properties.statistics_truncate_length(),
            coerce_types: properties.coerce_types(),
            write_path_in_schema: properties.write_path_in_schema(),
            chunking: properties
                .content_defined_chunking()
                .map(|c| (c.min_chunk_size, c.max_chunk_size, c.norm_level)),
            columns,
        })
    }

    pub(super) fn restore(&self) -> DeltaResult<WriterProperties> {
        // These public Parquet setters panic on zero. Reject malformed transport
        // as an error before invoking them.
        if self.index_truncate == Some(0)
            || self.statistics_truncate == Some(0)
            || self.group_rows == Some(0)
            || self.group_bytes == Some(0)
        {
            return Err(invalid("zero size limit"));
        }
        let mut builder = WriterProperties::builder()
            .set_data_page_row_count_limit(self.page_rows)
            .set_write_batch_size(self.batch_rows)
            .set_max_row_group_row_count(self.group_rows)
            .set_max_row_group_bytes(self.group_bytes)
            .set_bloom_filter_position(if self.bloom_at_end {
                BloomFilterPosition::End
            } else {
                BloomFilterPosition::AfterRowGroup
            })
            .set_writer_version(if self.version_two {
                WriterVersion::PARQUET_2_0
            } else {
                WriterVersion::PARQUET_1_0
            })
            .set_created_by(self.created_by.clone())
            .set_key_value_metadata(self.metadata.as_ref().map(|values| {
                values
                    .iter()
                    .map(|(key, value)| KeyValue::new(key.clone(), value.clone()))
                    .collect()
            }))
            .set_sorting_columns(self.sorting.as_ref().map(|values| {
                values
                    .iter()
                    .map(|(index, descending, nulls)| SortingColumn {
                        column_idx: *index,
                        descending: *descending,
                        nulls_first: *nulls,
                    })
                    .collect()
            }))
            .set_column_index_truncate_length(self.index_truncate)
            .set_statistics_truncate_length(self.statistics_truncate)
            .set_coerce_types(self.coerce_types)
            .set_write_path_in_schema(self.write_path_in_schema)
            .set_content_defined_chunking(self.chunking.map(
                |(min_chunk_size, max_chunk_size, norm_level)| CdcOptions {
                    min_chunk_size,
                    max_chunk_size,
                    norm_level,
                },
            ));
        for column in &self.columns {
            let path = ColumnPath::new(column.path.clone());
            let compression = match column.compression {
                CompressionSettings::Uncompressed => Compression::UNCOMPRESSED,
                CompressionSettings::Snappy => Compression::SNAPPY,
                CompressionSettings::Gzip(level) => Compression::GZIP(GzipLevel::try_new(level)?),
                CompressionSettings::Lzo => Compression::LZO,
                CompressionSettings::Brotli(level) => {
                    Compression::BROTLI(BrotliLevel::try_new(level)?)
                }
                CompressionSettings::Lz4 => Compression::LZ4,
                CompressionSettings::Zstd(level) => Compression::ZSTD(ZstdLevel::try_new(level)?),
                CompressionSettings::Lz4Raw => Compression::LZ4_RAW,
            };
            let statistics = match column.statistics {
                0 => EnabledStatistics::None,
                1 => EnabledStatistics::Chunk,
                2 => EnabledStatistics::Page,
                _ => return Err(invalid("unknown statistics setting")),
            };
            if !column.compression_threshold.is_finite()
                || column.compression_threshold <= 0.0
                || column.compression_threshold > 1.0
            {
                return Err(invalid("invalid compression threshold"));
            }
            builder = builder
                .set_column_compression(path.clone(), compression)
                .set_column_dictionary_enabled(path.clone(), column.dictionary)
                .set_column_dictionary_page_size_limit(path.clone(), column.dictionary_page_bytes)
                .set_column_data_page_size_limit(path.clone(), column.page_bytes)
                .set_column_statistics_enabled(path.clone(), statistics)
                .set_column_write_page_header_statistics(path.clone(), column.page_statistics)
                .set_column_bloom_filter_enabled(path.clone(), column.bloom.is_some())
                .set_column_data_page_v2_compression_ratio_threshold(
                    path.clone(),
                    column.compression_threshold,
                );
            if let Some(encoding) = &column.encoding {
                builder =
                    builder.set_column_encoding(path.clone(), encoding.parse().map_err(invalid)?);
            }
            if let Some((fpp, ndv)) = column.bloom {
                if !fpp.is_finite() || fpp <= 0.0 || fpp >= 1.0 {
                    return Err(invalid("invalid bloom probability"));
                }
                builder = builder
                    .set_column_bloom_filter_fpp(path.clone(), fpp)
                    .set_column_bloom_filter_max_ndv(path, ndv);
            }
        }
        Ok(builder
            .set_offset_index_disabled(self.offset_index_disabled)
            .build())
    }
}
