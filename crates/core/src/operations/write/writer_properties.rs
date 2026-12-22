//! [`DeltaWriterProperties`] in a form that another process can decode.
//!
//! Parquet has getters and setters for its `WriterProperties`, but no serde form, and DataFusion's
//! `TableParquetOptions` cannot represent all of them. The leaf columns come from Parquet's own
//! conversion of the Arrow schema, which includes nested columns. Settings for columns that the
//! write does not have are left out, because they have no effect.
use std::any::Any;
use std::num::{NonZeroU64, NonZeroUsize};

use arrow_schema::Schema;
use delta_kernel::table_properties::DataSkippingNumIndexedCols;
use parquet::{
    arrow::ArrowSchemaConverter,
    basic::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel},
    file::{
        metadata::{KeyValue, SortingColumn},
        properties::{
            BloomFilterPosition, BloomFilterProperties, DeltaBinaryPackedEncoderOptions,
            EnabledStatistics, WriterProperties, WriterVersion,
        },
    },
    schema::types::ColumnPath,
};
use serde::{Deserialize, Serialize};

use crate::datafile::writer::ArrowWriterOptions;
use crate::datafile::{DeltaWriterProperties, WriterStatsConfig};
use crate::parquet_utils::ContentDefinedChunking;
use crate::{DeltaResult, DeltaTableError};

fn invalid(message: impl std::fmt::Display) -> DeltaTableError {
    DeltaTableError::Generic(format!("Delta writer settings: {message}"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct WriterSettings {
    parquet: Option<ParquetSettings>,
    arrow: Option<ArrowSettings>,
    target_file_size: Option<NonZeroU64>,
    write_batch_size: Option<usize>,
    stats: Option<StatsSettings>,
    layers: Vec<ContentDefinedChunking>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ArrowSettings {
    skip_arrow_metadata: bool,
    parallel_encoding: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StatsSettings {
    /// `None` is all columns.
    indexed_columns: Option<u64>,
    columns: Option<Vec<String>>,
}

impl WriterSettings {
    /// The settings of `properties` for files with the columns of `schema`. Fails for settings
    /// that belong to this process: a page store factory, and every layer other than the
    /// table's own.
    pub(super) fn capture(
        properties: &DeltaWriterProperties,
        schema: &Schema,
    ) -> DeltaResult<Self> {
        let DeltaWriterProperties {
            parquet,
            arrow,
            target_file_size,
            write_batch_size,
            stats,
            layers,
        } = properties;
        if arrow
            .as_ref()
            .is_some_and(|options| options.page_store_factory().is_some())
        {
            return Err(invalid("a page store factory cannot leave its process"));
        }
        Ok(Self {
            parquet: parquet
                .as_ref()
                .map(|properties| ParquetSettings::capture(properties, schema))
                .transpose()?,
            arrow: arrow.as_ref().map(|options| ArrowSettings {
                skip_arrow_metadata: options.skip_arrow_metadata(),
                parallel_encoding: options.enable_parallel_encoding(),
            }),
            target_file_size: *target_file_size,
            write_batch_size: *write_batch_size,
            stats: stats.as_ref().map(|stats| StatsSettings {
                indexed_columns: match stats.num_indexed_cols {
                    DataSkippingNumIndexedCols::AllColumns => None,
                    DataSkippingNumIndexedCols::NumColumns(count) => Some(count),
                },
                columns: stats.stats_columns.clone(),
            }),
            layers: layers
                .iter()
                .map(|layer| {
                    let layer: &dyn Any = layer.as_ref();
                    layer
                        .downcast_ref::<ContentDefinedChunking>()
                        .cloned()
                        .ok_or_else(|| invalid("a properties layer cannot leave its process"))
                })
                .collect::<DeltaResult<_>>()?,
        })
    }

    pub(super) fn restore(&self) -> DeltaResult<DeltaWriterProperties> {
        let properties = DeltaWriterProperties {
            parquet: self
                .parquet
                .as_ref()
                .map(ParquetSettings::restore)
                .transpose()?,
            arrow: self.arrow.as_ref().map(|options| {
                ArrowWriterOptions::new()
                    .with_skip_arrow_metadata(options.skip_arrow_metadata)
                    .with_enable_parallel_encoding(options.parallel_encoding)
            }),
            target_file_size: self.target_file_size,
            write_batch_size: self.write_batch_size,
            stats: self.stats.as_ref().map(|stats| {
                WriterStatsConfig::new(
                    stats
                        .indexed_columns
                        .map(DataSkippingNumIndexedCols::NumColumns)
                        .unwrap_or(DataSkippingNumIndexedCols::AllColumns),
                    stats.columns.clone(),
                )
            }),
            layers: Vec::new(),
        };
        Ok(self
            .layers
            .iter()
            .cloned()
            .fold(properties, DeltaWriterProperties::with_layer))
    }
}

/// Parquet's setters panic on values that they refuse. The types here exclude zero limits, and
/// [`ParquetSettings::restore`] checks the other values.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ParquetSettings {
    #[serde(with = "WriterVersionDef")]
    version: WriterVersion,
    batch_rows: Option<NonZeroUsize>,
    group_rows: Option<NonZeroUsize>,
    group_bytes: Option<NonZeroUsize>,
    #[serde(with = "BloomFilterPositionDef")]
    bloom_position: BloomFilterPosition,
    bloom_for_dictionary_chunks: bool,
    created_by: String,
    offset_index_disabled: bool,
    metadata: Option<Vec<(String, Option<String>)>>,
    sorting: Option<Vec<(i32, bool, bool)>>,
    index_truncate: Option<NonZeroUsize>,
    statistics_truncate: Option<NonZeroUsize>,
    coerce_types: bool,
    distinct_counts: bool,
    path_in_schema: bool,
    chunking: Option<ContentDefinedChunking>,
    /// The empty path stands for the defaults. The writer names a file by their codec.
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
    page_rows: Option<NonZeroUsize>,
    #[serde(with = "EnabledStatisticsDef")]
    statistics: EnabledStatistics,
    page_statistics: bool,
    bloom: Option<(f64, u64)>,
    compression_threshold: f64,
    delta_packing: Option<(usize, usize)>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "WriterVersion")]
#[allow(non_camel_case_types)]
enum WriterVersionDef {
    PARQUET_1_0,
    PARQUET_2_0,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "BloomFilterPosition")]
enum BloomFilterPositionDef {
    AfterRowGroup,
    End,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "EnabledStatistics")]
enum EnabledStatisticsDef {
    None,
    Chunk,
    Page,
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

impl From<Compression> for CompressionSettings {
    fn from(compression: Compression) -> Self {
        match compression {
            Compression::UNCOMPRESSED => Self::Uncompressed,
            Compression::SNAPPY => Self::Snappy,
            Compression::GZIP(level) => Self::Gzip(level.compression_level()),
            Compression::LZO => Self::Lzo,
            Compression::BROTLI(level) => Self::Brotli(level.compression_level()),
            Compression::LZ4 => Self::Lz4,
            Compression::ZSTD(level) => Self::Zstd(level.compression_level()),
            Compression::LZ4_RAW => Self::Lz4Raw,
        }
    }
}

impl CompressionSettings {
    fn restore(&self) -> DeltaResult<Compression> {
        Ok(match self {
            Self::Uncompressed => Compression::UNCOMPRESSED,
            Self::Snappy => Compression::SNAPPY,
            Self::Gzip(level) => Compression::GZIP(GzipLevel::try_new(*level)?),
            Self::Lzo => Compression::LZO,
            Self::Brotli(level) => Compression::BROTLI(BrotliLevel::try_new(*level)?),
            Self::Lz4 => Compression::LZ4,
            Self::Zstd(level) => Compression::ZSTD(ZstdLevel::try_new(*level)?),
            Self::Lz4Raw => Compression::LZ4_RAW,
        })
    }
}

impl ColumnSettings {
    fn capture(properties: &WriterProperties, path: &ColumnPath) -> Self {
        Self {
            path: path.parts().to_vec(),
            encoding: properties
                .encoding(path)
                .map(|encoding| encoding.to_string()),
            compression: properties.compression(path).into(),
            dictionary: properties.dictionary_enabled(path),
            dictionary_page_bytes: properties.column_dictionary_page_size_limit(path),
            page_bytes: properties.column_data_page_size_limit(path),
            page_rows: NonZeroUsize::new(properties.column_data_page_row_count_limit(path)),
            statistics: properties.statistics_enabled(path),
            page_statistics: properties.write_page_header_statistics(path),
            bloom: properties
                .bloom_filter_properties(path)
                .map(|bloom| (bloom.fpp(), bloom.ndv())),
            compression_threshold: properties.column_data_page_v2_compression_ratio_threshold(path),
            delta_packing: properties
                .delta_binary_packed_encoder_options(path)
                .map(|options| (options.block_size(), options.mini_blocks_per_block())),
        }
    }
}

impl ParquetSettings {
    fn capture(properties: &WriterProperties, schema: &Schema) -> DeltaResult<Self> {
        let parquet_schema = ArrowSchemaConverter::new()
            .with_coerce_types(properties.coerce_types())
            .convert(schema)?;
        let defaults = ColumnPath::new(Vec::new());
        let columns = std::iter::once(&defaults)
            .chain(parquet_schema.columns().iter().map(|column| column.path()))
            .map(|path| ColumnSettings::capture(properties, path))
            .collect();
        Ok(Self {
            version: properties.writer_version(),
            batch_rows: NonZeroUsize::new(properties.write_batch_size()),
            group_rows: properties
                .max_row_group_row_count()
                .and_then(NonZeroUsize::new),
            group_bytes: properties.max_row_group_bytes().and_then(NonZeroUsize::new),
            bloom_position: properties.bloom_filter_position(),
            bloom_for_dictionary_chunks: properties.bloom_filter_for_dictionary_encoded_chunks(),
            created_by: properties.created_by().into(),
            offset_index_disabled: properties.offset_index_disabled(),
            metadata: properties.key_value_metadata().map(|values| {
                values
                    .iter()
                    .map(|entry| (entry.key.clone(), entry.value.clone()))
                    .collect()
            }),
            sorting: properties.sorting_columns().map(|columns| {
                columns
                    .iter()
                    .map(|column| (column.column_idx, column.descending, column.nulls_first))
                    .collect()
            }),
            index_truncate: properties
                .column_index_truncate_length()
                .and_then(NonZeroUsize::new),
            statistics_truncate: properties
                .statistics_truncate_length()
                .and_then(NonZeroUsize::new),
            coerce_types: properties.coerce_types(),
            distinct_counts: properties.write_row_group_number_distinct_values(),
            path_in_schema: properties.write_path_in_schema(),
            chunking: properties
                .content_defined_chunking()
                .copied()
                .map(ContentDefinedChunking::try_new)
                .transpose()?,
            columns,
        })
    }

    fn restore(&self) -> DeltaResult<WriterProperties> {
        let mut builder = WriterProperties::builder()
            .set_writer_version(self.version)
            .set_max_row_group_row_count(self.group_rows.map(NonZeroUsize::get))
            .set_max_row_group_bytes(self.group_bytes.map(NonZeroUsize::get))
            .set_bloom_filter_position(self.bloom_position)
            .set_bloom_filter_for_dictionary_encoded_chunks(self.bloom_for_dictionary_chunks)
            .set_created_by(self.created_by.clone())
            .set_offset_index_disabled(self.offset_index_disabled)
            .set_key_value_metadata(self.metadata.as_ref().map(|values| {
                values
                    .iter()
                    .map(|(key, value)| KeyValue::new(key.clone(), value.clone()))
                    .collect()
            }))
            .set_sorting_columns(self.sorting.as_ref().map(|columns| {
                columns
                    .iter()
                    .map(|&(column_idx, descending, nulls_first)| SortingColumn {
                        column_idx,
                        descending,
                        nulls_first,
                    })
                    .collect()
            }))
            .set_column_index_truncate_length(self.index_truncate.map(NonZeroUsize::get))
            .set_statistics_truncate_length(self.statistics_truncate.map(NonZeroUsize::get))
            .set_coerce_types(self.coerce_types)
            .set_write_row_group_number_distinct_values(self.distinct_counts)
            .set_write_path_in_schema(self.path_in_schema)
            .set_content_defined_chunking(
                self.chunking.as_ref().map(ContentDefinedChunking::options),
            );
        if let Some(rows) = self.batch_rows {
            builder = builder.set_write_batch_size(rows.get());
        }
        for column in &self.columns {
            let path = ColumnPath::new(column.path.clone());
            let threshold = column.compression_threshold;
            if !(threshold.is_finite() && threshold > 0.0) {
                return Err(invalid("a compression threshold must be positive"));
            }
            builder = builder
                .set_column_compression(path.clone(), column.compression.restore()?)
                .set_column_dictionary_enabled(path.clone(), column.dictionary)
                .set_column_dictionary_page_size_limit(path.clone(), column.dictionary_page_bytes)
                .set_column_data_page_size_limit(path.clone(), column.page_bytes)
                .set_column_statistics_enabled(path.clone(), column.statistics)
                .set_column_write_page_header_statistics(path.clone(), column.page_statistics)
                .set_column_data_page_v2_compression_ratio_threshold(path.clone(), threshold);
            if let Some(rows) = column.page_rows {
                builder = builder.set_column_data_page_row_count_limit(path.clone(), rows.get());
            }
            if let Some(encoding) = &column.encoding {
                let encoding = encoding.parse()?;
                if matches!(
                    encoding,
                    Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY
                ) {
                    return Err(invalid("a dictionary encoding cannot be a fallback"));
                }
                builder = builder.set_column_encoding(path.clone(), encoding);
            }
            if let Some((block_size, mini_blocks)) = column.delta_packing {
                builder = builder.set_column_delta_binary_packed_encoder_options(
                    path.clone(),
                    DeltaBinaryPackedEncoderOptions::try_new(block_size, mini_blocks)?,
                );
            }
            if let Some((fpp, ndv)) = column.bloom {
                let bloom = BloomFilterProperties::builder()
                    .with_fpp(fpp)
                    .with_max_ndv(ndv)
                    .try_build()?;
                builder = builder.set_column_bloom_filter_properties(path, bloom);
            }
        }
        Ok(builder.build())
    }
}

#[cfg(test)]
mod tests;
