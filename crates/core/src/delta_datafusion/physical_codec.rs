//! Versioned transport for current native Delta physical operators.
//!
//! Unlike the deprecated `DeltaPhysicalCodec`, this preserves the kernel scan
//! contract, exact file identities, deletion vectors and column transforms.
use std::sync::Arc;

use arrow_schema::{Schema, SchemaRef};
use datafusion::{
    common::{DataFusionError, Result},
    execution::TaskContext,
    physical_plan::{ExecutionPlan, PhysicalExpr, proto::ExecutionPlanEncodeCtx},
};
use datafusion_proto::{
    physical_plan::{
        PhysicalExtensionCodec, PhysicalPlanDecodeContext, PhysicalProtoConverterExtension,
    },
    protobuf::{
        PhysicalExprNode, PhysicalExtensionNode, PhysicalPlanNode,
        physical_plan_node::PhysicalPlanType,
    },
};
use prost::Message;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::cdf::physical::{CdfScanExec, CdfTransport};
use super::data_validation::PhysicalValidationCheck;
use super::physical::{MetricObserverExec, MetricObserverFunction};
use super::table_provider::next::scan::DeltaScanExec;
use super::table_provider::next::scan::transport::ScanTransport;
use super::{DataValidationExec, column_mapping::ColumnMappingExec};
use crate::operations::{
    delete,
    merge::{
        self,
        barrier::MergeBarrierExec,
        output::MergeOutputExec,
        rows::{MergeRowsExec, Rows},
        validation::MergeValidationExec,
    },
    update,
    write::{
        self,
        physical::{DeltaWriteExec, WriteSinkTransport},
    },
};

/// The first bytes of each payload. The version of the format and the operator follow.
const MAGIC: &[u8] = b"DELTA-EXEC\0";

/// Changes with every change of the format. Only the same version is decoded.
const VERSION: u32 = 6;

#[derive(Serialize, Deserialize)]
enum Operator {
    Write {
        config: WriteSinkTransport,
        contains_cdc: bool,
    },
    Scan(ScanTransport),
    Cdf(CdfTransport),
    Validation {
        expression: Vec<u8>,
        /// The label and the expression of each single check, which name the failed checks.
        checks: Vec<(String, Vec<u8>)>,
        schema: SchemaRef,
    },
    ColumnMapping {
        schema: SchemaRef,
    },
    MergeBarrier {
        column: String,
        expression: Vec<u8>,
        observation_id: Uuid,
    },
    MergeValidation {
        column: String,
        ordinal: String,
        expression: Vec<u8>,
    },
    MergeRows {
        rows: Vec<Rows>,
    },
    MergeOutput,
    Observer {
        id: String,
        observation_id: Uuid,
    },
}

impl Operator {
    fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = [MAGIC, &VERSION.to_le_bytes()].concat();
        serde_json::to_writer(&mut bytes, self).map_err(invalid)?;
        Ok(bytes)
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let payload = bytes
            .strip_prefix(MAGIC)
            .ok_or_else(|| invalid("missing discriminator"))?;
        let (version, operator) = payload
            .split_first_chunk()
            .ok_or_else(|| invalid("missing version"))?;
        let version = u32::from_le_bytes(*version);
        if version != VERSION {
            return Err(invalid(format!(
                "the plan has version {version} of the format, and this process has version {VERSION}"
            )));
        }
        serde_json::from_slice(operator).map_err(invalid)
    }
}

/// Native Delta operator codec. Compose with the application's other codecs.
#[derive(Debug, Default)]
pub struct DeltaExecutionCodec;

fn invalid(error: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::Plan(format!("Delta physical transport: {error}"))
}

impl DeltaExecutionCodec {
    /// Whether this codec owns the transport discriminator.
    pub fn recognizes(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC)
    }

    /// Encode Delta operators using the enclosing codec for captured functions.
    pub fn encode(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        buf: &mut Vec<u8>,
        converter: &dyn PhysicalProtoConverterExtension,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<()> {
        let expr = |expr: &Arc<dyn PhysicalExpr>| {
            converter
                .physical_expr_to_proto(expr, codec)
                .map(|node| node.encode_to_vec())
        };
        let operator = if let Some(node) = plan.downcast_ref::<DeltaWriteExec>() {
            Operator::Write {
                config: node.config.clone(),
                contains_cdc: node.contains_cdc,
            }
        } else if let Some(scan) = ScanTransport::capture(plan.as_ref())? {
            Operator::Scan(scan)
        } else if let Some(scan) = plan.downcast_ref::<CdfScanExec>() {
            Operator::Cdf(CdfTransport::capture(scan, converter, codec)?)
        } else if let Some(node) = plan.downcast_ref::<DataValidationExec>() {
            let (expression, checks) = node.transport_fields();
            Operator::Validation {
                expression: expr(expression)?,
                checks: checks
                    .iter()
                    .map(|check| Ok((check.label.clone(), expr(&check.expr)?)))
                    .collect::<Result<_>>()?,
                schema: node.schema(),
            }
        } else if let Some(node) = plan.downcast_ref::<ColumnMappingExec>() {
            Operator::ColumnMapping {
                schema: node.schema(),
            }
        } else if let Some(node) = plan.downcast_ref::<MergeBarrierExec>() {
            let (column, expression) = node.transport_fields();
            Operator::MergeBarrier {
                column,
                expression: expr(&expression)?,
                observation_id: node.observation_id(),
            }
        } else if let Some(node) = plan.downcast_ref::<MergeValidationExec>() {
            let (column, ordinal, expression) = node.transport_fields();
            Operator::MergeValidation {
                column,
                ordinal,
                expression: expr(&expression)?,
            }
        } else if let Some(node) = plan.downcast_ref::<MergeRowsExec>() {
            Operator::MergeRows {
                rows: node.rows().to_vec(),
            }
        } else if plan.is::<MergeOutputExec>() {
            Operator::MergeOutput
        } else if let Some(node) = plan.downcast_ref::<MetricObserverExec>() {
            observer_function(node.id())?;
            Operator::Observer {
                id: node.id().to_owned(),
                observation_id: node.observation_id(),
            }
        } else {
            return Err(DataFusionError::NotImplemented(format!(
                "Delta codec does not own {}",
                plan.name()
            )));
        };
        buf.extend(operator.to_bytes()?);
        Ok(())
    }

    /// Decode using the application's complete function codec.
    pub fn decode(
        &self,
        buf: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
        converter: &dyn PhysicalProtoConverterExtension,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let operator = Operator::from_bytes(buf)?;
        let input = || match inputs {
            [input] => Ok(Arc::clone(input)),
            _ => Err(invalid("operator requires exactly one input")),
        };
        let context = PhysicalPlanDecodeContext::new(ctx, codec);
        let expr = |bytes: &[u8], schema: &Schema| {
            let node = PhysicalExprNode::decode(bytes).map_err(invalid)?;
            converter.proto_to_physical_expr(&node, schema, &context)
        };
        Ok(match operator {
            Operator::Scan(scan) => scan.restore(inputs, ctx)?,
            Operator::Cdf(_) if !inputs.is_empty() => {
                return Err(invalid("CDF source has no relational children"));
            }
            Operator::Cdf(scan) => scan.restore(ctx, converter, codec)?,
            Operator::Write {
                config,
                contains_cdc,
            } => Arc::new(DeltaWriteExec::from_transport(
                input()?,
                config,
                contains_cdc,
            )),
            Operator::Validation {
                expression,
                checks,
                schema,
            } => {
                let input = input()?;
                let input_schema = input.schema();
                let checks = checks
                    .into_iter()
                    .map(|(label, bytes)| {
                        Ok(PhysicalValidationCheck {
                            expr: expr(&bytes, &input_schema)?,
                            label,
                        })
                    })
                    .collect::<Result<_>>()?;
                Arc::new(DataValidationExec::try_new(
                    input,
                    expr(&expression, &input_schema)?,
                    Some(schema),
                    checks,
                )?)
            }
            Operator::ColumnMapping { schema } => {
                Arc::new(ColumnMappingExec::from_physical_schema(input()?, schema)?)
            }
            Operator::MergeBarrier {
                column,
                expression,
                observation_id,
            } => {
                let input = input()?;
                let expression = expr(&expression, &input.schema())?;
                Arc::new(
                    MergeBarrierExec::new(input, Arc::new(column), expression)
                        .with_observation_id(observation_id),
                )
            }
            Operator::MergeValidation {
                column,
                ordinal,
                expression,
            } => {
                let input = input()?;
                let expression = expr(&expression, &input.schema())?;
                Arc::new(MergeValidationExec::new(
                    input,
                    expression,
                    Arc::new(column),
                    Arc::new(ordinal),
                ))
            }
            Operator::MergeRows { rows } => Arc::new(MergeRowsExec::new(input()?, rows)),
            Operator::MergeOutput => match inputs {
                [changed, copied] => Arc::new(MergeOutputExec::try_new(
                    Arc::clone(changed),
                    Arc::clone(copied),
                )?),
                _ => return Err(invalid("the output of a merge requires two inputs")),
            },
            Operator::Observer { id, observation_id } => {
                let function = observer_function(&id)?;
                Arc::new(
                    MetricObserverExec::new(id, input()?, function)
                        .with_observation_id(observation_id),
                )
            }
        })
    }
}

/// Encode a data scan with its child. DataFusion calls this through
/// [`ExecutionPlan::try_to_proto`] before any codec, because its own encoding of the child would
/// fail. The result is decoded by [`DeltaExecutionCodec::decode`] like every other operator.
pub(super) fn encode_data_scan(
    scan: &DeltaScanExec,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<PhysicalPlanNode> {
    Ok(PhysicalPlanNode {
        physical_plan_type: Some(PhysicalPlanType::Extension(PhysicalExtensionNode {
            node: Operator::Scan(ScanTransport::of_data(scan)?).to_bytes()?,
            inputs: vec![ctx.encode_child(&scan.portable_input()?)?],
            plan_name: None,
        })),
    })
}

/// The function of a metric observer. A plan carries its name, never a function pointer.
fn observer_function(id: &str) -> Result<MetricObserverFunction> {
    [
        merge::metric_observer,
        update::metric_observer,
        delete::metric_observer,
        write::metrics::metric_observer,
    ]
    .into_iter()
    .find_map(|function| function(id))
    .ok_or_else(|| invalid(format!("unknown native observer {id}")))
}

impl PhysicalExtensionCodec for DeltaExecutionCodec {
    fn try_encode(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        buf: &mut Vec<u8>,
        converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<()> {
        self.encode(plan, buf, converter, self)
    }

    fn try_decode(
        &self,
        buf: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
        converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.decode(buf, inputs, ctx, converter, self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field};
    use datafusion::catalog::memory::MemorySourceConfig;
    use datafusion::logical_expr::Operator as Comparison;
    use datafusion::physical_expr::expressions::{binary, col, lit};
    use datafusion::physical_plan::{collect, displayable, empty::EmptyExec};
    use datafusion::prelude::SessionContext;
    use datafusion_proto::physical_plan::DefaultPhysicalProtoConverter;

    use crate::test_utils::other_process::transported;

    /// Rows with the columns `id` and `file`.
    fn input(ids: &[i64]) -> Arc<dyn ExecutionPlan> {
        let files = ids.iter().map(|id| format!("file-{id}"));
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int64Array::from_iter_values(ids.iter().copied())) as ArrayRef,
            ),
            ("file", Arc::new(StringArray::from_iter_values(files))),
        ])
        .unwrap();
        let schema = batch.schema();
        MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    /// The node of another process that stands for `node`, after a check of what both show.
    fn received<T: ExecutionPlan>(node: T) -> Arc<dyn ExecutionPlan> {
        let node: Arc<dyn ExecutionPlan> = Arc::new(node);
        let received = transported(Arc::clone(&node), &SessionContext::new()).unwrap();
        assert!(received.is::<T>());
        assert_eq!(received.schema(), node.schema());
        assert_eq!(
            displayable(received.as_ref()).indent(true).to_string(),
            displayable(node.as_ref()).indent(true).to_string()
        );
        received
    }

    async fn run(plan: Arc<dyn ExecutionPlan>) -> Result<Vec<RecordBatch>> {
        collect(plan, SessionContext::new().task_ctx()).await
    }

    #[tokio::test]
    async fn a_failed_check_is_named_in_another_process() {
        let input = input(&[1, 9]);
        // The columns of the check are nullable, and those of the table are not.
        let schema = input.schema();
        let fields = schema.fields().iter().map(|field| {
            assert!(!field.is_nullable());
            field.as_ref().clone().with_nullable(true)
        });
        let schema = Arc::new(Schema::new(fields.collect::<Vec<_>>()));
        let below = |limit: i64| {
            let id = col("id", &input.schema()).unwrap();
            binary(id, Comparison::Lt, lit(limit), &input.schema()).unwrap()
        };
        let checks = [("small", 8), ("tiny", 5), ("large", 100)].map(|(label, limit)| {
            PhysicalValidationCheck {
                expr: below(limit),
                label: label.into(),
            }
        });
        let validation = |limit| {
            DataValidationExec::try_new(
                Arc::clone(&input),
                below(limit),
                Some(Arc::clone(&schema)),
                checks.to_vec(),
            )
            .unwrap()
        };

        let expected = run(Arc::new(validation(5))).await.unwrap_err().to_string();
        let received_validation = received(validation(5));
        assert_eq!(received_validation.schema(), schema);
        let error = run(received_validation).await.unwrap_err().to_string();
        assert_eq!(error, expected);
        assert!(error.contains("small") && error.contains("tiny"), "{error}");
        assert!(!error.contains("large"), "{error}");

        // The combined check decides, and the single ones only name what failed.
        let rows = run(received(validation(10))).await.unwrap();
        assert_eq!(rows[0].num_rows(), 2);
    }

    #[tokio::test]
    async fn mapped_columns_have_their_names_in_another_process() {
        let input = input(&[1, 2]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("col-1", DataType::Int64, false),
            Field::new("col-2", DataType::Utf8, false),
        ]));
        let mapping =
            ColumnMappingExec::from_physical_schema(Arc::clone(&input), Arc::clone(&schema));

        let rows = run(received(mapping.unwrap())).await.unwrap();

        let expected = run(input).await.unwrap();
        assert_eq!(rows[0].schema(), schema);
        assert_eq!(rows[0].columns(), expected[0].columns());
    }

    #[test]
    fn mapped_columns_need_one_name_for_each_column() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let error = ColumnMappingExec::from_physical_schema(input(&[1]), schema).unwrap_err();
        assert_eq!(
            error.strip_backtrace(),
            "Error during planning: column mapping transport changed field count"
        );
    }

    #[test]
    fn a_merge_barrier_keeps_its_identity() {
        let input = input(&[1]);
        let file = col("file", &input.schema()).unwrap();
        let barrier = MergeBarrierExec::new(input, Arc::new("path".into()), Arc::clone(&file));
        let id = barrier.observation_id();

        let received = received(barrier);

        let received = received.downcast_ref::<MergeBarrierExec>().unwrap();
        let (column, expression) = received.transport_fields();
        assert_eq!((column.as_str(), &expression), ("path", &file));
        assert_eq!(received.observation_id(), id);
    }

    #[test]
    fn a_merge_validation_keeps_its_columns() {
        let input = input(&[1]);
        let file = col("file", &input.schema()).unwrap();
        let validation = MergeValidationExec::new(
            input,
            Arc::clone(&file),
            Arc::new("path".into()),
            Arc::new("ordinal".into()),
        );

        let received = received(validation);

        let received = received.downcast_ref::<MergeValidationExec>().unwrap();
        let (column, ordinal, expression) = received.transport_fields();
        assert_eq!(
            (column.as_str(), ordinal.as_str(), &expression),
            ("path", "ordinal", &file)
        );
    }

    #[test]
    fn the_rows_of_a_merge_keep_what_becomes_of_them() {
        let rows = vec![Rows::WithPreimage, Rows::Written, Rows::Dropped];

        let received = received(MergeRowsExec::new(input(&[1]), rows.clone()));

        let received = received.downcast_ref::<MergeRowsExec>().unwrap();
        assert_eq!(received.rows(), rows);
    }

    #[test]
    fn the_output_of_a_merge_keeps_both_inputs() {
        let output = MergeOutputExec::try_new(input(&[1]), input(&[2, 3])).unwrap();

        let received = received(output);

        assert!(received.is::<MergeOutputExec>());
        assert_eq!(received.children().len(), 2);
        let bytes = Operator::MergeOutput.to_bytes().unwrap();
        let error = DeltaExecutionCodec
            .decode(
                &bytes,
                &[input(&[1])],
                &TaskContext::default(),
                &DefaultPhysicalProtoConverter {},
                &DeltaExecutionCodec,
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("requires two inputs"), "{error}");
    }

    #[tokio::test]
    async fn an_observer_counts_in_another_process() {
        for (name, metric) in [
            ("merge_source_count", "num_source_rows"),
            ("merge_target_count", "num_target_rows"),
            ("delete_source_count", "num_source_rows"),
            ("delete_rescued_count", "num_source_rows"),
            ("write_source_count", "num_source_rows"),
        ] {
            let function = observer_function(name).unwrap();
            let observer = MetricObserverExec::new(name.into(), input(&[1, 2, 3]), function);
            let id = observer.observation_id();

            let received = received(observer);
            run(Arc::clone(&received)).await.unwrap();

            let received = received.downcast_ref::<MetricObserverExec>().unwrap();
            assert_eq!(received.observation_id(), id);
            let count = received.metrics().unwrap().sum_by_name(metric);
            assert_eq!(count.map(|count| count.as_usize()), Some(3), "{name}");
        }
    }

    #[test]
    fn only_known_operators_can_be_encoded() {
        let encode = |plan: Arc<dyn ExecutionPlan>| {
            let mut bytes = Vec::new();
            let error = DeltaExecutionCodec
                .try_encode(plan, &mut bytes, &DefaultPhysicalProtoConverter {})
                .unwrap_err();
            assert_eq!(bytes, b"");
            error
        };

        let error = encode(Arc::new(EmptyExec::new(Arc::new(Schema::empty()))));
        assert!(matches!(&error, DataFusionError::NotImplemented(_)));
        assert_eq!(
            error.strip_backtrace(),
            "This feature is not implemented: Delta codec does not own EmptyExec"
        );
        let observer = MetricObserverExec::new("another".into(), input(&[1]), |_, _| {});
        assert_eq!(
            encode(Arc::new(observer)).strip_backtrace(),
            "Error during planning: Delta physical transport: unknown native observer another"
        );
    }

    fn decoding_error(bytes: &[u8], inputs: &[Arc<dyn ExecutionPlan>]) -> String {
        DeltaExecutionCodec
            .try_decode(
                bytes,
                inputs,
                &SessionContext::new().task_ctx(),
                &DefaultPhysicalProtoConverter {},
            )
            .unwrap_err()
            .strip_backtrace()
    }

    #[test]
    fn a_payload_of_another_format_is_refused() {
        assert!(DeltaExecutionCodec::recognizes(b"DELTA-EXEC\0..."));
        assert!(!DeltaExecutionCodec::recognizes(b"DELTA-EXEC"));

        let other_version = [MAGIC, &3_u32.to_le_bytes(), b"{}"].concat();
        let no_operator = [MAGIC, &VERSION.to_le_bytes(), b"{}"].concat();
        for (bytes, reason) in [
            (b"{}".as_slice(), "missing discriminator"),
            (MAGIC, "missing version"),
            (
                &other_version,
                "the plan has version 3 of the format, and this process has version 6",
            ),
            (&no_operator, "expected value at line 1 column 2"),
        ] {
            assert_eq!(
                decoding_error(bytes, &[]),
                format!("Error during planning: Delta physical transport: {reason}")
            );
        }
    }

    #[test]
    fn an_operator_needs_its_input() {
        let schema = input(&[1]).schema();
        let bytes = Operator::ColumnMapping { schema }.to_bytes().unwrap();
        for inputs in [vec![], vec![input(&[1]), input(&[2])]] {
            assert_eq!(
                decoding_error(&bytes, &inputs),
                "Error during planning: Delta physical transport: operator requires exactly one \
                 input"
            );
        }
    }
}
