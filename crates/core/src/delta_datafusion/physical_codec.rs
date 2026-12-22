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
    merge::{self, barrier::MergeBarrierExec, validation::MergeValidationExec},
    update,
    write::{
        self,
        physical::{DeltaWriteExec, WriteSinkTransport},
    },
};

const MAGIC: &[u8] = b"DELTA-EXEC\0";

/// Changes with every change of the format. Only the same version is decoded.
const VERSION: u32 = 3;

#[derive(Serialize, Deserialize)]
struct Envelope {
    version: u32,
    operator: Operator,
}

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
    Observer {
        id: String,
        observation_id: Uuid,
    },
}

impl Operator {
    fn into_bytes(self) -> Result<Vec<u8>> {
        let envelope = Envelope {
            version: VERSION,
            operator: self,
        };
        let mut bytes = MAGIC.to_vec();
        serde_json::to_writer(&mut bytes, &envelope).map_err(invalid)?;
        Ok(bytes)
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
        buf.extend(operator.into_bytes()?);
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
        let payload = buf
            .strip_prefix(MAGIC)
            .ok_or_else(|| invalid("missing discriminator"))?;
        let envelope: Envelope = serde_json::from_slice(payload).map_err(invalid)?;
        if envelope.version != VERSION {
            return Err(invalid(format!("unsupported version {}", envelope.version)));
        }
        let input = || match inputs {
            [input] => Ok(Arc::clone(input)),
            _ => Err(invalid("operator requires exactly one input")),
        };
        let context = PhysicalPlanDecodeContext::new(ctx, codec);
        let expr = |bytes: &[u8], schema: &Schema| {
            let node = PhysicalExprNode::decode(bytes).map_err(invalid)?;
            converter.proto_to_physical_expr(&node, schema, &context)
        };
        Ok(match envelope.operator {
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
            node: Operator::Scan(ScanTransport::of_data(scan)?).into_bytes()?,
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
