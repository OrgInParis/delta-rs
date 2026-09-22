//! Versioned transport for current native Delta physical operators.
//!
//! Unlike the deprecated `DeltaPhysicalCodec`, this preserves the kernel scan
//! contract, exact file identities, deletion vectors and column transforms.
use arrow_schema::SchemaRef;
use std::sync::Arc;

use datafusion::{
    common::{DataFusionError, Result},
    execution::TaskContext,
    physical_plan::ExecutionPlan,
};
use datafusion_proto::{
    physical_plan::{
        PhysicalExtensionCodec, PhysicalPlanDecodeContext, PhysicalProtoConverterExtension,
    },
    protobuf::PhysicalExprNode,
};
use prost::Message;
use serde::{Deserialize, Serialize};

use super::cdf::physical::{CdfScanExec, CdfTransport};
use super::table_provider::next::scan::transport::ScanTransport;
use super::{DataValidationExec, column_mapping::ColumnMappingExec, physical::MetricObserverExec};
use crate::operations::{
    delete, merge,
    merge::{barrier::MergeBarrierExec, validation::MergeValidationExec},
    update,
};
use crate::operations::write::physical::{DeltaWriteExec, WriteSinkTransport};

const MAGIC: &[u8] = b"DELTA-EXEC\0";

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
        schema: SchemaRef,
    },
    ColumnMapping {
        schema: SchemaRef,
    },
    MergeBarrier {
        column: String,
        expression: Vec<u8>,
        observation_id: uuid::Uuid,
    },
    MergeValidation {
        column: String,
        ordinal: String,
        expression: Vec<u8>,
    },
    Observer {
        id: String,
        observation_id: uuid::Uuid,
    },
}

/// Native Delta operator codec. Compose with the application's other codecs.
#[derive(Debug, Default)]
pub struct DeltaExecutionCodec;

impl DeltaExecutionCodec {
    /// Whether this codec owns the transport discriminator.
    pub fn recognizes(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC)
    }
}

fn invalid(error: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::Plan(format!("Delta physical transport: {error}"))
}

impl DeltaExecutionCodec {
    /// Encode Delta operators using the enclosing codec for captured functions.
    pub fn encode(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        buf: &mut Vec<u8>,
        converter: &dyn PhysicalProtoConverterExtension,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<()> {
        let expr = |expr| {
            converter
                .physical_expr_to_proto(expr, codec)
                .map(|p| p.encode_to_vec())
        };
        let operator = if let Some(node) = plan.downcast_ref::<DeltaWriteExec>() {
            Operator::Write { config: node.config.clone(), contains_cdc: node.contains_cdc }
        } else if let Some(scan) = ScanTransport::capture(plan.as_ref())? {
            Operator::Scan(scan)
        } else if let Some(scan) = plan.downcast_ref::<CdfScanExec>() {
            Operator::Cdf(CdfTransport::capture(scan, converter, codec)?)
        } else if let Some(node) = plan.downcast_ref::<DataValidationExec>() {
            Operator::Validation {
                expression: expr(&node.transport_expression())?,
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
            // Check that the id belongs to a native, reconstructible observer.
            observer(
                node.id(),
                &plan.children().into_iter().cloned().collect::<Vec<_>>(),
            )?;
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
        let payload = serde_json::to_vec(&Envelope {
            version: 2,
            operator,
        })
        .map_err(invalid)?;
        buf.extend_from_slice(MAGIC);
        buf.extend(payload);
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
        if envelope.version != 2 {
            return Err(invalid(format!("unsupported version {}", envelope.version)));
        }
        if let Operator::Scan(scan) = envelope.operator {
            return scan.restore(inputs, ctx);
        }
        if let Operator::Cdf(scan) = envelope.operator {
            if !inputs.is_empty() {
                return Err(invalid("CDF source has no relational children"));
            }
            return scan.restore(ctx, converter, codec);
        }
        let [input] = inputs else {
            return Err(invalid("operator requires exactly one input"));
        };
        let context = PhysicalPlanDecodeContext::new(ctx, codec);
        let expr = |bytes: Vec<u8>| {
            converter.proto_to_physical_expr(
                &PhysicalExprNode::decode(bytes.as_slice()).map_err(invalid)?,
                &input.schema(),
                &context,
            )
        };
        match envelope.operator {
            Operator::Write { config, contains_cdc } => Ok(Arc::new(
                DeltaWriteExec::from_transport(input.clone(), config, contains_cdc)
            )),
            Operator::Cdf(_) => unreachable!(),
            Operator::Validation { expression, schema } => Ok(Arc::new(
                DataValidationExec::try_new(input.clone(), expr(expression)?, Some(schema))?,
            )),
            Operator::ColumnMapping { schema } => Ok(Arc::new(
                ColumnMappingExec::from_physical_schema(input.clone(), schema)?,
            )),
            Operator::MergeBarrier { column, expression, observation_id } => Ok(Arc::new(MergeBarrierExec::new(
                input.clone(),
                Arc::new(column),
                expr(expression)?,
            ).with_observation_id(observation_id))),
            Operator::MergeValidation {
                column,
                ordinal,
                expression,
            } => Ok(Arc::new(MergeValidationExec::new(
                input.clone(),
                expr(expression)?,
                Arc::new(column),
                Arc::new(ordinal),
            ))),
            Operator::Observer { id, observation_id } => {
                let node = observer(&id, inputs)?;
                let node = node.downcast_ref::<MetricObserverExec>()
                    .ok_or_else(|| invalid("native observer factory returned a different operator"))?;
                Ok(Arc::new(node.with_observation_id(observation_id)))
            },
            Operator::Scan(_) => unreachable!(),
        }
    }
}

fn observer(id: &str, inputs: &[Arc<dyn ExecutionPlan>]) -> Result<Arc<dyn ExecutionPlan>> {
    for factory in [
        merge::metric_observer,
        update::metric_observer,
        delete::metric_observer,
        crate::operations::write::metrics::metric_observer,
    ] {
        if let Some(node) = factory(id, inputs)? {
            return Ok(node);
        }
    }
    Err(invalid(format!("unknown native observer {id}")))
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
