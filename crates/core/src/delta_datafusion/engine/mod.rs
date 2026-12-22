//! The kernel [`Engine`](delta_kernel::Engine) deltalake-core hands the kernel when it runs on a
//! DataFusion session, plus the expression conversions between DataFusion and the kernel.
//!
//! Both live in `deltalake-kernel-executor`: every [`DataFusionEngine`] handler routes
//! through the crate's plan executor, and the kernel's declarative plans run on DataFusion as well.

pub use deltalake_kernel_executor::expressions::to_datafusion_expr;
pub(crate) use deltalake_kernel_executor::expressions::*;
pub use deltalake_kernel_executor::{AsObjectStoreUrl, DataFusionEngine};
