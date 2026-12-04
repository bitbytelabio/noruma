//! Edit tools in omp's three variants (replace, apply_patch, hashline), selected per model,
//! plus the shared write path and syntax auto-repair.

pub mod apply_patch;
pub mod autorepair;
pub mod env;
pub mod fuzzy;
pub mod hashline;
pub mod normalize;
pub mod patch;
pub mod replace;
pub mod settings;
pub mod tools;
pub mod write;

#[cfg(test)]
pub(crate) mod test_support;

pub use env::{EDIT_FAMILY, EditEnv, PreWriteFn};
pub use hashline::tool::hashline_edit_tool;
pub use replace::ReplaceError;
pub use settings::{AutoRepairSettings, EditMode, EditSettings};
pub use tools::edit_tools;
