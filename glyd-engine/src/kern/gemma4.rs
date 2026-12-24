//! kernels/gemma4.cu's kernel with a typed launch (`KernG4`): a draft model's input, two rows side by side. The family's norms, its residual and its activation are lists of the
//! row kernels' (src/kern/steps.rs), its attention the attention kind's.

use crate::dev::Dev;
use crate::ffi::Result;

/// kernels/gemma4.cu's kernel by its type (`crate::kt`): a launch with arguments of other types than the kernel's does not compile.
pub struct KernG4 {
    pub(crate) draft_in: crate::kt::g4_draft_in,
}

impl KernG4 {
    pub fn load(dev: &Dev) -> Result<KernG4> {
        Ok(KernG4 { draft_in: dev.typed()? })
    }
}
