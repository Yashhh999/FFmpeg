//! `rustmpeg-simd` — DSP kernels translated from FFmpeg x86/ARM assembly
//! to `std::arch` intrinsics, behind runtime CPU dispatch.
//!
//! Contract (see `.rustmpeg/contexts/ctx_simd_asm.md`):
//! - Every kernel has a scalar reference implementation that is always
//!   correct and is the differential oracle for the SIMD paths.
//! - SIMD paths use unaligned loads only (results identical to the asm
//!   `movdqa` paths; never fault on unaligned frame pointers).
//! - Wrapping arithmetic matches asm two's-complement semantics exactly.
//! - `unsafe` is confined to this crate, each block with a `// SAFETY:` note.
//! - Dispatch respects `rustmpeg_util::cpu` force/mask overrides, mirroring
//!   `av_force_cpu_flags` / `av_set_cpu_flags_mask` test behavior.

pub mod dispatch;
pub mod kernels;
pub mod pixelops;

pub use dispatch::{cpu_flags, has_avx2, has_sse41, supports};
pub use pixelops::{sad_u16, sad_u16_scalar, ssd_u8, ssd_u8_scalar, sum_u8, sum_u8_scalar};
