#![no_std]

extern crate alloc;

#[cfg(not(target_arch = "wasm32"))]
extern crate std;

#[cfg(all(target_arch = "wasm32", not(test)))]
mod allocator;

#[cfg(all(target_arch = "wasm32", not(test)))]
#[global_allocator]
static ALLOCATOR: allocator::WasmFreeListAllocator = allocator::WasmFreeListAllocator::new();

#[cfg(all(target_arch = "wasm32", not(test)))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

pub mod aec;
pub mod bwe_declip;
pub mod engine;
pub mod fft;
pub mod math;
pub mod simd;
pub mod speaker_encoder;
pub mod wasm_api;
pub mod weights;

pub use engine::{NsEngine, HOP_LEN, SAMPLE_RATE};
pub use speaker_encoder::{SpkEncoder, SPK_EMB_DIM};
pub use weights::{ModelConfig, Weights};
