use alloc::alloc::{alloc as rust_alloc, dealloc as rust_dealloc, Layout};
use alloc::boxed::Box;
use core::ptr;
use core::slice;

use crate::engine::{NsEngine, HOP_LEN, SAMPLE_RATE};
use crate::speaker_encoder::{SpkEncoder, SPK_EMB_DIM};

const WASM_ALIGN: usize = 16;

#[no_mangle]
pub extern "C" fn alloc(size: usize) -> *mut u8 {
    let actual = size.max(1);
    let layout = match Layout::from_size_align(actual, WASM_ALIGN) {
        Ok(l) => l,
        Err(_) => return ptr::null_mut(),
    };
    unsafe { rust_alloc(layout) }
}

#[no_mangle]
pub extern "C" fn dealloc(ptr: *mut u8, size: usize) {
    if ptr.is_null() {
        return;
    }
    let actual = size.max(1);
    if let Ok(layout) = Layout::from_size_align(actual, WASM_ALIGN) {
        unsafe { rust_dealloc(ptr, layout) };
    }
}

#[no_mangle]
pub extern "C" fn ns_create(weights_ptr: *const u8, weights_len: usize) -> *mut NsEngine {
    if weights_ptr.is_null() || weights_len == 0 {
        return ptr::null_mut();
    }
    let bytes = unsafe { slice::from_raw_parts(weights_ptr, weights_len) };
    match NsEngine::from_weights_bytes(bytes) {
        Some(engine) => Box::into_raw(Box::new(engine)),
        None => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn ns_destroy(engine: *mut NsEngine) {
    if engine.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(engine));
    }
}

#[no_mangle]
pub extern "C" fn ns_reset(engine: *mut NsEngine) {
    if engine.is_null() {
        return;
    }
    unsafe {
        (*engine).reset();
    }
}

#[no_mangle]
pub extern "C" fn ns_process_frame(
    engine: *mut NsEngine,
    input_ptr: *const f32,
    output_ptr: *mut f32,
) {
    if engine.is_null() || input_ptr.is_null() || output_ptr.is_null() {
        return;
    }
    unsafe {
        let eng = &mut *engine;
        let input: &[f32; HOP_LEN] = &*(input_ptr as *const [f32; HOP_LEN]);
        let output: &mut [f32; HOP_LEN] = &mut *(output_ptr as *mut [f32; HOP_LEN]);
        eng.process_frame(input, output);
    }
}

#[no_mangle]
pub extern "C" fn ns_frame_size() -> usize {
    HOP_LEN
}

#[no_mangle]
pub extern "C" fn ns_sample_rate() -> usize {
    SAMPLE_RATE
}

#[no_mangle]
pub extern "C" fn ns_set_speaker_embedding(
    engine: *mut NsEngine,
    emb_ptr: *const f32,
    emb_len: usize,
) -> u32 {
    if engine.is_null() {
        return 0;
    }
    unsafe {
        let eng = &mut *engine;
        if emb_ptr.is_null() || emb_len == 0 {
            eng.clear_speaker_embedding();
            return 0;
        }
        let emb = slice::from_raw_parts(emb_ptr, emb_len);
        if eng.set_speaker_embedding(emb) { 1 } else { 0 }
    }
}

#[no_mangle]
pub extern "C" fn ns_clear_speaker_embedding(engine: *mut NsEngine) {
    if engine.is_null() {
        return;
    }
    unsafe {
        (*engine).clear_speaker_embedding();
    }
}

#[no_mangle]
pub extern "C" fn spk_create(weights_ptr: *const u8, weights_len: usize) -> *mut SpkEncoder {
    if weights_ptr.is_null() || weights_len == 0 {
        return ptr::null_mut();
    }
    let bytes = unsafe { slice::from_raw_parts(weights_ptr, weights_len) };
    match SpkEncoder::from_weights_bytes(bytes) {
        Some(enc) => Box::into_raw(Box::new(enc)),
        None => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn spk_destroy(enc: *mut SpkEncoder) {
    if enc.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(enc));
    }
}

#[no_mangle]
pub extern "C" fn spk_emb_dim() -> usize {
    SPK_EMB_DIM
}

#[no_mangle]
pub extern "C" fn spk_enroll_pcm(
    enc: *mut SpkEncoder,
    pcm_ptr: *const f32,
    num_samples: usize,
    out_emb_ptr: *mut f32,
) -> u32 {
    if enc.is_null() || pcm_ptr.is_null() || out_emb_ptr.is_null() || num_samples == 0 {
        return 0;
    }
    unsafe {
        let encoder = &mut *enc;
        let pcm = slice::from_raw_parts(pcm_ptr, num_samples);
        let out: &mut [f32; SPK_EMB_DIM] = &mut *(out_emb_ptr as *mut [f32; SPK_EMB_DIM]);
        if encoder.enroll_pcm(pcm, out) { 1 } else { 0 }
    }
}
