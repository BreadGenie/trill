from __future__ import annotations

import ctypes
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from pyrnnoise import rnnoise as _rnnoise

from audio_io import match_length, resample_audio
from runners import RunnerOutput

RNNOISE_SR = int(_rnnoise.SAMPLE_RATE)
FRAME_SIZE = int(_rnnoise.FRAME_SIZE)
PCM_SCALE = 32768.0


class RnnoiseRunner:
    name = "rnnoise"

    def __init__(self) -> None:
        lib_path = Path(_rnnoise.LIBRNNOISE)
        self.metadata: dict[str, Any] = {
            "runtime": "pyrnnoise (Xiph librnnoise.so C library)",
            "sample_rate": RNNOISE_SR,
            "frame_size": FRAME_SIZE,
            "library_path": str(lib_path),
            "library_bytes": lib_path.stat().st_size if lib_path.is_file() else 0,
        }

    def run_clip(self, noisy_audio: np.ndarray, sample_rate: int) -> RunnerOutput:
        audio = np.asarray(noisy_audio, dtype=np.float32)
        orig_len = len(audio)
        t0 = time.perf_counter()

        work_audio = resample_audio(audio, sample_rate, RNNOISE_SR)
        work_len = len(work_audio)
        num_frames = max(1, math.ceil(work_len / FRAME_SIZE))
        padded_len = num_frames * FRAME_SIZE
        padded = match_length(work_audio, padded_len) * PCM_SCALE
        output = np.zeros(padded_len, dtype=np.float32)
        frame_in = np.empty(FRAME_SIZE, dtype=np.float32)
        frame_out = np.empty(FRAME_SIZE, dtype=np.float32)
        in_ptr = frame_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        out_ptr = frame_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        state = _rnnoise.lib.rnnoise_create(None)
        if not state:
            raise RuntimeError("rnnoise_create returned NULL")
        try:
            for idx in range(num_frames):
                start = idx * FRAME_SIZE
                np.copyto(frame_in, padded[start : start + FRAME_SIZE])
                _rnnoise.lib.rnnoise_process_frame(state, out_ptr, in_ptr)
                output[start : start + FRAME_SIZE] = frame_out
        finally:
            _rnnoise.lib.rnnoise_destroy(state)

        denoised = output[:work_len] / PCM_SCALE
        if sample_rate != RNNOISE_SR:
            denoised = resample_audio(denoised, RNNOISE_SR, sample_rate)
        denoised = match_length(denoised, orig_len)
        elapsed_sec = time.perf_counter() - t0
        return RunnerOutput(
            audio=denoised,
            elapsed_sec=elapsed_sec,
            sample_rate=sample_rate,
        )
