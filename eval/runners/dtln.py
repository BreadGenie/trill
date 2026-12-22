from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import ai_edge_litert.interpreter as tflite
import numpy as np

from audio_io import match_length, resample_audio
from runners import RunnerOutput

DTLN_SR = 16000
FRAME_SIZE = 512
HOP_SIZE = 128
NUM_BINS = 257

DEFAULT_ASSETS_DIR = (
    Path(__file__).resolve().parents[4]
    / "node_modules"
    / "@workadventure"
    / "noise-suppression"
    / "dist"
    / "assets"
)


class DtlnRunner:
    name = "dtln"

    def __init__(self, assets_dir: Path | None = None, num_threads: int = 1) -> None:
        self.assets_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
        self.model1_path = self.assets_dir / "model_quant_1.tflite"
        self.model2_path = self.assets_dir / "model_quant_2.tflite"
        self.worklet_path = self.assets_dir / "audio-worklet-processor.js"

        if not self.model1_path.is_file() or not self.model2_path.is_file():
            raise FileNotFoundError(
                f"DTLN TFLite models not found under {self.assets_dir}. "
                "Expected model_quant_1.tflite and model_quant_2.tflite."
            )

        self.interp1 = tflite.Interpreter(
            model_path=str(self.model1_path),
            num_threads=num_threads,
        )
        self.interp1.allocate_tensors()
        self.m1_in = self.interp1.get_input_details()
        self.m1_out = self.interp1.get_output_details()

        self.interp2 = tflite.Interpreter(
            model_path=str(self.model2_path),
            num_threads=num_threads,
        )
        self.interp2.allocate_tensors()
        self.m2_in = self.interp2.get_input_details()
        self.m2_out = self.interp2.get_output_details()

        model1_bytes = self.model1_path.stat().st_size
        model2_bytes = self.model2_path.stat().st_size
        worklet_bytes = self.worklet_path.stat().st_size if self.worklet_path.is_file() else 0

        self.metadata: dict[str, Any] = {
            "runtime": "ai-edge-litert (XNNPACK CPU)",
            "pipeline": "Meet @workadventure/noise-suppression DTLN 16 kHz (512/128 unwindowed)",
            "internal_sample_rate": DTLN_SR,
            "frame_size": FRAME_SIZE,
            "hop_size": HOP_SIZE,
            "num_threads": num_threads,
            "model1_bytes": model1_bytes,
            "model2_bytes": model2_bytes,
            "models_total_bytes": model1_bytes + model2_bytes,
            "worklet_bytes": worklet_bytes,
            "assets_dir": str(self.assets_dir),
        }

    def _denoise_16k(self, audio_16k: np.ndarray) -> np.ndarray:
        orig_len = len(audio_16k)
        num_hops = max(1, math.ceil(orig_len / HOP_SIZE))
        padded_len = num_hops * HOP_SIZE
        padded = match_length(audio_16k, padded_len)

        in_buffer = np.zeros(FRAME_SIZE, dtype=np.float32)
        out_buffer = np.zeros(FRAME_SIZE, dtype=np.float32)
        out_audio = np.zeros(padded_len, dtype=np.float32)

        state1_shape = tuple(int(dim) for dim in self.m1_in[1]["shape"])
        state2_shape = tuple(int(dim) for dim in self.m2_in[1]["shape"])
        states1 = np.zeros(state1_shape, dtype=np.float32)
        states2 = np.zeros(state2_shape, dtype=np.float32)

        m1_in_audio_idx = self.m1_in[0]["index"]
        m1_in_state_idx = self.m1_in[1]["index"]
        m1_out_mask_idx = self.m1_out[0]["index"]
        m1_out_state_idx = self.m1_out[1]["index"]

        m2_in_audio_idx = self.m2_in[0]["index"]
        m2_in_state_idx = self.m2_in[1]["index"]
        m2_out_audio_idx = self.m2_out[0]["index"]
        m2_out_state_idx = self.m2_out[1]["index"]

        for hop in range(num_hops):
            start = hop * HOP_SIZE
            in_buffer[:-HOP_SIZE] = in_buffer[HOP_SIZE:]
            in_buffer[-HOP_SIZE:] = padded[start : start + HOP_SIZE]

            spectrum = np.fft.rfft(in_buffer)
            in_mag = np.abs(spectrum).astype(np.float32).reshape(1, 1, NUM_BINS)

            self.interp1.set_tensor(m1_in_audio_idx, in_mag)
            self.interp1.set_tensor(m1_in_state_idx, states1)
            self.interp1.invoke()
            mask = self.interp1.get_tensor(m1_out_mask_idx).reshape(NUM_BINS)
            states1 = self.interp1.get_tensor(m1_out_state_idx).copy()

            masked = spectrum * mask
            masked[0] = complex(masked[0].real, 0.0)
            masked[-1] = complex(masked[-1].real, 0.0)
            estimated = np.fft.irfft(masked, n=FRAME_SIZE).astype(np.float32).reshape(1, 1, FRAME_SIZE)

            self.interp2.set_tensor(m2_in_audio_idx, estimated)
            self.interp2.set_tensor(m2_in_state_idx, states2)
            self.interp2.invoke()
            out_block = self.interp2.get_tensor(m2_out_audio_idx).reshape(FRAME_SIZE)
            states2 = self.interp2.get_tensor(m2_out_state_idx).copy()

            out_buffer[:-HOP_SIZE] = out_buffer[HOP_SIZE:]
            out_buffer[-HOP_SIZE:] = 0.0
            out_buffer += out_block
            out_audio[start : start + HOP_SIZE] = out_buffer[:HOP_SIZE]

        return out_audio[:orig_len]

    def run_clip(self, noisy_audio: np.ndarray, sample_rate: int) -> RunnerOutput:
        audio = np.asarray(noisy_audio, dtype=np.float32)
        orig_len = len(audio)
        t0 = time.perf_counter()
        audio_16k = resample_audio(audio, sample_rate, DTLN_SR)
        denoised_16k = self._denoise_16k(audio_16k)
        denoised = resample_audio(denoised_16k, DTLN_SR, sample_rate)
        denoised = match_length(denoised, orig_len)
        elapsed_sec = time.perf_counter() - t0
        return RunnerOutput(
            audio=denoised,
            elapsed_sec=elapsed_sec,
            sample_rate=sample_rate,
        )
