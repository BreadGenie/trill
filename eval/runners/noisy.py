from __future__ import annotations

import numpy as np

from runners import RunnerOutput


class NoisyRunner:
    name = "noisy"

    def __init__(self) -> None:
        self.metadata: dict[str, object] = {
            "runtime": "passthrough",
            "sample_rate": 48000,
        }

    def run_clip(self, noisy_audio: np.ndarray, sample_rate: int) -> RunnerOutput:
        return RunnerOutput(
            audio=np.asarray(noisy_audio, dtype=np.float32).copy(),
            elapsed_sec=0.0,
            sample_rate=sample_rate,
        )
