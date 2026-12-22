from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class RunnerOutput:
    audio: np.ndarray
    elapsed_sec: float
    sample_rate: int


class DenoiseRunner(Protocol):
    name: str
    metadata: dict[str, Any]

    def run_clip(self, noisy_audio: np.ndarray, sample_rate: int) -> RunnerOutput: ...


@dataclass
class RunnerSpec:
    name: str
    metadata: dict[str, Any] = field(default_factory=dict)
