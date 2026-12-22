from __future__ import annotations

import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from audio_io import load_mono_wav, match_length, save_mono_wav
from runners import RunnerOutput


class ExternalRunner:
    def __init__(self, name: str, cmd_template: str, cwd: Path | None = None) -> None:
        if "{in_wav}" not in cmd_template or "{out_wav}" not in cmd_template:
            raise ValueError(
                f"Candidate command for '{name}' must contain {{in_wav}} and {{out_wav}} placeholders."
            )
        self.name = name
        self.cmd_template = cmd_template
        self.cwd = cwd
        self.metadata: dict[str, Any] = {
            "runtime": "external-cli",
            "command_template": cmd_template,
        }

    def run_clip(self, noisy_audio: np.ndarray, sample_rate: int) -> RunnerOutput:
        audio = np.asarray(noisy_audio, dtype=np.float32)
        orig_len = len(audio)
        with tempfile.TemporaryDirectory(prefix="ns-eval-ext-") as tmp_dir:
            in_path = Path(tmp_dir) / "input.wav"
            out_path = Path(tmp_dir) / "output.wav"
            save_mono_wav(in_path, audio, sample_rate)
            formatted = self.cmd_template.format(
                in_wav=str(in_path),
                out_wav=str(out_path),
                sr=sample_rate,
            )
            cmd = shlex.split(formatted)
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd,
                cwd=str(self.cwd) if self.cwd is not None else None,
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed_sec = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Candidate '{self.name}' failed (exit {proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout.strip()}"
                )
            if not out_path.is_file():
                raise FileNotFoundError(
                    f"Candidate '{self.name}' exited 0 but did not write {out_path}."
                )
            denoised = load_mono_wav(out_path, expected_sr=sample_rate)
            denoised = match_length(denoised, orig_len)
        return RunnerOutput(
            audio=denoised,
            elapsed_sec=elapsed_sec,
            sample_rate=sample_rate,
        )
