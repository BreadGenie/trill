import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from .config import SAMPLE_RATE
from .export import load_model_from_binary
from .model import ERBGTCRN48k
from .streaming import StreamingERBGTCRN48k


def load_model(weights_path: Path, manifest_path: Path | None = None, device: str = "cpu") -> ERBGTCRN48k:
    if weights_path.suffix == ".bin":
        return load_model_from_binary(weights_path, manifest_path).to(device).eval()

    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    model = ERBGTCRN48k()
    if isinstance(ckpt, dict):
        if "ema_state" in ckpt and ckpt["ema_state"] is not None:
            state = ckpt["ema_state"]
        elif "model_state" in ckpt:
            state = ckpt["model_state"]
        elif "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint format in {weights_path}")
    model.load_state_dict(state)
    return model.fuse_bn().to(device).eval()


def enhance_file(
    weights_path: Path,
    in_path: Path,
    out_path: Path,
    manifest_path: Path | None = None,
    device: str = "cpu",
) -> None:
    model = load_model(weights_path, manifest_path=manifest_path, device=device)
    streamer = StreamingERBGTCRN48k(model, device=device)

    audio, sr = sf.read(str(in_path), dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        resampled = []
        for ch in range(audio.shape[1]):
            resampled.append(resample_poly(audio[:, ch], SAMPLE_RATE, sr).astype(np.float32))
        audio = np.stack(resampled, axis=1)

    enhanced_channels = []
    for ch in range(audio.shape[1]):
        enhanced_channels.append(streamer.process_audio(audio[:, ch]))
    enhanced = np.stack(enhanced_channels, axis=1)
    if enhanced.shape[1] == 1:
        enhanced = enhanced[:, 0]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), enhanced, SAMPLE_RATE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run streaming ERB-GTCRN-48k inference on a WAV file.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--in", dest="in_path", type=Path, required=True)
    parser.add_argument("--out", dest="out_path", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    enhance_file(
        weights_path=args.weights,
        in_path=args.in_path,
        out_path=args.out_path,
        manifest_path=args.manifest,
        device=args.device,
    )


if __name__ == "__main__":
    main()
