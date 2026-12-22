import argparse
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from scipy.signal import resample_poly
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import SAMPLE_RATE, ModelConfig
from .dataset import DynamicMixDataset, FixedHardValDataset, OnlineMixer, SyntheticSmokeDataset
from .export import export_all_artifacts
from .losses import ERBGTCRNLoss
from .model import ERBGTCRN48k
from .streaming import StreamingERBGTCRN48k

DNSMOS_LEN_SEC = 9.01
DNSMOS_POLY_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
DNSMOS_POLY_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
DNSMOS_POLY_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for s_param, m_param in zip(self.shadow.parameters(), model.parameters()):
            s_param.data.mul_(d).add_(m_param.data, alpha=1.0 - d)
        for s_buf, m_buf in zip(self.shadow.buffers(), model.buffers()):
            s_buf.data.copy_(m_buf.data)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _resolve_manifest(manifests_dir: Path, preferred: str, fallback: str) -> Path:
    p = manifests_dir / preferred
    if p.exists():
        return p
    fb = manifests_dir / fallback
    if fb.exists():
        return fb
    return p


def _score_dnsmos(session, input_name: str, wav_48k: np.ndarray) -> dict[str, float]:
    audio_16k = resample_poly(wav_48k.astype(np.float32), 1, 3).astype(np.float32)
    if audio_16k.size == 0:
        return {"sig": 0.0, "bak": 0.0, "ovrl": 0.0}
    win_n = int(DNSMOS_LEN_SEC * 16000)
    while audio_16k.size < win_n:
        audio_16k = np.concatenate([audio_16k, audio_16k])
    num_hops = max(1, int(math.floor(audio_16k.size / 16000.0) - DNSMOS_LEN_SEC) + 1)
    sigs, baks, ovrs = [], [], []
    for i in range(num_hops):
        seg = audio_16k[i * 16000 : i * 16000 + win_n]
        if seg.size < win_n:
            continue
        out = session.run(None, {input_name: seg[np.newaxis, :]})[0][0]
        sigs.append(float(DNSMOS_POLY_SIG(float(out[0]))))
        baks.append(float(DNSMOS_POLY_BAK(float(out[1]))))
        ovrs.append(float(DNSMOS_POLY_OVR(float(out[2]))))
    return {
        "sig": float(np.mean(sigs)),
        "bak": float(np.mean(baks)),
        "ovrl": float(np.mean(ovrs)),
    }


def _run_brutal_eval(
    model: ERBGTCRN48k,
    brutal_dir: Path,
    dnsmos_onnx: Path,
    df_scale: float,
    use_postfilter: bool,
) -> dict[str, float]:
    try:
        import onnxruntime as ort
    except Exception:
        return {}
    if not brutal_dir.is_dir() or not dnsmos_onnx.is_file():
        return {}
    wavs = sorted(brutal_dir.glob("*.wav"))
    if not wavs:
        return {}

    session = ort.InferenceSession(str(dnsmos_onnx), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    streamer = StreamingERBGTCRN48k(
        copy.deepcopy(model).cpu(),
        device="cpu",
        df_scale=df_scale,
        use_postfilter=use_postfilter,
    )
    per_clip: dict[str, dict[str, float]] = {}
    for wav_path in wavs:
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = audio[:, 0]
        if sr != SAMPLE_RATE:
            gcd = math.gcd(sr, SAMPLE_RATE)
            mono = resample_poly(mono, SAMPLE_RATE // gcd, sr // gcd).astype(np.float32)
        enh = streamer.process_audio(mono)
        per_clip[wav_path.stem] = _score_dnsmos(session, input_name, enh)

    metrics = {
        "brutal_sig": float(np.mean([v["sig"] for v in per_clip.values()])),
        "brutal_bak": float(np.mean([v["bak"] for v in per_clip.values()])),
        "brutal_ovrl": float(np.mean([v["ovrl"] for v in per_clip.values()])),
    }
    if "airconditioning" in per_clip:
        metrics["ac_sig"] = per_clip["airconditioning"]["sig"]
    if "restaurant_noisy" in per_clip:
        metrics["rest_bak"] = per_clip["restaurant_noisy"]["bak"]
    if "dog_barking_noisy" in per_clip:
        metrics["dog_bak"] = per_clip["dog_barking_noisy"]["bak"]
    return metrics


@torch.no_grad()
def evaluate(
    model: ERBGTCRN48k,
    loader: DataLoader,
    criterion: ERBGTCRNLoss,
    device: torch.device,
    df_scale: float = 1.0,
    use_postfilter: bool = True,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    batches = 0
    for noisy, clean, is_noise_only in loader:
        noisy = noisy.to(device)
        clean = clean.to(device)
        is_noise_only = is_noise_only.to(device)
        out = model(
            noisy,
            return_aux=True,
            df_scale=df_scale,
            use_postfilter=use_postfilter,
        )
        _, metrics = criterion(
            out["est_wav"].float(),
            clean.float(),
            mix=noisy.float(),
            stage1_wav=out["stage1_wav"].float(),
            p_raw=out["p_raw"].float(),
            is_noise_only=is_noise_only,
        )
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0.0) + v
        batches += 1
    if batches == 0:
        return {"loss_total": 0.0, "sisnr_db": 0.0}
    return {k: v / batches for k, v in totals.items()}


def _build_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    if args.synthetic_smoke:
        train_ds = SyntheticSmokeDataset(
            num_samples=args.epoch_size,
            segment_sec=args.segment_sec,
            seed=args.seed,
            curriculum_phase=args.curriculum_phase,
        )
        val_ds = SyntheticSmokeDataset(
            num_samples=args.val_size,
            segment_sec=args.segment_sec,
            seed=args.seed + 1000,
            curriculum_phase=2,
        )
    else:
        if args.data_dir is None:
            raise ValueError("Provide --data-dir or --synthetic-smoke")
        manifests = args.data_dir / "manifests"
        clean_train = _resolve_manifest(manifests, "clean_train.jsonl", "clean.jsonl")
        clean_val = _resolve_manifest(manifests, "clean_val.jsonl", "clean.jsonl")
        noise_train = _resolve_manifest(manifests, "noise_train.jsonl", "noise.jsonl")
        noise_val = _resolve_manifest(manifests, "noise_val.jsonl", "noise.jsonl")
        rir_path = manifests / "rir.jsonl"
        rir_source = rir_path if rir_path.exists() else None

        mixer = OnlineMixer(
            curriculum_phase=args.curriculum_phase,
            rir_prob=args.rir_prob,
            clip_prob=args.clip_prob,
        )
        train_ds = DynamicMixDataset(
            clean_source=clean_train,
            noise_source=noise_train,
            rir_source=rir_source,
            segment_sec=args.segment_sec,
            epoch_size=args.epoch_size,
            curriculum_phase=args.curriculum_phase,
            mixer=mixer,
        )
        val_ds = FixedHardValDataset(
            clean_source=clean_val,
            noise_source=noise_val,
            rir_source=rir_source,
            segment_sec=args.segment_sec,
            num_samples=args.val_size,
            seed=args.seed + 2026,
        )

    pin = torch.cuda.is_available()
    persist = args.workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=pin,
        persistent_workers=persist,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0 if isinstance(val_ds, FixedHardValDataset) else args.workers,
        pin_memory=pin,
        persistent_workers=False if isinstance(val_ds, FixedHardValDataset) else persist,
        drop_last=False,
    )
    return train_loader, val_loader


def _load_weights_only(ckpt_path: Path, model: ERBGTCRN48k, ema: ModelEMA, device: torch.device) -> None:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    init_state = ckpt.get("ema_state") or ckpt["model_state"]
    model.load_state_dict(init_state, strict=True)
    ema.shadow.load_state_dict(init_state, strict=True)


def train(args: argparse.Namespace) -> dict[str, float]:
    set_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = _build_loaders(args)
    cfg = ModelConfig(use_postfilter=args.use_postfilter)
    model = ERBGTCRN48k(cfg).to(device)
    ema = ModelEMA(model, decay=args.ema_decay)
    criterion = ERBGTCRNLoss(stage=args.stage, pesq_weight=args.pesq_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    amp_enabled = args.amp != "none" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    use_scaler = amp_enabled and args.amp == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 0
    best_val_loss = float("inf")
    global_step = 0
    history: list[dict] = []

    if args.resume_weights is not None and args.resume_weights.exists():
        _load_weights_only(args.resume_weights, model, ema, device)
    elif args.init_from is not None and args.init_from.exists():
        _load_weights_only(args.init_from, model, ema, device)
    elif args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        ckpt_stage = int(ckpt.get("stage", 1))
        if ckpt_stage != args.stage:
            _load_weights_only(args.resume, model, ema, device)
        else:
            model.load_state_dict(ckpt["model_state"])
            if "ema_state" in ckpt and ckpt["ema_state"] is not None:
                ema.shadow.load_state_dict(ckpt["ema_state"])
            if "optimizer_state" in ckpt and ckpt["optimizer_state"] is not None:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            start_epoch = int(ckpt.get("epoch", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            global_step = int(ckpt.get("global_step", 0))

    hist_path = args.out_dir / "history.json"
    if start_epoch > 0 and hist_path.exists():
        try:
            history = json.loads(hist_path.read_text(encoding="utf-8"))[:start_epoch]
        except Exception:
            history = []

    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = max(1, int(0.05 * total_steps))
    min_lr = args.lr * 0.05

    last_val_metrics: dict[str, float] = {"loss_total": 0.0, "sisnr_db": 0.0}
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running: dict[str, float] = {}
        n_batches = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}", disable=args.quiet)
        for noisy, clean, is_noise_only in pbar:
            noisy = noisy.to(device)
            clean = clean.to(device)
            is_noise_only = is_noise_only.to(device)

            lr = _cosine_lr(global_step, total_steps, warmup_steps, args.lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(
                    noisy,
                    return_aux=True,
                    df_scale=args.df_scale,
                    use_postfilter=args.use_postfilter,
                )
            with torch.amp.autocast(device_type=device.type, enabled=False):
                loss, metrics = criterion(
                    out["est_wav"].float(),
                    clean.float(),
                    mix=noisy.float(),
                    stage1_wav=out["stage1_wav"].float(),
                    p_raw=out["p_raw"].float(),
                    is_noise_only=is_noise_only,
                )

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            ema.update(model)
            global_step += 1
            n_batches += 1
            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + v
            pbar.set_postfix(loss=f"{metrics['loss_total']:.4f}", lr=f"{lr:.2e}")

        train_metrics = {k: v / max(1, n_batches) for k, v in running.items()}
        val_metrics = evaluate(
            ema.shadow,
            val_loader,
            criterion,
            device,
            df_scale=args.df_scale,
            use_postfilter=args.use_postfilter,
        )
        if (
            args.brutal_dir is not None
            and args.dnsmos_onnx is not None
            and ((epoch + 1) % max(1, args.brutal_eval_every) == 0 or (epoch + 1) == args.epochs)
        ):
            brutal_metrics = _run_brutal_eval(
                ema.shadow,
                args.brutal_dir,
                args.dnsmos_onnx,
                df_scale=args.df_scale,
                use_postfilter=args.use_postfilter,
            )
            val_metrics.update(brutal_metrics)
        last_val_metrics = val_metrics

        ckpt_data = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "stage": args.stage,
            "curriculum_phase": args.curriculum_phase,
            "df_scale": args.df_scale,
            "use_postfilter": args.use_postfilter,
            "best_val_loss": min(best_val_loss, val_metrics["loss_total"]),
            "model_state": model.state_dict(),
            "ema_state": ema.shadow.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_data, args.out_dir / "last.pt")

        if args.save_every > 0 and ((epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs):
            torch.save(ckpt_data, args.out_dir / f"ep_{epoch + 1:03d}.pt")

        if val_metrics["loss_total"] <= best_val_loss:
            best_val_loss = val_metrics["loss_total"]
            torch.save(ckpt_data, args.out_dir / "best.pt")

        row = {"epoch": epoch + 1, "train": train_metrics, "val": val_metrics}
        history.append(row)
        hist_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    best_path = args.out_dir / "best.pt"
    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        export_model = ERBGTCRN48k(cfg)
        export_model.load_state_dict(best_ckpt["ema_state"])
    else:
        export_model = ema.shadow.cpu()
    export_all_artifacts(export_model, args.out_dir)

    return {
        "best_val_loss": float(best_val_loss),
        "last_val_loss": float(last_val_metrics.get("loss_total", 0.0)),
        "last_val_sisnr_db": float(last_val_metrics.get("sisnr_db", 0.0)),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ERB-GTCRN-48k v4 noise suppression model.")
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--stage", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--curriculum-phase", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--df-scale", type=float, default=1.0)
    parser.add_argument("--use-postfilter", dest="use_postfilter", action="store_true", default=True)
    parser.add_argument("--no-postfilter", dest="use_postfilter", action="store_false")
    parser.add_argument("--pesq-weight", type=float, default=0.30)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--segment-sec", type=float, default=3.5)
    parser.add_argument("--epoch-size", type=int, default=6000)
    parser.add_argument("--val-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--amp", type=str, choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--resume-weights", type=Path, default=None)
    parser.add_argument("--rir-prob", type=float, default=0.20)
    parser.add_argument("--clip-prob", type=float, default=0.08)
    parser.add_argument("--brutal-dir", type=Path, default=None)
    parser.add_argument("--dnsmos-onnx", type=Path, default=None)
    parser.add_argument("--brutal-eval-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/erb_gtcrn_v4"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.synthetic_smoke:
        if args.epochs == 40:
            args.epochs = 1
        if args.batch_size == 16:
            args.batch_size = 2
        if args.segment_sec == 3.5:
            args.segment_sec = 0.25
        if args.epoch_size == 6000:
            args.epoch_size = 4
        if args.val_size == 128:
            args.val_size = 2
        if args.workers == 4:
            args.workers = 0
        args.amp = "none"
    summary = train(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
