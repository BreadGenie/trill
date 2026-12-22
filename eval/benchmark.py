from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm

from audio_io import TARGET_SR, load_mono_wav, save_mono_wav
from datasets import download_real_testset, make_smoke_set
from metrics import ClipMetrics, DnsmosScorer, aggregate_metrics, evaluate_clip
from runners import DenoiseRunner
from runners.dtln import DtlnRunner
from runners.external import ExternalRunner
from runners.noisy import NoisyRunner
from runners.rnnoise import RnnoiseRunner


def _parse_candidate(spec: str) -> tuple[str, str]:
    if "=" not in spec:
        raise ValueError(f"Invalid --candidate '{spec}'. Expected 'name=command_template'.")
    name, cmd = spec.split("=", 1)
    name = name.strip()
    cmd = cmd.strip()
    if not name or not cmd:
        raise ValueError(f"Invalid --candidate '{spec}'. Name and command must be non-empty.")
    return name, cmd


def _build_runners(
    runner_names: list[str],
    candidate_specs: list[str],
    dtln_assets_dir: Path | None,
) -> list[DenoiseRunner]:
    runners: list[DenoiseRunner] = []
    for raw_name in runner_names:
        name = raw_name.strip().lower()
        if not name:
            continue
        if name == "noisy":
            runners.append(NoisyRunner())
        elif name == "rnnoise":
            runners.append(RnnoiseRunner())
        elif name == "dtln":
            runners.append(DtlnRunner(assets_dir=dtln_assets_dir))
        else:
            raise ValueError(f"Unknown built-in runner '{raw_name}'. Valid: noisy, rnnoise, dtln.")

    for spec in candidate_specs:
        name, cmd = _parse_candidate(spec)
        runners.append(ExternalRunner(name=name, cmd_template=cmd))

    if not runners:
        raise ValueError("No runners selected.")
    return runners


def _list_pairs(dataset_dir: Path) -> list[tuple[str, Path, Path]]:
    clean_dir = dataset_dir / "clean"
    noisy_dir = dataset_dir / "noisy"
    if not clean_dir.is_dir() or not noisy_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'clean/' and 'noisy/' subdirectories under {dataset_dir}."
        )
    clean_files = {p.name: p for p in sorted(clean_dir.glob("*.wav"))}
    noisy_files = {p.name: p for p in sorted(noisy_dir.glob("*.wav"))}
    common = sorted(set(clean_files) & set(noisy_files))
    if not common:
        raise RuntimeError(f"No matching .wav pairs found in {clean_dir} and {noisy_dir}.")
    return [(name, clean_files[name], noisy_files[name]) for name in common]


def _fmt(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def _fmt_bytes(size: int | None) -> str:
    if not size:
        return "n/a"
    return f"{size / (1024.0 * 1024.0):.2f} MB"


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Noise Suppression Benchmark Report",
        "",
        f"- Dataset: `{report['dataset_dir']}` ({report['num_clips']} clips, {report['total_duration_sec']:.2f}s @ {TARGET_SR} Hz)",
        "- Reference metrics (WB-PESQ, STOI, SI-SDR) are lag-aligned within ±60 ms to compare causal streaming models fairly; `Lag (ms)` reports the mean optimal shift.",
        "",
        "| Runner | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | WB-PESQ | STOI | SI-SDR 48k (dB) | SI-SDR 16k (dB) | Lag (ms) | RTF |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in report["runners"]:
        agg = entry["summary"]
        lines.append(
            "| "
            + " | ".join(
                [
                    entry["name"],
                    _fmt(agg["dnsmos_sig"]),
                    _fmt(agg["dnsmos_bak"]),
                    _fmt(agg["dnsmos_ovrl"]),
                    _fmt(agg["wb_pesq"]),
                    _fmt(agg["stoi"]),
                    _fmt(agg["si_sdr_48k"], 2),
                    _fmt(agg["si_sdr_16k"], 2),
                    _fmt(agg["lag_ms"], 1),
                    _fmt(agg["rtf"], 4),
                ]
            )
            + " |"
        )

    lines.extend(["", "## Runner Runtimes & Asset Sizes", ""])
    for entry in report["runners"]:
        meta = entry["metadata"]
        details = [f"`{meta.get('runtime', 'unknown')}`"]
        if "models_total_bytes" in meta:
            details.append(f"models: {_fmt_bytes(meta['models_total_bytes'])}")
        if "worklet_bytes" in meta and meta["worklet_bytes"]:
            details.append(f"worklet: {_fmt_bytes(meta['worklet_bytes'])}")
        if "library_bytes" in meta and meta["library_bytes"]:
            details.append(f"lib: {_fmt_bytes(meta['library_bytes'])}")
        lines.append(f"- **{entry['name']}**: " + ", ".join(details))

    lines.extend(["", "## Per-Clip Summary (SI-SDR 48k / BAK / OVRL)", ""])
    runner_names = [entry["name"] for entry in report["runners"]]
    lines.append("| Clip | " + " | ".join(runner_names) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(runner_names)) + " |")
    clip_names = [c["clip"] for c in report["runners"][0]["clips"]]
    for idx, clip_name in enumerate(clip_names):
        cells = [clip_name]
        for entry in report["runners"]:
            c = entry["clips"][idx]
            cells.append(f"{_fmt(c['si_sdr_48k'], 2)} dB / {_fmt(c['dnsmos_bak'], 2)} / {_fmt(c['dnsmos_ovrl'], 2)}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def _run_benchmark(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    samples_dir = out_dir / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    pairs = _list_pairs(dataset_dir)
    runner_names = [item for item in args.runners.split(",") if item.strip()]
    runners = _build_runners(
        runner_names=runner_names,
        candidate_specs=args.candidate,
        dtln_assets_dir=Path(args.dtln_assets_dir) if args.dtln_assets_dir else None,
    )
    dnsmos_scorer = DnsmosScorer(cache_dir=Path(args.cache_dir) if args.cache_dir else None)

    loaded_pairs = [
        (name, load_mono_wav(clean_path, TARGET_SR), load_mono_wav(noisy_path, TARGET_SR))
        for name, clean_path, noisy_path in pairs
    ]
    total_duration_sec = sum(len(clean) / float(TARGET_SR) for _, clean, _ in loaded_pairs)

    for name, clean_audio, _ in loaded_pairs:
        save_mono_wav(samples_dir / "clean" / name, clean_audio, TARGET_SR)

    runner_reports: list[dict[str, Any]] = []
    for runner in runners:
        clip_results: list[ClipMetrics] = []
        runner_samples_dir = samples_dir / runner.name
        runner_samples_dir.mkdir(parents=True, exist_ok=True)

        iterator = tqdm(loaded_pairs, desc=f"Eval {runner.name}", unit="clip")
        for clip_name, clean_audio, noisy_audio in iterator:
            result = runner.run_clip(noisy_audio, TARGET_SR)
            save_mono_wav(runner_samples_dir / clip_name, result.audio, result.sample_rate)
            metrics = evaluate_clip(
                clip_name=clip_name,
                clean_audio=clean_audio,
                est_audio=result.audio,
                sample_rate=result.sample_rate,
                elapsed_sec=result.elapsed_sec,
                dnsmos_scorer=dnsmos_scorer,
            )
            clip_results.append(metrics)

        runner_reports.append(
            {
                "name": runner.name,
                "metadata": runner.metadata,
                "summary": aggregate_metrics(clip_results),
                "clips": [c.to_dict() for c in clip_results],
            }
        )

    report = {
        "dataset_dir": str(dataset_dir),
        "sample_rate": TARGET_SR,
        "num_clips": len(loaded_pairs),
        "total_duration_sec": total_duration_sec,
        "runners": runner_reports,
    }

    report_json_path = out_dir / "report.json"
    report_md_path = out_dir / "report.md"
    report_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = _render_markdown(report)
    report_md_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Wrote {report_json_path} and {report_md_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Head-to-head 48 kHz noise suppression evaluation harness."
    )
    parser.add_argument("--make-smoke-set", metavar="DIR", help="Generate deterministic 4-clip 48 kHz smoke dataset.")
    parser.add_argument(
        "--download-real-testset",
        metavar="DIR",
        help="Download paired 48 kHz VoiceBank+DEMAND test clips via HTTP Range.",
    )
    parser.add_argument("--real-count", type=int, default=24, help="Number of real test pairs to download.")
    parser.add_argument("--dataset-dir", metavar="DIR", help="Dataset directory containing clean/ and noisy/ WAVs.")
    parser.add_argument(
        "--runners",
        default="noisy,rnnoise,dtln",
        help="Comma-separated built-in runners (noisy,rnnoise,dtln).",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="NAME=CMD",
        help="Repeatable external candidate CLI template supporting {in_wav}, {out_wav}, {sr}.",
    )
    parser.add_argument("--out-dir", metavar="DIR", help="Output directory for report.json, report.md, and samples/.")
    parser.add_argument("--dtln-assets-dir", metavar="DIR", help="Override DTLN assets directory.")
    parser.add_argument("--cache-dir", metavar="DIR", help="Override DNSMOS model cache directory.")
    args = parser.parse_args(argv)

    did_action = False
    if args.make_smoke_set:
        smoke_dir = make_smoke_set(Path(args.make_smoke_set))
        print(f"Created smoke dataset at {smoke_dir}")
        did_action = True

    if args.download_real_testset:
        files = download_real_testset(Path(args.download_real_testset), count=args.real_count)
        print(f"Downloaded {len(files)} paired 48 kHz clips to {args.download_real_testset}")
        did_action = True

    if args.dataset_dir:
        if not args.out_dir:
            parser.error("--out-dir is required when running --dataset-dir.")
        _run_benchmark(args)
        did_action = True

    if not did_action:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
