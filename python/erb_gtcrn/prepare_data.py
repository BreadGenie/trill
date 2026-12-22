import argparse
import json
import random
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

from .dataset import AUDIO_EXTS


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    category: str
    url: str
    filename: str
    approx_gb: float
    license_name: str
    extract_subdir: str
    include_globs: tuple[str, ...] = ()


CORE_DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name="rirs_noises",
        category="rir",
        url="https://www.openslr.org/resources/28/rirs_noises.zip",
        filename="rirs_noises.zip",
        approx_gb=1.3,
        license_name="Apache-2.0",
        extract_subdir="rirs_noises",
    ),
    DatasetSpec(
        name="musan",
        category="noise",
        url="https://www.openslr.org/resources/17/musan.tar.gz",
        filename="musan.tar.gz",
        approx_gb=11.0,
        license_name="CC-BY-4.0",
        extract_subdir="musan",
    ),
    DatasetSpec(
        name="demand_dkitchen_48k",
        category="noise",
        url="https://zenodo.org/records/1227121/files/DKITCHEN_48k.zip?download=1",
        filename="DKITCHEN_48k.zip",
        approx_gb=0.6,
        license_name="CC-BY-SA-3.0",
        extract_subdir="demand_48k/DKITCHEN",
    ),
    DatasetSpec(
        name="demand_dwashing_48k",
        category="noise",
        url="https://zenodo.org/records/1227121/files/DWASHING_48k.zip?download=1",
        filename="DWASHING_48k.zip",
        approx_gb=0.6,
        license_name="CC-BY-SA-3.0",
        extract_subdir="demand_48k/DWASHING",
    ),
    DatasetSpec(
        name="demand_npark_48k",
        category="noise",
        url="https://zenodo.org/records/1227121/files/NPARK_48k.zip?download=1",
        filename="NPARK_48k.zip",
        approx_gb=0.6,
        license_name="CC-BY-SA-3.0",
        extract_subdir="demand_48k/NPARK",
    ),
    DatasetSpec(
        name="demand_nriver_48k",
        category="noise",
        url="https://zenodo.org/records/1227121/files/NRIVER_48k.zip?download=1",
        filename="NRIVER_48k.zip",
        approx_gb=0.6,
        license_name="CC-BY-SA-3.0",
        extract_subdir="demand_48k/NRIVER",
    ),
    DatasetSpec(
        name="demand_omeeting_48k",
        category="noise",
        url="https://zenodo.org/records/1227121/files/OMEETING_48k.zip?download=1",
        filename="OMEETING_48k.zip",
        approx_gb=0.6,
        license_name="CC-BY-SA-3.0",
        extract_subdir="demand_48k/OMEETING",
    ),
    DatasetSpec(
        name="demand_pstation_48k",
        category="noise",
        url="https://zenodo.org/records/1227121/files/PSTATION_48k.zip?download=1",
        filename="PSTATION_48k.zip",
        approx_gb=0.6,
        license_name="CC-BY-SA-3.0",
        extract_subdir="demand_48k/PSTATION",
    ),
    DatasetSpec(
        name="demand_straffic_48k",
        category="noise",
        url="https://zenodo.org/records/1227121/files/STRAFFIC_48k.zip?download=1",
        filename="STRAFFIC_48k.zip",
        approx_gb=0.6,
        license_name="CC-BY-SA-3.0",
        extract_subdir="demand_48k/STRAFFIC",
    ),
    DatasetSpec(
        name="demand_nfield_48k",
        category="noise",
        url="https://zenodo.org/records/1227121/files/NFIELD_48k.zip?download=1",
        filename="NFIELD_48k.zip",
        approx_gb=0.6,
        license_name="CC-BY-SA-3.0",
        extract_subdir="demand_48k/NFIELD",
    ),
    DatasetSpec(
        name="demand_tmetro_48k",
        category="noise",
        url="https://zenodo.org/records/1227121/files/TMETRO_48k.zip?download=1",
        filename="TMETRO_48k.zip",
        approx_gb=0.6,
        license_name="CC-BY-SA-3.0",
        extract_subdir="demand_48k/TMETRO",
    ),
    DatasetSpec(
        name="libritts_r_100",
        category="clean",
        url="https://www.openslr.org/resources/141/train_clean_100.tar.gz",
        filename="train_clean_100.tar.gz",
        approx_gb=8.1,
        license_name="CC-BY-4.0",
        extract_subdir="libritts_r_100",
    ),
    DatasetSpec(
        name="esc50",
        category="noise",
        url="https://github.com/karoldvl/ESC-50/archive/master.zip",
        filename="ESC-50-master.zip",
        approx_gb=0.6,
        license_name="CC-BY-3.0",
        extract_subdir="esc50",
    ),
    DatasetSpec(
        name="dns4_noise_freesound_000",
        category="noise",
        url="https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband/noise_fullband/datasets_fullband.noise_fullband.freesound_000.tar.bz2",
        filename="datasets_fullband.noise_fullband.freesound_000.tar.bz2",
        approx_gb=3.5,
        license_name="CC0/CC-BY",
        extract_subdir="dns4_noise/freesound_000",
    ),
    DatasetSpec(
        name="dns4_noise_audioset_000",
        category="noise",
        url="https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband/noise_fullband/datasets_fullband.noise_fullband.audioset_000.tar.bz2",
        filename="datasets_fullband.noise_fullband.audioset_000.tar.bz2",
        approx_gb=5.4,
        license_name="CC-BY-4.0",
        extract_subdir="dns4_noise/audioset_000",
    ),
    DatasetSpec(
        name="dns4_vctk_000",
        category="clean",
        url="https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband/clean_fullband/datasets_fullband.clean_fullband.vctk_wav48_silence_trimmed_000.tar.bz2",
        filename="datasets_fullband.clean_fullband.vctk_wav48_silence_trimmed_000.tar.bz2",
        approx_gb=3.6,
        license_name="CC-BY-4.0",
        extract_subdir="vctk_48k/shard000",
    ),
    DatasetSpec(
        name="dns4_vctk_001",
        category="clean",
        url="https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband/clean_fullband/datasets_fullband.clean_fullband.vctk_wav48_silence_trimmed_001.tar.bz2",
        filename="datasets_fullband.clean_fullband.vctk_wav48_silence_trimmed_001.tar.bz2",
        approx_gb=3.7,
        license_name="CC-BY-4.0",
        extract_subdir="vctk_48k/shard001",
    ),
    DatasetSpec(
        name="dns4_read_speech_021",
        category="clean",
        url="https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband/clean_fullband/datasets_fullband.clean_fullband.read_speech_021_4.48_4.52.tar.bz2",
        filename="datasets_fullband.clean_fullband.read_speech_021_4.48_4.52.tar.bz2",
        approx_gb=4.9,
        license_name="CC-BY-4.0",
        extract_subdir="dns4_clean/read_speech_021",
    ),
    DatasetSpec(
        name="dns4_read_speech_015",
        category="clean",
        url="https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband/clean_fullband/datasets_fullband.clean_fullband.read_speech_015_4.33_4.35.tar.bz2",
        filename="datasets_fullband.clean_fullband.read_speech_015_4.33_4.35.tar.bz2",
        approx_gb=4.9,
        license_name="CC-BY-4.0",
        extract_subdir="dns4_clean/read_speech_015",
    ),
)


def _dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total / (1024 ** 3)


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "erb-gtcrn-prep/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        with tqdm(total=total or None, unit="B", unit_scale=True, desc=dest.name) as bar:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)


def _extract_archive(archive: Path, dest: Path) -> None:
    marker = dest / ".extracted"
    if marker.exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(dest)
    elif archive.name.endswith(".tar.gz") or archive.suffix == ".tgz":
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(dest)
    elif archive.name.endswith(".tar.bz2") or archive.suffix == ".tbz2":
        extracted = False
        if shutil.which("tar"):
            for tool in ("lbzip2", "pbzip2"):
                if shutil.which(tool):
                    subprocess.run(
                        ["tar", f"--use-compress-program={tool}", "-xf", str(archive), "-C", str(dest)],
                        check=True,
                    )
                    extracted = True
                    break
            if not extracted:
                subprocess.run(["tar", "-xjf", str(archive), "-C", str(dest)], check=True)
                extracted = True
        if not extracted:
            with tarfile.open(archive, "r:bz2") as tf:
                tf.extractall(dest)
    marker.write_text("ok\n", encoding="utf-8")


def _probe_audio(path: Path, source: str) -> dict | None:
    try:
        info = sf.info(str(path))
        if info.frames <= 0 or info.samplerate <= 0:
            return None
        return {
            "path": str(path.resolve()),
            "sample_rate": int(info.samplerate),
            "num_frames": int(info.frames),
            "duration_sec": round(info.frames / info.samplerate, 4),
            "source": source,
        }
    except Exception:
        return None


EXCLUDED_VCTK_SPEAKERS = frozenset({"p232", "p257"})
EXCLUDED_DEMAND_ENVS = frozenset({"PCAFETER", "OOFFICE", "DLIVING", "TBUS", "SPSQUARE"})


def _is_excluded_vctk(path: Path) -> bool:
    parts = {pt.lower() for pt in path.parts}
    stem_prefix = path.stem.split("_")[0].lower()
    return bool(parts & EXCLUDED_VCTK_SPEAKERS) or stem_prefix in EXCLUDED_VCTK_SPEAKERS


def _is_excluded_demand(path: Path) -> bool:
    parts = {pt.upper() for pt in path.parts}
    return bool(parts & EXCLUDED_DEMAND_ENVS)


def index_directory(root: Path, workers: int = 8, seed: int = 42, val_ratio: float = 0.05) -> dict[str, int]:
    buckets: dict[str, list[tuple[Path, str]]] = {"clean": [], "noise": [], "rir": []}

    vctk_dir = root / "vctk_48k"
    if vctk_dir.exists():
        for p in sorted(vctk_dir.rglob("*")):
            if p.suffix.lower() in AUDIO_EXTS and "mic1" in p.name and not _is_excluded_vctk(p):
                buckets["clean"].append((p, "vctk_48k"))
        if not buckets["clean"]:
            for p in sorted(vctk_dir.rglob("*")):
                if p.suffix.lower() in AUDIO_EXTS and not _is_excluded_vctk(p):
                    buckets["clean"].append((p, "vctk_48k"))

    dns4_clean_dir = root / "dns4_clean"
    if dns4_clean_dir.exists():
        for p in sorted(dns4_clean_dir.rglob("*")):
            if p.suffix.lower() in AUDIO_EXTS:
                buckets["clean"].append((p, "dns4_read_speech"))

    libritts_dir = root / "libritts_r_100"
    if libritts_dir.exists():
        for p in sorted(libritts_dir.rglob("*")):
            if p.suffix.lower() in AUDIO_EXTS:
                buckets["clean"].append((p, "libritts_r_100"))

    hf_clean = root / "hf_clean"
    if hf_clean.exists():
        for p in sorted(hf_clean.rglob("*")):
            if p.suffix.lower() in AUDIO_EXTS:
                buckets["clean"].append((p, "hf_clean"))

    dns4_dir = root / "dns4_noise"
    if dns4_dir.exists():
        for p in sorted(dns4_dir.rglob("*")):
            if p.suffix.lower() in AUDIO_EXTS:
                parts_lower = {pt.lower() for pt in p.parts}
                if any("audioset" in pt for pt in parts_lower):
                    src_tag = "dns4_audioset"
                elif any("freesound" in pt for pt in parts_lower):
                    src_tag = "dns4_freesound"
                else:
                    src_tag = "dns4_noise"
                buckets["noise"].append((p, src_tag))

    esc50_dir = root / "esc50"
    if esc50_dir.exists():
        for p in sorted(esc50_dir.rglob("*")):
            if p.suffix.lower() in AUDIO_EXTS:
                buckets["noise"].append((p, "esc50"))

    demand_dir = root / "demand_48k"
    if demand_dir.exists():
        for p in sorted(demand_dir.rglob("*")):
            if p.suffix.lower() in AUDIO_EXTS and not _is_excluded_demand(p):
                buckets["noise"].append((p, "demand_48k"))

    musan_dir = root / "musan"
    if musan_dir.exists():
        for sub in ("noise", "music", "speech"):
            sub_dir = musan_dir / "musan" / sub
            if not sub_dir.exists():
                sub_dir = musan_dir / sub
            if sub_dir.exists():
                source_tag = "musan_babble" if sub == "speech" else f"musan_{sub}"
                for p in sorted(sub_dir.rglob("*")):
                    if p.suffix.lower() in AUDIO_EXTS:
                        buckets["noise"].append((p, source_tag))

    rirs_dir = root / "rirs_noises"
    if rirs_dir.exists():
        for p in sorted(rirs_dir.rglob("*")):
            if p.suffix.lower() not in AUDIO_EXTS:
                continue
            parts_lower = {pt.lower() for pt in p.parts}
            if "pointsource_noises" in parts_lower:
                buckets["noise"].append((p, "slr28_noise"))
            else:
                buckets["rir"].append((p, "slr28_rir"))

    index_dir = root / "manifests"
    index_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    rng = random.Random(seed)

    for category, items in buckets.items():
        records = []
        if items:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_probe_audio, path, src) for path, src in items]
                for fut in tqdm(as_completed(futures), total=len(futures), desc=f"index:{category}"):
                    rec = fut.result()
                    if rec is not None:
                        records.append(rec)
        records.sort(key=lambda r: r["path"])
        rng.shuffle(records)

        all_path = index_dir / f"{category}.jsonl"
        with all_path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        n_val = max(1, int(len(records) * val_ratio)) if len(records) >= 20 else 0
        if category in ("clean", "noise") and n_val > 0:
            val_records = records[:n_val]
            train_records = records[n_val:]
            with (index_dir / f"{category}_train.jsonl").open("w", encoding="utf-8") as f:
                for r in train_records:
                    f.write(json.dumps(r) + "\n")
            with (index_dir / f"{category}_val.jsonl").open("w", encoding="utf-8") as f:
                for r in val_records:
                    f.write(json.dumps(r) + "\n")
        counts[category] = len(records)

    return counts


def _download_hf_subset(root: Path, repo_id: str, max_files: int) -> None:
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError as exc:
        raise RuntimeError("Install optional extra 'data' to download HuggingFace subsets") from exc
    out_dir = root / "hf_clean" / repo_id.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [f for f in list_repo_files(repo_id, repo_type="dataset") if Path(f).suffix.lower() in AUDIO_EXTS]
    for rel in files[:max_files]:
        hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=rel, local_dir=str(out_dir))


DATASET_PRIORITY = {
    "dns4_vctk_000": 0,
    "dns4_vctk_001": 1,
    "dns4_read_speech_021": 2,
    "dns4_read_speech_015": 3,
    "rirs_noises": 4,
    "esc50": 5,
    "dns4_noise_freesound_000": 6,
    "dns4_noise_audioset_000": 7,
    "demand_dkitchen_48k": 8,
    "demand_dwashing_48k": 9,
    "demand_nfield_48k": 10,
    "demand_omeeting_48k": 11,
    "demand_pstation_48k": 12,
    "demand_npark_48k": 13,
    "demand_nriver_48k": 14,
    "demand_straffic_48k": 15,
    "demand_tmetro_48k": 16,
    "libritts_r_100": 20,
    "musan": 25,
}


def select_datasets(max_gb: float, names: set[str] | None = None) -> list[DatasetSpec]:
    ordered = sorted(
        CORE_DATASETS,
        key=lambda d: (DATASET_PRIORITY.get(d.name, 50), d.approx_gb),
    )
    chosen: list[DatasetSpec] = []
    used = 0.0
    for spec in ordered:
        if names is not None and spec.name not in names:
            continue
        if used + spec.approx_gb > max_gb:
            continue
        chosen.append(spec)
        used += spec.approx_gb
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and index 48 kHz datasets for ERB-GTCRN-48k training.")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/data"))
    parser.add_argument("--max-gb", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated dataset names")
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--hf-max-files", type=int, default=500)
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    names = {s.strip() for s in args.datasets.split(",") if s.strip()} if args.datasets else None
    plan = select_datasets(args.max_gb, names=names)

    if args.dry_run:
        summary = [
            {"name": s.name, "category": s.category, "approx_gb": s.approx_gb, "license": s.license_name, "url": s.url}
            for s in plan
        ]
        print(json.dumps({"out_dir": str(args.out_dir), "max_gb": args.max_gb, "selected": summary}, indent=2))
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    archive_dir = args.out_dir / "_archives"

    if not args.index_only:
        def fetch_and_unpack(spec: DatasetSpec) -> str:
            archive_path = archive_dir / spec.filename
            _download_file(spec.url, archive_path)
            _extract_archive(archive_path, args.out_dir / spec.extract_subdir)
            if not args.keep_archives and archive_path.exists():
                archive_path.unlink()
            return spec.name

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(fetch_and_unpack, s) for s in plan]
            for fut in as_completed(futs):
                print(f"prepared: {fut.result()}")

        if args.hf_repo:
            _download_hf_subset(args.out_dir, args.hf_repo, args.hf_max_files)

        if not args.keep_archives and archive_dir.exists():
            shutil.rmtree(archive_dir, ignore_errors=True)

    counts = index_directory(args.out_dir, workers=max(1, args.workers))
    print(json.dumps({"counts": counts, "disk_gb": round(_dir_size_gb(args.out_dir), 3)}, indent=2))


if __name__ == "__main__":
    main()
