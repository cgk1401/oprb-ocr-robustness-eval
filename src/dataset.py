"""Dataset download, safe extraction, pairing, and GT reading for OPRB test set."""

from __future__ import annotations

import os
import random
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

OPRB_REPO_ID = "kpurkayastha/OPRB"
OPRB_CATEGORIES = ("text", "nontext")
EXPECTED_COUNTS = {"text": 6000, "nontext": 3000}

# Store large test archives and extracted images in scratch space by default
# so Molab's 1 GB persistent workspace limit is not exceeded.
DEFAULT_DATA_ROOT = Path(
    os.environ.get("OPRB_DATA_ROOT", Path(tempfile.gettempdir()) / "oprb_test")
)


def _iter_with_progress(iterable: Iterable[Any], desc: str, show_progress: bool):
    """Wrap an iterable with tqdm when available and requested."""
    if not show_progress:
        return iterable
    try:
        from tqdm.auto import tqdm

        return tqdm(iterable, desc=desc, leave=False)
    except ImportError:
        return iterable


def extract_flat(
    archive_path: str | Path,
    destination: str | Path,
    allowed_suffix: str,
    show_progress: bool = True,
) -> int:
    """Safely extract files matching `allowed_suffix` into a flat directory."""
    dest_dir = Path(destination)
    dest_dir.mkdir(parents=True, exist_ok=True)
    suffix_lower = allowed_suffix.lower()
    count = 0

    with tarfile.open(archive_path, mode="r:gz") as archive:
        desc = f"Extract {dest_dir.parent.name}/{dest_dir.name}"
        for member in _iter_with_progress(archive, desc=desc, show_progress=show_progress):
            if not member.isfile() or not member.name.lower().endswith(suffix_lower):
                continue

            # Strip archive directories to prevent path traversal and ensure flat pairing.
            filename = Path(member.name).name
            target = dest_dir / filename
            if not target.exists():
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                with stream, target.open("wb") as out:
                    shutil.copyfileobj(stream, out)
            count += 1

    return count


def download_test_category(
    category: str,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    repo_id: str = OPRB_REPO_ID,
    cache_dir: str | Path | None = None,
    show_progress: bool = True,
) -> None:
    """Download and extract only test images and GT transcripts for one OPRB category."""
    if category not in EXPECTED_COUNTS:
        raise ValueError(f"Unknown category '{category}'. Expected one of {OPRB_CATEGORIES}.")

    from huggingface_hub import hf_hub_download

    root = Path(data_root)
    expected = EXPECTED_COUNTS[category]

    for kind, suffix in (("img", ".jpg"), ("gt", ".txt")):
        target_dir = root / category / kind
        existing = list(target_dir.glob(f"*{suffix}")) if target_dir.exists() else []
        if len(existing) >= expected:
            print(f"Reuse {category}/{kind}: {len(existing):,} files at {target_dir}")
            continue

        # Never download train/, img_gt/, or annots/ to enforce fair zero-shot evaluation.
        repo_path = f"test/{category}/{kind}.tar.gz"
        print(f"Downloading {repo_path} ...")
        tar_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=repo_path,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
        extracted = extract_flat(tar_path, target_dir, suffix, show_progress=show_progress)
        print(f"  {category}/{kind}: {extracted:,} {suffix} files -> {target_dir}")


def download_test_split(
    categories: Sequence[str] = OPRB_CATEGORIES,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    repo_id: str = OPRB_REPO_ID,
    cache_dir: str | Path | None = None,
    show_progress: bool = True,
) -> Path:
    """Download and extract all requested OPRB test categories into `data_root`."""
    root = Path(data_root)
    for category in categories:
        download_test_category(
            category=category,
            data_root=root,
            repo_id=repo_id,
            cache_dir=cache_dir,
            show_progress=show_progress,
        )
    return root


def parse_occlusion_metadata(stem: str) -> dict[str, str]:
    """Parse occlusion type and density from an OPRB filename stem.

    OPRB filename convention:
    - With density: `<OcclusionType>__<density>__<batchID...>` (e.g. `Black_Ink__0p5pct__1.tar_...`)
    - Without density: `<OcclusionType>__<batchID...>` (e.g. `Sim__11.tar_...`, `Through_Stamp__110.tar_...`)
    """
    parts = stem.split("__", 2)
    occlusion_type = parts[0] if parts and parts[0] else "unknown"
    # Sim and Through_Stamp filenames omit density, so parts[1] can be a `.tar_...` archive ID
    # when the paper title itself contains `__`.
    has_density = len(parts) >= 3 and bool(parts[1]) and "." not in parts[1]
    return {
        "occlusion_type": occlusion_type,
        "occlusion_density": parts[1] if has_density else "unknown",
    }


def collect_test_pairs(
    categories: Sequence[str] = OPRB_CATEGORIES,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    max_samples_per_category: int | None = None,
    random_seed: int = 42,
) -> list[dict[str, str]]:
    """Pair extracted test images with their GT files, with optional deterministic sampling."""
    root = Path(data_root)
    pairs: list[dict[str, str]] = []

    for category in categories:
        if category not in EXPECTED_COUNTS:
            raise ValueError(f"Unknown category '{category}'. Expected one of {OPRB_CATEGORIES}.")

        image_dir = root / category / "img"
        gt_dir = root / category / "gt"
        images = {p.stem: p for p in image_dir.glob("*.jpg")}
        gts = {p.stem: p for p in gt_dir.glob("*.txt")}
        common = sorted(images.keys() & gts.keys())
        if not common:
            raise RuntimeError(
                f"No paired files for '{category}' in {root}. "
                "Verify download_test_split() completed successfully."
            )

        if max_samples_per_category is not None:
            rng = random.Random(random_seed)
            sample_size = min(max_samples_per_category, len(common))
            common = sorted(rng.sample(common, sample_size))

        for stem in common:
            pairs.append(
                {
                    "category": category,
                    "sample_id": stem,
                    "image_path": str(images[stem]),
                    "gt_path": str(gts[stem]),
                    **parse_occlusion_metadata(stem),
                }
            )

    return pairs


def read_gt_tokens(gt_path: str | Path) -> list[str]:
    """Read token column (field 0) from an OPRB/DocBank 10-column tab-separated GT file."""
    tokens: list[str] = []
    with open(gt_path, "r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            fields = line.rstrip("\r\n").split("\t")
            # Actual OPRB/DocBank rows contain 10 fields:
            # token, x0, y0, x1, y1, R, G, B, font, category (or >= 10 fields).
            if len(fields) >= 10 and fields[0].strip():
                tokens.append(fields[0].strip())
    return tokens


def read_gt_transcript(gt_path: str | Path) -> str:
    """Join OPRB GT tokens in annotation row order using single spaces."""
    return " ".join(read_gt_tokens(gt_path))
