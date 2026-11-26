"""Select representative qualitative examples across evaluated OPRB models."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.aggregate_results import (
    MODEL_DISPLAY_NAMES,
    _raise_csv_field_limit,
    discover_model_dirs,
)

_CHAR_REPEAT_RE = re.compile(r"(.)\1{24,}")

ARCHETYPE_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "strong_success",
        "Case 1: Strong Zero-Shot Recognition Under Text Occlusion",
        "Both top VLM (Qwen2.5-VL-3B) and 2-stage OCR (docTR) recover occluded scientific text accurately.",
    ),
    (
        "vlm_vs_ocr_reading_order",
        "Case 2: VLM Natural Reading Order vs. 2-Stage OCR Line-Splitting",
        "docTR achieves high bag-of-words Token F1 yet suffers elevated CER/WER due to reading-order splitting, whereas Qwen2.5-VL-3B preserves reading order.",
    ),
    (
        "vlm_repetition_degeneration",
        "Case 3: Autoregressive Repetition Loop in Smaller VLMs",
        "Smaller VLMs (GOT-OCR-2.0 / InternVL3-1B) enter greedy-decoding repetition loops until max_new_tokens=2048, while Qwen2.5-VL-3B and docTR terminate cleanly.",
    ),
    (
        "nontext_docbank_mismatch",
        "Case 4: Non-Text Figure/Table Page & DocBank GT Placeholder Mismatch",
        "DocBank GT contains only a short caption plus ##LTFigure##/##LTLine## placeholders, while OCR/VLM models transcribe embedded diagram/table text, inflating CER/WER.",
    ),
)


def is_repetitive_tail(text: str, tail_chars: int = 300) -> bool:
    """Detect greedy-decoding repetition loops near the end of a prediction."""
    if not text:
        return False
    tail = text[-tail_chars:]
    if _CHAR_REPEAT_RE.search(tail):
        return True
    tokens = tail.split()
    return len(tokens) >= 10 and (len(set(tokens)) / len(tokens)) < 0.30


def has_docbank_placeholder(gt_text: str) -> bool:
    """Return True if DocBank layout placeholders (`##LT...##`) appear in GT."""
    return "##LT" in gt_text


def make_excerpt(text: str, max_chars: int = 320) -> str:
    """Format a compact single-line excerpt with visible newline markers."""
    if not text:
        return ""
    compact = re.sub(r"\s*\n+\s*", " ↵ ", text.strip())
    compact = re.sub(r"[ \t\r]+", " ", compact).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max(1, max_chars - 3)].rstrip() + "..."


def make_tail_excerpt(text: str, tail_chars: int = 180) -> str:
    """Format a compact tail excerpt to highlight trailing repetition loops."""
    if not text:
        return ""
    tail = text[-tail_chars:]
    compact = re.sub(r"\s*\n+\s*", " ↵ ", tail.strip())
    compact = re.sub(r"[ \t\r]+", " ", compact).strip()
    if len(text) > tail_chars:
        return "..." + compact
    return compact


def scan_lightweight_metrics(
    discovered_models: Sequence[tuple[str, Path]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[str]]:
    """Pass 1: stream per-image CSVs without keeping large GT/prediction strings in memory."""
    _raise_csv_field_limit()
    records: dict[tuple[str, str], dict[str, Any]] = {}
    model_slugs = [slug for slug, _ in discovered_models]

    for slug, model_dir in discovered_models:
        csv_path = model_dir / "per_image_results.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing per_image_results.csv for '{slug}': {csv_path}")

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") != "ok":
                    continue

                key = (row.get("category", ""), row.get("sample_id", ""))
                pred_text = row.get("prediction") or ""
                gt_text = row.get("ground_truth") or ""

                rec = records.get(key)
                if rec is None:
                    rec = {
                        "category": key[0],
                        "sample_id": key[1],
                        "occlusion_type": row.get("occlusion_type", "unknown"),
                        "occlusion_density": row.get("occlusion_density", "unknown"),
                        "gt_words": int(float(row["gt_words"])) if row.get("gt_words") else len(gt_text.split()),
                        "has_lt_placeholder": has_docbank_placeholder(gt_text),
                        "models": {},
                    }
                    records[key] = rec
                elif not rec["has_lt_placeholder"] and has_docbank_placeholder(gt_text):
                    rec["has_lt_placeholder"] = True

                gen_tok_raw = row.get("generated_tokens", "")
                rec["models"][slug] = {
                    "cer": float(row["cer"]),
                    "wer": float(row["wer"]),
                    "token_precision": float(row["token_precision"]),
                    "token_recall": float(row["token_recall"]),
                    "token_f1": float(row["token_f1"]),
                    "pred_words": int(float(row["pred_words"])) if row.get("pred_words") else len(pred_text.split()),
                    "generated_tokens": int(float(gen_tok_raw)) if gen_tok_raw not in ("", None) else None,
                    "possibly_truncated": str(row.get("possibly_truncated", "")).strip().lower() == "true",
                    "repetitive_tail": is_repetitive_tail(pred_text),
                    "empty_pred": not pred_text.strip(),
                }

    return records, model_slugs


def fetch_full_texts(
    discovered_models: Sequence[tuple[str, Path]],
    target_keys: set[tuple[str, str]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Pass 2: extract GT and model predictions only for the selected qualitative keys."""
    if not target_keys:
        return {}

    _raise_csv_field_limit()
    texts: dict[tuple[str, str], dict[str, Any]] = {
        key: {"ground_truth": "", "predictions": {}} for key in target_keys
    }

    for slug, model_dir in discovered_models:
        csv_path = model_dir / "per_image_results.csv"
        remaining = set(target_keys)
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row.get("category", ""), row.get("sample_id", ""))
                if key not in remaining:
                    continue
                if not texts[key]["ground_truth"]:
                    texts[key]["ground_truth"] = row.get("ground_truth") or ""
                texts[key]["predictions"][slug] = row.get("prediction") or ""
                remaining.remove(key)
                if not remaining:
                    break

    return texts


def _pick_candidates(
    records: Sequence[dict[str, Any]],
    score_fn: Callable[[dict[str, Any]], float | None],
    used_primary: set[tuple[str, str]],
    top_k: int,
) -> list[tuple[float, dict[str, Any]]]:
    scored: list[tuple[float, dict[str, Any]]] = []
    for rec in records:
        score = score_fn(rec)
        if score is not None:
            scored.append((score, rec))
    scored.sort(key=lambda item: (-item[0], item[1]["category"], item[1]["sample_id"]))

    if not scored:
        return []

    # Ensure primary (#1) showcase sample is distinct across archetypes when possible.
    primary_idx = next(
        (
            idx
            for idx, (_, rec) in enumerate(scored)
            if (rec["category"], rec["sample_id"]) not in used_primary
        ),
        0,
    )
    chosen = [scored[primary_idx]]
    primary_key = (chosen[0][1]["category"], chosen[0][1]["sample_id"])
    used_primary.add(primary_key)

    for idx, item in enumerate(scored):
        if len(chosen) >= top_k:
            break
        if idx == primary_idx:
            continue
        chosen.append(item)
    return chosen


def _score_strong_success(rec: dict[str, Any], model_slugs: Sequence[str]) -> float | None:
    if rec["category"] != "text" or rec["has_lt_placeholder"]:
        return None
    if not (120 <= rec["gt_words"] <= 600):
        return None

    m = rec["models"]
    if "qwen25_vl_3b" in m and "doctr" in m:
        qw, dr = m["qwen25_vl_3b"], m["doctr"]
        if qw["possibly_truncated"] or dr["possibly_truncated"]:
            return None
        if qw["token_f1"] < 0.85 or dr["token_f1"] < 0.80 or qw["wer"] > 0.25:
            return None
        bonus = 0.05 if rec["occlusion_type"] in {"Through_Stamp", "Black_Ink", "White_Burnt"} else 0.0
        return qw["token_f1"] + dr["token_f1"] - qw["wer"] - 0.5 * dr["wer"] + bonus

    if any(m[s]["possibly_truncated"] for s in model_slugs):
        return None
    mean_f1 = sum(m[s]["token_f1"] for s in model_slugs) / len(model_slugs)
    mean_wer = sum(m[s]["wer"] for s in model_slugs) / len(model_slugs)
    return mean_f1 - mean_wer


def _score_reading_order(rec: dict[str, Any], model_slugs: Sequence[str]) -> float | None:
    if rec["category"] != "text" or rec["has_lt_placeholder"]:
        return None
    if not (150 <= rec["gt_words"] <= 700):
        return None

    m = rec["models"]
    if "doctr" in m and "qwen25_vl_3b" in m:
        dr, qw = m["doctr"], m["qwen25_vl_3b"]
        if qw["possibly_truncated"]:
            return None
        if dr["token_f1"] < 0.80 or dr["wer"] < 0.45 or qw["token_f1"] < 0.80:
            return None
        wer_gap = dr["wer"] - qw["wer"]
        if wer_gap < 0.25:
            return None
        return wer_gap + dr["token_f1"] + qw["token_f1"]

    ocr_slugs = [s for s in model_slugs if s in {"doctr", "easyocr", "paddleocr"}]
    vlm_slugs = [s for s in model_slugs if s not in ocr_slugs]
    if not ocr_slugs or not vlm_slugs:
        return None
    best_ocr = max((m[s] for s in ocr_slugs), key=lambda x: x["token_f1"])
    best_vlm = min((m[s] for s in vlm_slugs if not m[s]["possibly_truncated"]), key=lambda x: x["wer"], default=None)
    if best_vlm is None or best_ocr["token_f1"] < 0.70:
        return None
    gap = best_ocr["wer"] - best_vlm["wer"]
    return (gap + best_ocr["token_f1"] + best_vlm["token_f1"]) if gap > 0.15 else None


def _score_repetition_degeneration(rec: dict[str, Any], model_slugs: Sequence[str]) -> float | None:
    if rec["category"] != "text" or rec["has_lt_placeholder"]:
        return None
    if not (150 <= rec["gt_words"] <= 650):
        return None

    m = rec["models"]
    small_vlms = [s for s in ("got_ocr2", "internvl3_1b") if s in m]
    if not small_vlms:
        small_vlms = [s for s in model_slugs if m[s]["possibly_truncated"] and m[s]["repetitive_tail"]]
    if not small_vlms:
        return None

    rep_trunc = [
        s
        for s in small_vlms
        if m[s]["possibly_truncated"] and m[s]["repetitive_tail"] and m[s]["wer"] >= 1.1
    ]
    if not rep_trunc:
        return None

    qwen_f1 = 0.0
    if "qwen25_vl_3b" in m:
        qw = m["qwen25_vl_3b"]
        if qw["possibly_truncated"] or qw["token_f1"] < 0.70 or qw["wer"] > 0.50:
            return None
        qwen_f1 = qw["token_f1"]

    doctr_f1 = 0.0
    if "doctr" in m:
        dr = m["doctr"]
        if dr["possibly_truncated"] or dr["token_f1"] < 0.70 or dr["wer"] > 0.50:
            return None
        doctr_f1 = dr["token_f1"]

    max_small_wer = max(m[s]["wer"] for s in rep_trunc)
    return 2.0 * len(rep_trunc) + min(max_small_wer, 3.0) + qwen_f1 + doctr_f1


def _score_nontext_docbank(rec: dict[str, Any], model_slugs: Sequence[str]) -> float | None:
    if rec["category"] != "nontext" or not rec["has_lt_placeholder"]:
        return None
    if not (10 <= rec["gt_words"] <= 80):
        return None

    m = rec["models"]
    check_slugs = [s for s in ("doctr", "qwen25_vl_3b") if s in m]
    if not check_slugs:
        check_slugs = list(model_slugs)

    for s in check_slugs:
        entry = m[s]
        if entry["possibly_truncated"]:
            return None
        if entry["pred_words"] < 3 * rec["gt_words"]:
            return None
        if entry["cer"] < 1.5 or entry["wer"] < 1.5:
            return None

    cer_sum = sum(min(m[s]["cer"], 10.0) for s in check_slugs)
    f1_sum = sum(m[s]["token_f1"] for s in check_slugs)
    return cer_sum + f1_sum


def select_qualitative_cases(
    records: dict[tuple[str, str], dict[str, Any]],
    model_slugs: Sequence[str],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Select ranked qualitative examples for all 4 error/success archetypes."""
    expected_set = set(model_slugs)
    complete_records = [
        rec for rec in records.values() if expected_set.issubset(rec["models"].keys())
    ]

    scorers: dict[str, Callable[[dict[str, Any]], float | None]] = {
        "strong_success": lambda r: _score_strong_success(r, model_slugs),
        "vlm_vs_ocr_reading_order": lambda r: _score_reading_order(r, model_slugs),
        "vlm_repetition_degeneration": lambda r: _score_repetition_degeneration(r, model_slugs),
        "nontext_docbank_mismatch": lambda r: _score_nontext_docbank(r, model_slugs),
    }

    used_primary: set[tuple[str, str]] = set()
    selected_groups: list[dict[str, Any]] = []
    for key, title, description in ARCHETYPE_SPECS:
        picks = _pick_candidates(complete_records, scorers[key], used_primary, top_k=top_k)
        selected_groups.append(
            {
                "archetype": key,
                "title": title,
                "description": description,
                "candidates": [
                    {"rank": idx + 1, "score": round(score, 4), **rec}
                    for idx, (score, rec) in enumerate(picks)
                ],
            }
        )
    return selected_groups


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|")


def render_qualitative_markdown(payload: dict[str, Any]) -> str:
    """Render selected qualitative cases and excerpts as clean Markdown."""
    model_slugs: list[str] = payload["models"]
    lines: list[str] = [
        "# OPRB Qualitative Case Studies",
        "",
        "Representative test examples selected automatically across all evaluated models.",
        "",
        "## Overview of Primary Showcase Cases",
        "",
        "| Case | Category | Occlusion | Sample ID | Key Takeaway |",
        "| :--- | :---: | :--- | :--- | :--- |",
    ]

    for group in payload["cases"]:
        if not group["candidates"]:
            continue
        top = group["candidates"][0]
        occ = f"{top['occlusion_type']} ({top['occlusion_density']})"
        lines.append(
            f"| {group['title']} | `{top['category']}` | `{occ}` | "
            f"`{_escape_md_cell(top['sample_id'])}` | {group['description']} |"
        )
    lines.append("")

    for group in payload["cases"]:
        lines.append(f"## {group['title']}")
        lines.append("")
        lines.append(group["description"])
        lines.append("")

        if not group["candidates"]:
            lines.append("_No matching candidate found under current thresholds._")
            lines.append("")
            continue

        top = group["candidates"][0]
        lines.append(
            f"- **Primary Sample:** `{top['category']}/{top['sample_id']}` "
            f"| **Occlusion:** `{top['occlusion_type']}` (`{top['occlusion_density']}`) "
            f"| **GT Words:** `{top['gt_words']}` | **DocBank Placeholder:** `{top['has_lt_placeholder']}`"
        )
        lines.append("")

        lines.append("| Model | CER ↓ | WER ↓ | Prec ↑ | Rec ↑ | Token F1 ↑ | Pred Words | Gen Tokens | Truncated | Repetitive Tail |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
        for slug in model_slugs:
            m = top["models"][slug]
            name = MODEL_DISPLAY_NAMES.get(slug, slug)
            gen_tok = str(m["generated_tokens"]) if m["generated_tokens"] is not None else "-"
            trunc_str = "Yes" if m["possibly_truncated"] else "No"
            rep_str = "Yes" if m["repetitive_tail"] else "No"
            lines.append(
                f"| {name} | {m['cer']:.4f} | {m['wer']:.4f} | {m['token_precision']:.4f} | "
                f"{m['token_recall']:.4f} | {m['token_f1']:.4f} | {m['pred_words']} | "
                f"{gen_tok} | {trunc_str} | {rep_str} |"
            )
        lines.append("")

        lines.append("**Ground Truth Excerpt:**")
        lines.append(f"> {top['gt_head_excerpt']}")
        lines.append("")

        lines.append("**Model Prediction Excerpts:**")
        for slug in model_slugs:
            name = MODEL_DISPLAY_NAMES.get(slug, slug)
            m = top["models"][slug]
            head = top["prediction_excerpts"][slug]["head"] or "_(empty)_"
            lines.append(f"- **{name}:** `{head}`")
            if m["possibly_truncated"] or m["repetitive_tail"]:
                tail = top["prediction_excerpts"][slug]["tail"]
                lines.append(f"  - *Tail:* `{tail}`")
        lines.append("")

        if len(group["candidates"]) > 1:
            runners = ", ".join(
                f"`{c['category']}/{c['sample_id']}` (score={c['score']:.3f})"
                for c in group["candidates"][1:]
            )
            lines.append(f"- **Runner-up candidates:** {runners}")
            lines.append("")

    return "\n".join(lines)


def find_qualitative_cases(
    results_dir: Path = Path("results"),
    output_dir: Path | None = None,
    models: Sequence[str] | None = None,
    top_k: int = 3,
    excerpt_chars: int = 320,
) -> dict[str, Any]:
    """Select qualitative cases from `results_dir` and write JSON + Markdown summaries."""
    out_dir = output_dir or (results_dir / "comparison")
    out_dir.mkdir(parents=True, exist_ok=True)

    discovered = discover_model_dirs(results_dir, models=models)
    records, model_slugs = scan_lightweight_metrics(discovered)
    selected_groups = select_qualitative_cases(records, model_slugs, top_k=top_k)

    target_keys = {
        (cand["category"], cand["sample_id"])
        for group in selected_groups
        for cand in group["candidates"]
    }
    full_texts = fetch_full_texts(discovered, target_keys)

    for group in selected_groups:
        for cand in group["candidates"]:
            key = (cand["category"], cand["sample_id"])
            text_bundle = full_texts.get(key, {"ground_truth": "", "predictions": {}})
            gt_full = text_bundle["ground_truth"]
            cand["gt_head_excerpt"] = make_excerpt(gt_full, max_chars=excerpt_chars)
            cand["prediction_excerpts"] = {}
            for slug in model_slugs:
                pred_full = text_bundle["predictions"].get(slug, "")
                cand["prediction_excerpts"][slug] = {
                    "head": make_excerpt(pred_full, max_chars=excerpt_chars),
                    "tail": make_tail_excerpt(pred_full, tail_chars=180),
                }

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "results_dir": str(results_dir),
        "models": model_slugs,
        "top_k": top_k,
        "cases": selected_groups,
    }

    (out_dir / "qualitative_cases.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "qualitative_cases.md").write_text(
        render_qualitative_markdown(payload),
        encoding="utf-8",
    )
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find representative qualitative OCR/VLM examples from OPRB per-image results."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--excerpt-chars", type=int, default=320)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = find_qualitative_cases(
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        models=args.models,
        top_k=args.top_k,
        excerpt_chars=args.excerpt_chars,
    )
    out_dir = args.output_dir or (args.results_dir / "comparison")
    print(f"Selected qualitative cases across {len(payload['models'])} models -> {out_dir}")
    for group in payload["cases"]:
        if group["candidates"]:
            top = group["candidates"][0]
            print(f"  - {group['archetype']}: {top['category']}/{top['sample_id']} (score={top['score']})")
        else:
            print(f"  - {group['archetype']}: NONE")


if __name__ == "__main__":
    main()
