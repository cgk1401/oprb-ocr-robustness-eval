"""Generate publication-ready 300 DPI charts from `results/comparison/` CSV tables."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, ScalarFormatter

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

COLOR_TEXT = "#2B6CB0"
COLOR_NONTEXT = "#DD6B20"
GROUP_COLORS: dict[str, str] = {
    "VLM": "#2B6CB0",
    "OCR": "#2F855A",
}

MODEL_STYLES: dict[str, tuple[str, str]] = {
    "qwen25_vl_3b": ("#2B6CB0", "o"),
    "internvl3_1b": ("#805AD5", "s"),
    "got_ocr2": ("#DD6B20", "^"),
    "doctr": ("#2F855A", "D"),
    "easyocr": ("#C53030", "v"),
    "paddleocr": ("#319795", "P"),
}

SHORT_DISPLAY_NAMES: dict[str, str] = {
    "qwen25_vl_3b": "Qwen2.5-\nVL-3B",
    "internvl3_1b": "InternVL3-\n1B",
    "got_ocr2": "GOT-OCR-\n2.0",
    "doctr": "docTR",
    "easyocr": "EasyOCR",
    "paddleocr": "PaddleOCR",
}

OCCLUSION_TYPE_ORDER: tuple[str, ...] = (
    "Black_Ink",
    "Sim",
    "Through_Dust",
    "Through_Stamp",
    "White_Burnt",
    "White_Whitener",
)

OCCLUSION_LABELS: dict[str, str] = {
    "Black_Ink": "Black\nInk",
    "Sim": "Sim",
    "Through_Dust": "Through\nDust",
    "Through_Stamp": "Through\nStamp",
    "White_Burnt": "White\nBurnt",
    "White_Whitener": "White\nWhitener",
}

DENSITY_ORDER: tuple[str, ...] = ("0p5pct", "1p0pct", "2p0pct")
DENSITY_LABELS: dict[str, str] = {
    "0p5pct": "0.5%",
    "1p0pct": "1.0%",
    "2p0pct": "2.0%",
}


def configure_matplotlib_style() -> None:
    """Configure clean publication defaults for Matplotlib figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_comparison_csv(path: Path) -> list[dict[str, str]]:
    """Read a comparison CSV file into a list of string dicts."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing comparison CSV '{path}'. Run `python scripts/aggregate_results.py` first."
        )
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(val: str | None) -> float:
    if val is None or val == "":
        return float("nan")
    return float(val)


def _format_params_label(params_millions: float) -> str:
    if math.isnan(params_millions):
        return "?"
    if params_millions >= 1000.0:
        return f"{params_millions / 1000.0:.2f}B"
    return f"{params_millions:.1f}M"


def _save_figure(
    fig: Any,
    out_dir: Path,
    stem: str,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        ext = fmt.lstrip(".").lower()
        target = out_dir / f"{stem}.{ext}"
        fig.savefig(
            target,
            dpi=dpi if ext != "pdf" else None,
            bbox_inches="tight",
            pad_inches=0.08,
        )
        saved.append(target)
    plt.close(fig)
    return saved


def plot_text_vs_nontext(
    tvn_rows: Sequence[dict[str, str]],
    out_dir: Path,
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
) -> list[Path]:
    """Plot Figure 1: grouped bar comparison of Text-Region vs. Non-Text-Region occlusions."""
    configure_matplotlib_style()

    slugs = [r["model_slug"] for r in tvn_rows]
    x_labels = [SHORT_DISPLAY_NAMES.get(s, r["display_name"]) for s, r in zip(slugs, tvn_rows)]
    x = np.arange(len(tvn_rows))
    width = 0.36

    text_f1 = [_to_float(r["text_mean_token_f1"]) for r in tvn_rows]
    nontext_f1 = [_to_float(r["nontext_mean_token_f1"]) for r in tvn_rows]
    text_wer = [_to_float(r["text_mean_wer"]) for r in tvn_rows]
    nontext_wer = [_to_float(r["nontext_mean_wer"]) for r in tvn_rows]

    fig, (ax_f1, ax_wer) = plt.subplots(1, 2, figsize=(10.6, 4.3))
    fig.subplots_adjust(wspace=0.24, top=0.82)

    # Panel (a): Token F1
    b1 = ax_f1.bar(x - width / 2, text_f1, width, color=COLOR_TEXT, edgecolor="white", label="Text-Region (6,000 pages)")
    b2 = ax_f1.bar(x + width / 2, nontext_f1, width, color=COLOR_NONTEXT, edgecolor="white", label="Non-Text-Region (3,000 pages)")
    ax_f1.set_title("(a) Token F1", pad=8)
    ax_f1.set_ylabel("Mean Token F1")
    ax_f1.set_xticks(x)
    ax_f1.set_xticklabels(x_labels)
    ax_f1.set_ylim(0.0, 0.86)
    ax_f1.xaxis.grid(False)

    # Panel (b): WER
    b3 = ax_wer.bar(x - width / 2, text_wer, width, color=COLOR_TEXT, edgecolor="white")
    b4 = ax_wer.bar(x + width / 2, nontext_wer, width, color=COLOR_NONTEXT, edgecolor="white")
    ax_wer.set_title("(b) Word Error Rate", pad=8)
    ax_wer.set_ylabel("Mean WER")
    ax_wer.set_xticks(x)
    ax_wer.set_xticklabels(x_labels)
    max_wer = max(text_wer + nontext_wer) if (text_wer or nontext_wer) else 1.0
    ax_wer.set_ylim(0.0, max_wer * 1.16)
    ax_wer.xaxis.grid(False)

    for bars, ax in ((b1, ax_f1), (b2, ax_f1), (b3, ax_wer), (b4, ax_wer)):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#1A202C",
            )

    handles, labels = ax_f1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=False,
    )

    return _save_figure(fig, out_dir, "fig1_text_vs_nontext", formats, dpi)


def plot_robustness(
    type_rows: Sequence[dict[str, str]],
    density_rows: Sequence[dict[str, str]],
    overall_rows: Sequence[dict[str, str]],
    out_dir: Path,
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
) -> list[Path]:
    """Plot Figure 2: Occlusion-type Token F1 heatmap and text-region density degradation curves."""
    configure_matplotlib_style()

    slugs = [r["model_slug"] for r in overall_rows]
    display_names = [r["display_name"] for r in overall_rows]

    type_lookup = {
        (r["model_slug"], r["category"], r["occlusion_type"]): _to_float(r["mean_token_f1"])
        for r in type_rows
    }
    present_types = [
        ot for ot in OCCLUSION_TYPE_ORDER if any((s, "overall", ot) in type_lookup for s in slugs)
    ]
    matrix = np.array(
        [
            [type_lookup.get((s, "overall", ot), float("nan")) for ot in present_types]
            for s in slugs
        ],
        dtype=float,
    )

    fig, (ax_hm, ax_dens) = plt.subplots(
        1,
        2,
        figsize=(11.6, 4.5),
        gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.30},
    )

    # Panel (a): Heatmap
    valid_vals = matrix[~np.isnan(matrix)]
    vmin = float(np.min(valid_vals)) * 0.92 if valid_vals.size else 0.0
    vmax = float(np.max(valid_vals)) * 1.04 if valid_vals.size else 1.0
    im = ax_hm.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
    ax_hm.grid(False)
    ax_hm.spines["top"].set_visible(True)
    ax_hm.spines["right"].set_visible(True)
    ax_hm.set_title("(a) Overall Token F1 by Occlusion Type", pad=10)
    ax_hm.set_xticks(np.arange(len(present_types)))
    ax_hm.set_xticklabels([OCCLUSION_LABELS.get(ot, ot) for ot in present_types])
    ax_hm.set_yticks(np.arange(len(display_names)))
    ax_hm.set_yticklabels(display_names)

    col_best = np.nanmax(matrix, axis=0)
    span = max(vmax - vmin, 1e-6)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            val = matrix[row_idx, col_idx]
            if math.isnan(val):
                continue
            norm_val = (val - vmin) / span
            txt_color = "white" if norm_val > 0.58 else "#1A202C"
            is_best = abs(val - col_best[col_idx]) <= 1e-6
            ax_hm.text(
                col_idx,
                row_idx,
                f"{val:.3f}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.2,
                fontweight="bold" if is_best else "normal",
            )

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.03)
    cbar.set_label("Mean Token F1", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    # Panel (b): Text-region density curves
    dens_lookup = {
        (r["model_slug"], r["category"], r["occlusion_density"]): _to_float(r["mean_token_f1"])
        for r in density_rows
    }
    x_vals = np.arange(len(DENSITY_ORDER))
    all_y: list[float] = []
    for s, name in zip(slugs, display_names):
        y_vals = [dens_lookup.get((s, "text", d), float("nan")) for d in DENSITY_ORDER]
        all_y.extend(v for v in y_vals if not math.isnan(v))
        color, marker = MODEL_STYLES.get(s, ("#4A5568", "o"))
        ax_dens.plot(
            x_vals,
            y_vals,
            marker=marker,
            color=color,
            linewidth=2.0,
            markersize=6.2,
            label=name,
        )

    ax_dens.set_title("(b) Text-Region Token F1 vs. Density", pad=10)
    ax_dens.set_xlabel("Occlusion Density")
    ax_dens.set_ylabel("Mean Token F1")
    ax_dens.set_xticks(x_vals)
    ax_dens.set_xticklabels([DENSITY_LABELS[d] for d in DENSITY_ORDER])
    ax_dens.set_xlim(-0.2, len(DENSITY_ORDER) - 0.8)
    if all_y:
        y_lo = max(0.0, min(all_y) - 0.05)
        y_hi = min(1.0, max(all_y) + 0.05)
        ax_dens.set_ylim(y_lo, y_hi)

    ax_dens.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.17),
        ncol=3,
        frameon=False,
        fontsize=8.2,
        columnspacing=1.0,
        handlelength=1.8,
    )

    return _save_figure(fig, out_dir, "fig2_robustness", formats, dpi)


def _bubble_area(params_millions: float) -> float:
    return 80.0 + 18.0 * math.sqrt(max(params_millions, 1.0))


def _pareto_wer_frontier(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return latency-sorted non-dominated `(latency, wer)` points (lower latency & lower WER)."""
    ordered = sorted(points, key=lambda p: p[0])
    frontier: list[tuple[float, float]] = []
    best_wer = float("inf")
    for lat, wer in ordered:
        if wer < best_wer:
            frontier.append((lat, wer))
            best_wer = wer
    return frontier


def plot_efficiency_tradeoff(
    overall_rows: Sequence[dict[str, str]],
    out_dir: Path,
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
) -> list[Path]:
    """Plot Figure 3: Bubble scatter trade-off between latency, model size, and accuracy."""
    configure_matplotlib_style()

    fig, (ax_f1, ax_wer) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    fig.subplots_adjust(wspace=0.23, top=0.84, bottom=0.20)

    offsets_f1: dict[str, tuple[tuple[int, int], str, str]] = {
        "doctr": ((11, 9), "left", "bottom"),
        "easyocr": ((11, 3), "left", "center"),
        "got_ocr2": ((0, -21), "center", "top"),
        "internvl3_1b": ((16, -15), "left", "top"),
        "qwen25_vl_3b": ((-28, 0), "right", "center"),
        "paddleocr": ((10, -10), "left", "top"),
    }
    offsets_wer: dict[str, tuple[tuple[int, int], str, str]] = {
        "doctr": ((11, -13), "left", "top"),
        "easyocr": ((11, 6), "left", "bottom"),
        "got_ocr2": ((17, -2), "left", "center"),
        "internvl3_1b": ((17, 12), "left", "bottom"),
        "qwen25_vl_3b": ((-22, 22), "right", "bottom"),
        "paddleocr": ((10, 8), "left", "bottom"),
    }

    lats: list[float] = []
    f1s: list[float] = []
    wers: list[float] = []

    for r in overall_rows:
        slug = r["model_slug"]
        name = r["display_name"]
        group = r["model_group"]
        lat = _to_float(r["mean_latency_sec"])
        f1 = _to_float(r["mean_token_f1"])
        wer = _to_float(r["mean_wer"])
        params_m = _to_float(r["params_millions"])

        lats.append(lat)
        f1s.append(f1)
        wers.append(wer)

        color = GROUP_COLORS.get(group, "#4A5568")
        area = _bubble_area(params_m)
        label_txt = f"{name}\n({_format_params_label(params_m)})"

        for ax, y_val, offset_map in (
            (ax_f1, f1, offsets_f1),
            (ax_wer, wer, offsets_wer),
        ):
            ax.scatter(
                lat,
                y_val,
                s=area,
                color=color,
                alpha=0.82,
                edgecolors="#1A202C",
                linewidths=1.0,
                zorder=4,
            )
            xytext, ha, va = offset_map.get(slug, ((10, 6), "left", "bottom"))
            ax.annotate(
                label_txt,
                xy=(lat, y_val),
                xytext=xytext,
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=7.8,
                color="#1A202C",
                zorder=5,
            )

    # Subtle Pareto frontier on WER vs Latency
    frontier = _pareto_wer_frontier(list(zip(lats, wers)))
    if len(frontier) >= 2:
        ax_wer.plot(
            [p[0] for p in frontier],
            [p[1] for p in frontier],
            linestyle="--",
            color="#718096",
            linewidth=1.3,
            zorder=2,
            label="Pareto Frontier (WER)",
        )

    min_lat = min(lats) if lats else 0.2
    max_lat = max(lats) if lats else 4.0
    x_lo = min(0.20, min_lat * 0.65)
    x_hi = max(5.8, max_lat * 1.65)
    ticks = [t for t in (0.25, 0.35, 0.5, 1.0, 2.0, 3.5, 5.0) if x_lo <= t <= x_hi]

    for ax, title, ylabel in (
        (ax_f1, "(a) Token F1 vs. Inference Time", "Mean Token F1"),
        (ax_wer, "(b) Word Error Rate vs. Inference Time", "Mean WER"),
    ):
        ax.set_xscale("log")
        ax.set_xlim(x_lo, x_hi)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title, pad=10)
        ax.set_xlabel("Avg. Amortized Latency (s / image, log scale)")
        ax.set_ylabel(ylabel)

    if f1s:
        ax_f1.set_ylim(max(0.0, min(f1s) - 0.10), min(1.0, max(f1s) + 0.11))
    if wers:
        ax_wer.set_ylim(max(0.0, min(wers) - 0.16), max(wers) + 0.18)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="VLM Group", markerfacecolor=GROUP_COLORS["VLM"], markeredgecolor="#1A202C", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="OCR Group", markerfacecolor=GROUP_COLORS["OCR"], markeredgecolor="#1A202C", markersize=8),
        Line2D([0], [0], linestyle="--", color="#718096", linewidth=1.3, label="Pareto Frontier (WER)"),
        Line2D([0], [0], marker="o", color="w", label="40M params", markerfacecolor="#CBD5E0", markeredgecolor="#4A5568", markersize=6.5),
        Line2D([0], [0], marker="o", color="w", label="560M params", markerfacecolor="#CBD5E0", markeredgecolor="#4A5568", markersize=10.5),
        Line2D([0], [0], marker="o", color="w", label="3.75B params", markerfacecolor="#CBD5E0", markeredgecolor="#4A5568", markersize=14.5),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=6,
        frameon=False,
        fontsize=8.0,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    return _save_figure(fig, out_dir, "fig3_efficiency_tradeoff", formats, dpi)


def generate_all_charts(
    comparison_dir: Path = Path("results/comparison"),
    output_dir: Path | None = None,
    dpi: int = 300,
    formats: Sequence[str] = ("png", "pdf"),
) -> list[Path]:
    """Generate all 3 comparison figures from aggregated CSVs."""
    out_dir = output_dir or (comparison_dir / "figures")
    overall_rows = load_comparison_csv(comparison_dir / "overall_comparison.csv")
    tvn_rows = load_comparison_csv(comparison_dir / "text_vs_nontext.csv")
    type_rows = load_comparison_csv(comparison_dir / "occlusion_type_comparison.csv")
    density_rows = load_comparison_csv(comparison_dir / "occlusion_density_comparison.csv")

    saved: list[Path] = []
    saved.extend(plot_text_vs_nontext(tvn_rows, out_dir, formats=formats, dpi=dpi))
    saved.extend(plot_robustness(type_rows, density_rows, overall_rows, out_dir, formats=formats, dpi=dpi))
    saved.extend(plot_efficiency_tradeoff(overall_rows, out_dir, formats=formats, dpi=dpi))
    return saved


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot publication-quality charts from results/comparison CSV files."
    )
    parser.add_argument("--comparison-dir", type=Path, default=Path("results/comparison"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        choices=["png", "pdf"],
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    saved = generate_all_charts(
        comparison_dir=args.comparison_dir,
        output_dir=args.output_dir,
        dpi=args.dpi,
        formats=args.formats,
    )
    print(f"Generated {len(saved)} figure files:")
    for path in saved:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
