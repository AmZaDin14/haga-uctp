#!/usr/bin/env python3
"""Generate publication-grade vector figures and verified summary tables for HAGA v3.

Reads stored JSON/Parquet run artifacts and final_stats reports across all 5
experimental stages (Stages A-E, 15,750 runs), computes exact derived metrics
(IQR, mean SCV component breakdowns, 500k convergence ribbons, Wilcoxon win counts),
writes ``results/paper-v3-summary/tables_data.json``, and renders 5 IEEE-sized
vector PDF + 300 DPI PNG figures into ``drafts/figures_v3/``.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import LogLocator, NullLocator, ScalarFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiment_store import ExperimentStore  # noqa: E402
from src.loader import parse_ctt  # noqa: E402
from src.validator import validate_solution  # noqa: E402

FIG_DIR = ROOT / "drafts" / "figures_v3"
SUMMARY_OUT = ROOT / "results" / "paper-v3-summary" / "tables_data.json"
CONVERGENCE_CACHE = ROOT / "results" / "paper-v3-summary" / "convergence_cache.json"
DUPLICATE_INSTANCE = "comp15"
FIG_WIDTH = 7.16  # IEEEtran double-column \textwidth = 516 pt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.0,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "text.color": "black",
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.linewidth": 0.65,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.grid": False,
    "legend.frameon": False,
    "legend.handlelength": 2.0,
    "legend.handletextpad": 0.45,
    "legend.columnspacing": 1.1,
    "lines.linewidth": 1.15,
    "lines.markersize": 4.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ARMS_STYLE: dict[str, dict[str, Any]] = {
    "Targeted_SA": {
        "color": "#0C5DA5",
        "bar_fill": "#0C5DA5",
        "ls": "-",
        "marker": "o",
        "filled": True,
        "label": "Targeted SA",
    },
    "Simulated_Annealing": {
        "color": "#1E8449",
        "bar_fill": "#EDF8F1",
        "ls": "--",
        "marker": "s",
        "filled": False,
        "label": "Standard SA",
    },
    "Pure_ELS": {
        "color": "#B2182B",
        "bar_fill": "#B2182B",
        "ls": "-.",
        "marker": "^",
        "filled": True,
        "label": "Pure ELS",
    },
    "GA_ELS": {
        "color": "#762A83",
        "bar_fill": "#B598CF",
        "ls": ":",
        "marker": "D",
        "filled": False,
        "label": "GA+ELS",
    },
    "HAGA": {
        "color": "#C86400",
        "bar_fill": "#FDEBD0",
        "ls": (0, (3, 1, 1, 1)),
        "marker": "v",
        "filled": True,
        "label": "HAGA",
    },
    "Canonical_GA": {
        "color": "#525252",
        "bar_fill": "#D9D9D9",
        "ls": "--",
        "marker": "x",
        "filled": True,
        "label": "Canonical GA",
    },
    "Discrete_PSO": {
        "color": "#8C8C8C",
        "bar_fill": "#F0F0F0",
        "ls": ":",
        "marker": "+",
        "filled": True,
        "label": "Discrete PSO",
    },
}


def arm_legend_handle(arm: str, label: str | None = None, ms: float = 4.2, lw: float = 1.15) -> Line2D:
    """Create a monochrome-safe legend handle matching an arm's line, marker, and fill."""
    st = ARMS_STYLE[arm]
    col = st["color"]
    mkr = st["marker"]
    mfc = col if (st["filled"] or mkr in ("x", "+")) else "white"
    mew = 0.45 if st["filled"] and mkr not in ("x", "+") else 0.9
    mec = "black" if (st["filled"] and mkr not in ("x", "+")) else col
    return Line2D(
        [0],
        [0],
        color=col,
        ls=st["ls"],
        lw=lw,
        marker=mkr,
        ms=ms,
        mfc=mfc,
        mec=mec,
        mew=mew,
        label=label or st["label"],
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    """Save figure as exact-width vector PDF and 300 DPI PNG without tight-bbox rescaling."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out_path, dpi=300)
        print(f"wrote {out_path}")
    plt.close(fig)

STAGE_SPECS = [
    {
        "key": "stage_a",
        "title": "Stage A: 50k Random-Start",
        "stats_json": ROOT / "results" / "main-v2-7arm-50k-analysis" / "stats_report.json",
        "run_globs": [
            str(ROOT / "results" / "main-v2-old5-50k" / "comp*" / "runs" / "*" / "*.json"),
            str(ROOT / "results" / "main-v2-new2-50k" / "comp*" / "runs" / "*" / "*.json"),
        ],
        "budget": 50_000,
        "init_mode": "random",
    },
    {
        "key": "stage_b",
        "title": "Stage B: 50k DSATUR Warm-Start",
        "stats_json": ROOT / "results" / "warmstart-dsatur-50k-analysis" / "stats_report.json",
        "run_globs": [
            str(ROOT / "results" / "warmstart-dsatur-50k" / "comp0[1-9]" / "runs" / "*" / "*.json"),
            str(ROOT / "results" / "warmstart-dsatur-50k" / "comp1[0-4]" / "runs" / "*" / "*.json"),
            str(ROOT / "results" / "warmstart-dsatur-50k-part2" / "comp*" / "runs" / "*" / "*.json"),
        ],
        "budget": 50_000,
        "init_mode": "dsatur",
    },
    {
        "key": "stage_d",
        "title": "Stage D: 200k Random-Start",
        "stats_json": ROOT / "results" / "scaling-rs-200k-analysis" / "stats_report.json",
        "run_globs": [
            str(ROOT / "results" / "scaling-rs-200k" / "comp*" / "runs" / "*" / "*.parquet"),
        ],
        "budget": 200_000,
        "init_mode": "random",
    },
    {
        "key": "stage_c",
        "title": "Stage C: 200k DSATUR Warm-Start",
        "stats_json": ROOT / "results" / "scaling-ws-200k-analysis" / "stats_report.json",
        "run_globs": [
            str(ROOT / "results" / "scaling-ws-200k" / "comp*" / "runs" / "*" / "*.json"),
        ],
        "budget": 200_000,
        "init_mode": "dsatur",
    },
    {
        "key": "stage_e",
        "title": "Stage E: 500k DSATUR Warm-Start",
        "stats_json": ROOT / "results" / "scaling-ws-500k-analysis" / "stats_report.json",
        "run_globs": [
            str(ROOT / "results" / "scaling-ws-500k" / "comp*" / "runs" / "*" / "*.parquet"),
        ],
        "budget": 500_000,
        "init_mode": "dsatur",
    },
]


def load_instances() -> dict[str, Any]:
    return {
        f"comp{i:02d}": parse_ctt(str(ROOT / "data" / "itc2007" / f"comp{i:02d}.ctt"))
        for i in range(1, 22)
    }


def collect_stage_runs(run_globs: list[str], instances: dict[str, Any]) -> dict[str, Any]:
    paths = sorted({Path(m).resolve() for g in run_globs for m in glob.glob(g)})
    by_arm_scv: dict[str, list[int]] = {}
    by_arm_comp: dict[str, dict[str, list[int]]] = {}
    seen: set[tuple[str, str, int]] = set()
    for p in paths:
        rec = ExperimentStore.read_run_metadata(p)
        s = rec["summary"]
        key = (s["instance"], s["algorithm"], int(s["seed"]))
        if key in seen:
            raise ValueError(f"Duplicate run key {key} in {p}")
        seen.add(key)
        arm = s["algorithm"]
        if arm not in by_arm_scv:
            by_arm_scv[arm] = []
            by_arm_comp[arm] = {
                "room_capacity": [],
                "min_working_days": [],
                "curriculum_compactness": [],
                "room_stability": [],
            }
        if s["feasible"]:
            aud = validate_solution(instances[s["instance"]], rec["best_chromosome"])
            assert aud["feasible"] and aud["scv"] == s["best_scv"]
            by_arm_scv[arm].append(int(aud["scv"]))
            for comp_k in by_arm_comp[arm]:
                by_arm_comp[arm][comp_k].append(int(aud["scv_breakdown"][comp_k]))

    quantiles: dict[str, dict[str, float]] = {}
    scv_breakdown: dict[str, dict[str, Any]] = {}
    for arm, scvs in by_arm_scv.items():
        if scvs:
            arr = np.asarray(scvs, dtype=float)
            q25, q50, q75 = np.percentile(arr, [25, 50, 75])
            mean_tot = float(np.mean(arr))
            quantiles[arm] = {
                "n_feasible": len(scvs),
                "mean": mean_tot,
                "q25": float(q25),
                "median": float(q50),
                "q75": float(q75),
                "iqr": float(q75 - q25),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            }
            comp_means: dict[str, float] = {}
            comp_medians: dict[str, float] = {}
            comp_shares: dict[str, float] = {}
            sum_total = float(np.sum(arr))
            for comp_k, vals in by_arm_comp[arm].items():
                carr = np.asarray(vals, dtype=float)
                comp_means[comp_k] = float(np.mean(carr))
                comp_medians[comp_k] = float(np.median(carr))
                comp_shares[comp_k] = float(100.0 * np.sum(carr) / sum_total) if sum_total > 0 else 0.0
            scv_breakdown[arm] = {
                "n_feasible": len(scvs),
                "mean_total": mean_tot,
                "median_total": float(q50),
                "mean": comp_means,
                "median": comp_medians,
                "share_pct": comp_shares,
            }
        else:
            quantiles[arm] = {"n_feasible": 0}
            scv_breakdown[arm] = {"n_feasible": 0}

    return {
        "total_runs_checked": len(seen),
        "quantiles": quantiles,
        "scv_breakdown": scv_breakdown,
    }


def load_full_record(path: Path) -> dict[str, Any]:
    if path.suffix == ".parquet":
        rec = ExperimentStore._read_parquet_record(path)
        assert rec is not None
        return rec
    return json.loads(path.read_text(encoding="utf-8"))


def compute_dsatur_init_stats() -> dict[str, Any]:
    paths = sorted(glob.glob(str(ROOT / "results" / "scaling-ws-500k" / "comp*" / "runs" / "Pure_ELS" / "*.parquet")))
    init_scvs, init_hcvs = [], []
    per_inst: dict[str, list[int]] = {}
    for p in paths:
        rec = load_full_record(Path(p))
        row0 = rec["history"][0]
        assert row0["evaluations"] == 50
        init_hcvs.append(int(row0["best_hcv"]))
        init_scvs.append(int(row0["best_scv"]))
        per_inst.setdefault(rec["instance"], []).append(int(row0["best_scv"]))
    arr = np.asarray(init_scvs, dtype=float)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "runs": len(init_scvs),
        "feasible": sum(1 for h in init_hcvs if h == 0),
        "evals": 50,
        "median": float(q50),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": int(min(init_scvs)),
        "max": int(max(init_scvs)),
        "per_instance_median": {k: float(np.median(v)) for k, v in sorted(per_inst.items())},
    }


def compute_convergence_curves(instance_name: str, eval_grid: np.ndarray) -> dict[str, dict[str, list[float]]]:
    arms = ["Targeted_SA", "Simulated_Annealing", "Pure_ELS", "GA_ELS"]
    out: dict[str, dict[str, list[float]]] = {}
    for arm in arms:
        paths = sorted((ROOT / "results" / "scaling-ws-500k" / instance_name / "runs" / arm).glob("*.parquet"))
        traces = []
        for p in paths:
            rec = load_full_record(p)
            hist = rec["history"]
            ev = np.asarray([row["evaluations"] for row in hist], dtype=float)
            assert all(row["best_hcv"] == 0 for row in hist), f"Unexpected HCV>0 in {p}"
            scv = np.asarray([row["best_scv"] for row in hist], dtype=float)
            idx = np.clip(np.searchsorted(ev, eval_grid, side="right") - 1, 0, len(scv) - 1)
            traces.append(scv[idx])
        mat = np.vstack(traces)
        q25, q50, q75 = np.percentile(mat, [25, 50, 75], axis=0)
        out[arm] = {
            "q25": q25.tolist(),
            "median": q50.tolist(),
            "q75": q75.tolist(),
        }
    return out


def compute_wilcoxon_win_counts(stats_payload: dict[str, Any]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for pair_key, rows in stats_payload.get("wilcoxon_pairs", {}).items():
        summary[pair_key] = {
            "n_instances": len(rows),
            "sig_a_wins": sum(1 for r in rows if r.get("p_holm", 1.0) <= 0.05 and r["median_diff"] < 0),
            "sig_b_wins": sum(1 for r in rows if r.get("p_holm", 1.0) <= 0.05 and r["median_diff"] > 0),
            "ties": sum(1 for r in rows if r.get("p_holm", 1.0) > 0.05),
        }
    return summary


def find_maximal_cliques(ordered: list[tuple[str, float]], cd: float) -> list[tuple[int, int]]:
    n = len(ordered)
    raw = []
    for i in range(n):
        j = i
        while j + 1 < n and (ordered[j + 1][1] - ordered[i][1]) <= cd + 1e-12:
            j += 1
        if j > i:
            raw.append((i, j))
    # Keep only intervals not strictly contained in another interval
    maximal = []
    for i, j in raw:
        if not any(i2 <= i and j <= j2 and (i2 != i or j2 != j) for i2, j2 in raw):
            maximal.append((i, j))
    return maximal


def assign_clique_levels(cliques: list[tuple[int, int]], ranks_vals: list[float]) -> list[tuple[int, int, int]]:
    """Pack non-overlapping clique bars onto minimal vertical levels."""
    placed: list[tuple[int, int, int]] = []
    level_ends: list[float] = []
    for i, j in cliques:
        x_start = ranks_vals[i]
        x_end = ranks_vals[j]
        assigned = -1
        for lvl, last_end in enumerate(level_ends):
            if x_start > last_end + 0.08:
                assigned = lvl
                level_ends[lvl] = x_end
                break
        if assigned < 0:
            assigned = len(level_ends)
            level_ends.append(x_end)
        placed.append((i, j, assigned))
    return placed


def plot_fig1_nemenyi_cd_grid(stages_stats: dict[str, dict[str, Any]]) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(FIG_WIDTH, 6.75))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.015, hspace=0.34)
    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)"]

    for ax, spec, plabel in zip(axes, STAGE_SPECS, panel_labels):
        st = stages_stats[spec["key"]]
        ranks: dict[str, float] = st["mean_ranks"]
        cd: float = float(st["nemenyi_cd_05"])
        k: int = int(st["friedman"]["k"])
        n: int = int(st["friedman"]["n"])
        chi2: float = float(st["friedman"]["chi2"])
        w_val: float = float(st["kendall_w"])
        ordered = sorted(ranks.items(), key=lambda item: item[1])

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.02, 1.14)
        ax.axis("off")

        x_lo, x_hi = 0.255, 0.745

        def rx(rank_val: float) -> float:
            return x_lo + (x_hi - x_lo) * (rank_val - 1.0) / (k - 1.0)

        # Split panel header cleanly: bold panel letter + title left, summary stats right
        ax.text(
            0.0,
            1.12,
            f"$\\mathbf{{{plabel}}}$ {spec['title']}",
            ha="left",
            va="top",
            fontsize=8.0,
            color="black",
        )
        ax.text(
            1.0,
            1.12,
            f"$k={k},\\; N={n},\\; \\chi^2={chi2:.1f},\\; W={w_val:.3f}$",
            ha="right",
            va="top",
            fontsize=7.2,
            color="black",
        )

        # CD scale bar on top-left over rank axis
        cd_span = (x_hi - x_lo) * cd / (k - 1.0)
        bar_y = 0.88
        ax.add_line(Line2D([x_lo, x_lo + cd_span], [bar_y, bar_y], color="black", lw=0.85))
        for xtick in (x_lo, x_lo + cd_span):
            ax.add_line(Line2D([xtick, xtick], [bar_y - 0.025, bar_y + 0.025], color="black", lw=0.85))
        ax.text(
            x_lo + cd_span + 0.015,
            bar_y,
            f"CD = {cd:.3f}",
            ha="left",
            va="center",
            fontsize=7.2,
            color="black",
        )

        # Axis line & ticks
        axis_y = 0.65
        ax.add_line(Line2D([x_lo, x_hi], [axis_y, axis_y], color="black", lw=0.85, zorder=2))
        for t in range(1, k + 1):
            xt = rx(float(t))
            ax.add_line(Line2D([xt, xt], [axis_y, axis_y + 0.036], color="black", lw=0.75, zorder=2))
            ax.text(xt, axis_y + 0.048, str(t), ha="center", va="bottom", fontsize=7.2, color="black")
        ax.text(x_lo - 0.018, axis_y + 0.048, "\u2190 better", ha="right", va="bottom", fontsize=6.8, color="black")

        # Clique bars directly below axis
        cliques = find_maximal_cliques(ordered, cd)
        placed = assign_clique_levels(cliques, [r for _, r in ordered])
        n_levels = max((lvl for _, _, lvl in placed), default=-1) + 1
        clique_step = 0.062
        for i_c, j_c, lvl in placed:
            yc = axis_y - 0.06 - lvl * clique_step
            x1 = rx(ordered[i_c][1]) - 0.007
            x2 = rx(ordered[j_c][1]) + 0.007
            ax.add_line(Line2D([x1, x2], [yc, yc], color="black", lw=2.2, solid_capstyle="butt", zorder=4))

        # Split algorithms left vs right with pure-black elbow connectors and labels
        split = (k + 1) // 2
        left_items = ordered[:split]
        right_items = list(reversed(ordered[split:]))
        y_top_elbow = axis_y - 0.06 - max(n_levels, 1) * clique_step - 0.06
        max_rows = max(len(left_items), len(right_items))
        row_step = min(0.105, max(0.072, (y_top_elbow - 0.02) / max(max_rows - 1, 1)))

        for side_items, is_left in ((left_items, True), (right_items, False)):
            x_end = (x_lo - 0.022) if is_left else (x_hi + 0.022)
            x_txt = (x_lo - 0.030) if is_left else (x_hi + 0.030)
            ha = "right" if is_left else "left"
            for row_idx, (name, rank_val) in enumerate(side_items):
                xr = rx(rank_val)
                yl = y_top_elbow - row_idx * row_step
                st_arm = ARMS_STYLE[name]
                col = st_arm["color"]
                label = st_arm["label"]
                mfc = col if st_arm["filled"] else "white"
                ax.plot([xr, xr, x_end], [axis_y, yl, yl], color="#222222", lw=0.75, zorder=3)
                ax.plot(xr, axis_y, "o", ms=3.2, mfc=mfc, mec=col, mew=0.85, zorder=5)
                txt = f"{label} ({rank_val:.3f})" if is_left else f"({rank_val:.3f}) {label}"
                ax.text(
                    x_txt,
                    yl,
                    txt,
                    ha=ha,
                    va="center",
                    fontsize=7.4,
                    fontweight="bold" if (is_left and row_idx == 0) else "normal",
                    color="black",
                )

    save_figure(fig, "fig1_nemenyi_cd_grid")


def plot_fig2_reliability_quality_frontier(
    stages_stats: dict[str, dict[str, Any]],
    stage_metrics: dict[str, dict[str, Any]],
    dsatur_init: dict[str, Any],
) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 3.05))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.81, bottom=0.155, wspace=0.24)

    # Panel (a): Random-Start 50k -> 200k Frontier
    st_a = {r["algorithm"]: r for r in stages_stats["stage_a"]["feasibility"]}
    st_d = {r["algorithm"]: r for r in stages_stats["stage_d"]["feasibility"]}

    for arm in ["Targeted_SA", "Simulated_Annealing", "Pure_ELS", "GA_ELS"]:
        col = ARMS_STYLE[arm]["color"]
        mkr = ARMS_STYLE[arm]["marker"]
        x50, y50 = 100.0 * st_a[arm]["rate"], st_a[arm]["feasible_scv_median_pooled"]
        x200, y200 = 100.0 * st_d[arm]["rate"], st_d[arm]["feasible_scv_median_pooled"]
        lo50, hi50 = 100.0 * st_a[arm]["ci_low"], 100.0 * st_a[arm]["ci_high"]
        lo200, hi200 = 100.0 * st_d[arm]["ci_low"], 100.0 * st_d[arm]["ci_high"]

        ax_l.errorbar(x50, y50, xerr=[[x50 - lo50], [hi50 - x50]], fmt="none", ecolor=col, alpha=0.55, elinewidth=0.7, capsize=1.8)
        ax_l.errorbar(x200, y200, xerr=[[x200 - lo200], [hi200 - x200]], fmt="none", ecolor=col, alpha=0.75, elinewidth=0.75, capsize=1.8)
        ax_l.plot(x50, y50, marker=mkr, ms=4.8, mfc="white", mec=col, mew=1.0, zorder=4)
        ax_l.plot(x200, y200, marker=mkr, ms=5.2, mfc=col, mec="black", mew=0.45, zorder=5)
        ax_l.annotate(
            "",
            xy=(x200, y200),
            xytext=(x50, y50),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.20", color=col, lw=0.95, shrinkA=4.5, shrinkB=4.5),
            zorder=3,
        )

    # Single 50k HAGA point
    x_h, y_h = 100.0 * st_a["HAGA"]["rate"], st_a["HAGA"]["feasible_scv_median_pooled"]
    lo_h, hi_h = 100.0 * st_a["HAGA"]["ci_low"], 100.0 * st_a["HAGA"]["ci_high"]
    h_col = ARMS_STYLE["HAGA"]["color"]
    ax_l.errorbar(x_h, y_h, xerr=[[x_h - lo_h], [hi_h - x_h]], fmt="none", ecolor=h_col, alpha=0.55, elinewidth=0.7, capsize=1.8)
    ax_l.plot(x_h, y_h, marker=ARMS_STYLE["HAGA"]["marker"], ms=4.8, mfc="white", mec=h_col, mew=1.0, zorder=4)

    # Five concise pure-black annotations (details reside in caption)
    annotations_a = [
        ("Targeted SA", (90.3, 685.0), (96.8, 785.0), "right"),
        ("Standard SA", (78.7, 265.0), (74.0, 130.0), "center"),
        ("Pure ELS", (70.3, 355.0), (64.5, 330.0), "right"),
        ("GA+ELS", (78.6, 1048.0), (83.2, 1090.0), "left"),
        ("HAGA", (76.7, 1043.0), (72.5, 955.0), "right"),
    ]
    for txt, xy, xytext, ha in annotations_a:
        ax_l.annotate(
            txt,
            xy=xy,
            xytext=xytext,
            ha=ha,
            va="center",
            fontsize=6.8,
            color="black",
            arrowprops=dict(arrowstyle="-", color="#444444", lw=0.5, shrinkA=1, shrinkB=4),
        )

    ax_l.set_xlim(50.5, 99.5)
    ax_l.set_ylim(20.0, 1290.0)
    ax_l.set_xlabel("Feasibility Rate (%, 95% Wilson CI)")
    ax_l.set_ylabel("Median Feasible SCV")
    ax_l.set_title(r"$\mathbf{(a)}$ Random-Start Frontier (50k $\rightarrow$ 200k)", loc="left", pad=5)

    marker_handles = [
        Line2D([0], [0], marker="o", ls="", ms=4.4, mfc="white", mec="black", mew=0.95, label="50k evals (hollow)"),
        Line2D([0], [0], marker="o", ls="", ms=4.5, mfc="black", mec="black", mew=0.45, label="200k evals (solid)"),
    ]
    ax_l.legend(handles=marker_handles, loc="upper left", frameon=False, fontsize=6.8, handletextpad=0.3)

    # Panel (b): DSATUR Warm-Start Scaling (100% Feasible)
    x_pos = np.array([0.0, 1.0, 2.0])
    stage_keys = ["stage_b", "stage_c", "stage_e"]

    ax_r.axhline(dsatur_init["median"], color="#444444", ls=":", lw=0.8, zorder=1)
    ax_r.text(
        1.20,
        dsatur_init["median"] + 16,
        f"DSATUR init ({dsatur_init['median']:.0f})",
        ha="center",
        va="bottom",
        fontsize=6.8,
        style="italic",
        color="black",
    )

    offsets_x = {"Targeted_SA": -0.045, "Simulated_Annealing": -0.015, "Pure_ELS": 0.015, "GA_ELS": 0.045}
    for arm in ["Targeted_SA", "Simulated_Annealing", "Pure_ELS", "GA_ELS"]:
        st_arm = ARMS_STYLE[arm]
        col = st_arm["color"]
        mkr = st_arm["marker"]
        filled = st_arm["filled"]
        meds = [stage_metrics[sk]["quantiles"][arm]["median"] for sk in stage_keys]
        q25s = [stage_metrics[sk]["quantiles"][arm]["q25"] for sk in stage_keys]
        q75s = [stage_metrics[sk]["quantiles"][arm]["q75"] for sk in stage_keys]
        xs = x_pos + offsets_x[arm]
        ax_r.errorbar(
            xs,
            meds,
            yerr=[np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)],
            color=col,
            ls=st_arm["ls"],
            marker=mkr,
            ms=4.6,
            mfc=col if filled else "white",
            mec="black" if filled else col,
            mew=0.45 if filled else 0.9,
            lw=1.15,
            capsize=2.0,
            elinewidth=0.75,
            zorder=4,
        )

    for arm, dx, lbl, xytext in [
        ("Canonical_GA", -0.10, "Can. GA", (-0.20, 922)),
        ("HAGA", 0.12, "HAGA", (0.28, 465)),
    ]:
        q = stage_metrics["stage_b"]["quantiles"][arm]
        st_arm = ARMS_STYLE[arm]
        col = st_arm["color"]
        mkr = st_arm["marker"]
        mfc = col if (st_arm["filled"] or mkr in ("x", "+")) else "white"
        ax_r.plot(0.0 + dx, q["median"], marker=mkr, ms=4.5, mfc=mfc, mec=col, mew=0.9, zorder=4)
        ax_r.annotate(
            lbl,
            xy=(0.0 + dx, q["median"]),
            xytext=xytext,
            fontsize=6.8,
            color="black",
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="-", color="#444444", lw=0.5, shrinkA=1, shrinkB=4),
        )

    ax_r.set_xticks(x_pos)
    ax_r.set_xticklabels(["50k", "200k", "500k"])
    ax_r.xaxis.set_minor_locator(NullLocator())
    ax_r.tick_params(axis="x", top=False)
    ax_r.set_xlim(-0.24, 2.22)
    ax_r.set_ylim(100.0, 960.0)
    ax_r.set_xlabel("Evaluation Budget (100% Feasible)")
    ax_r.set_ylabel("Median Feasible SCV (with IQR)")
    ax_r.set_title(r"$\mathbf{(b)}$ DSATUR Warm-Start Scaling", loc="left", pad=5)

    arms_leg = ["Targeted_SA", "Simulated_Annealing", "Pure_ELS", "GA_ELS", "HAGA", "Canonical_GA"]
    fig.legend(
        handles=[arm_legend_handle(a, ms=4.0, lw=1.1) for a in arms_leg],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=6,
        frameon=False,
        fontsize=6.9,
        handlelength=1.7,
        columnspacing=0.9,
    )

    save_figure(fig, "fig2_reliability_quality_frontier")


def plot_fig3_budget_scaling_and_convergence(
    stages_stats: dict[str, dict[str, Any]],
    conv_comp01: dict[str, dict[str, list[float]]],
    conv_comp07: dict[str, dict[str, list[float]]],
    eval_grid: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, 2.60))
    fig.subplots_adjust(left=0.068, right=0.988, top=0.805, bottom=0.175, wspace=0.29)
    ax_a, ax_b, ax_c = axes

    # Panel (a): Gap to Best-Known (unique instances excl comp11)
    ws_x = np.array([50, 200, 500], dtype=float)
    rs_x = np.array([50, 200], dtype=float)

    def gap_series(stage_keys: list[str], arm: str) -> list[float]:
        vals = []
        for sk in stage_keys:
            row = next(r for r in stages_stats[sk]["feasibility"] if r["algorithm"] == arm)
            vals.append(float(row["median_gap_best_known_unique"]))
        return vals

    scaling_arms = ["Targeted_SA", "Simulated_Annealing", "Pure_ELS", "GA_ELS"]
    for arm in scaling_arms:
        st_arm = ARMS_STYLE[arm]
        col = st_arm["color"]
        mkr = st_arm["marker"]
        filled = st_arm["filled"]
        y_ws = gap_series(["stage_b", "stage_c", "stage_e"], arm)
        y_rs = gap_series(["stage_a", "stage_d"], arm)
        ax_a.plot(
            ws_x,
            y_ws,
            color=col,
            ls=st_arm["ls"],
            marker=mkr,
            ms=4.2,
            mfc=col if filled else "white",
            mec="black" if filled else col,
            mew=0.45 if filled else 0.9,
            lw=1.2,
            zorder=4,
        )
        ax_a.plot(
            rs_x,
            y_rs,
            color=col,
            ls="--",
            marker=mkr,
            ms=3.6,
            mfc="white",
            mec=col,
            mew=0.75,
            lw=0.8,
            alpha=0.58,
            zorder=3,
        )

    ax_a.axhline(1.0, color="black", ls=":", lw=0.75)
    ax_a.text(505, 1.07, "BK (1.0\u00d7)", ha="right", va="bottom", fontsize=6.6, color="black")
    ax_a.annotate(
        "3.4\u00d7",
        xy=(500, 3.4),
        xytext=(445, 1.95),
        fontsize=6.8,
        color="black",
        ha="center",
        arrowprops=dict(arrowstyle="-", color="#333333", lw=0.6),
    )
    ax_a.set_yscale("log")
    ax_a.set_xticks([50, 200, 500])
    ax_a.set_xticklabels(["50k", "200k", "500k"])
    ax_a.xaxis.set_minor_locator(NullLocator())
    ax_a.tick_params(axis="x", top=False)
    ax_a.set_yticks([1, 2, 3, 5, 10, 20])
    ax_a.get_yaxis().set_major_formatter(ScalarFormatter())
    ax_a.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax_a.set_ylim(0.85, 28.0)
    ax_a.set_xlim(25, 535)
    ax_a.set_xlabel("Evaluation Budget")
    ax_a.set_ylabel("Median Ratio to BK (\u00d7)")
    ax_a.set_title(r"$\mathbf{(a)}$ Best-Known Gap ($N=19^*$)", loc="left", pad=5)

    style_handles = [
        Line2D([0], [0], color="#111111", lw=1.2, ls="-", marker="o", ms=3.8, mfc="#111111", label="DSATUR"),
        Line2D([0], [0], color="#555555", lw=0.8, ls="--", marker="o", ms=3.5, mfc="white", mec="#555555", mew=0.75, alpha=0.8, label="Random"),
    ]
    ax_a.legend(handles=style_handles, loc="upper right", frameon=False, fontsize=6.4, handlelength=1.6)

    # Panels (b) and (c): 500k convergence on comp01 & comp07 with staggered markers
    x_k = eval_grid / 1000.0
    base_evals = np.array([25_000, 105_000, 185_000, 265_000, 345_000, 425_000], dtype=float)
    base_idx = np.array([int(np.argmin(np.abs(eval_grid - e))) for e in base_evals], dtype=int)
    stagger_steps = {"Targeted_SA": 0, "Simulated_Annealing": 4, "Pure_ELS": 7, "GA_ELS": 11}

    for ax, conv, bk, title in [
        (ax_b, conv_comp01, 5, r"$\mathbf{(b)}$ comp01 (BK = 5)"),
        (ax_c, conv_comp07, 6, r"$\mathbf{(c)}$ comp07 (BK = 6)"),
    ]:
        for arm in scaling_arms:
            st_arm = ARMS_STYLE[arm]
            col = st_arm["color"]
            filled = st_arm["filled"]
            d = conv[arm]
            mark_idx = np.clip(base_idx + stagger_steps[arm], 0, len(eval_grid) - 1).tolist()
            ax.fill_between(x_k, d["q25"], d["q75"], color=col, alpha=0.11, lw=0)
            ax.plot(
                x_k,
                d["median"],
                color=col,
                ls=st_arm["ls"],
                lw=1.15,
                marker=st_arm["marker"],
                markevery=mark_idx,
                ms=3.7,
                mfc=col if filled else "white",
                mec="black" if filled else col,
                mew=0.45 if filled else 0.85,
            )
        ax.axvline(114.9, color="#333333", ls="--", lw=0.75)
        ax.text(
            130 if bk == 6 else 124,
            895 if bk == 6 else 128,
            "$T\\to T_{\\min}$\n(114.9k)",
            fontsize=6.4,
            color="black",
            va="top",
        )
        ax.axvline(350.0, color="#555555", ls=":", lw=0.75)
        ax.axhline(bk, color="black", ls=":", lw=0.75)
        ax.set_xlim(0, 505)
        ax.set_xlabel("Evaluations (thousands)")
        ax.set_title(title, loc="left", pad=5)

    ax_b.set_ylim(0, 140)
    ax_b.set_ylabel("Best-so-far SCV (med \u00b1 IQR)")
    ax_b.text(356, 116, "Phase 2 ELS\n(350k\u2192500k)", fontsize=6.3, color="black", va="top", ha="left")

    ax_c.set_ylim(180, 920)
    ax_c.annotate(
        "~272k",
        xy=(272.0, 311.4),
        xytext=(232, 222),
        fontsize=6.6,
        color="black",
        ha="center",
        va="top",
        arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.18", color="#222222", lw=0.65),
    )

    fig.legend(
        handles=[arm_legend_handle(a, ms=4.0, lw=1.15) for a in scaling_arms],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=False,
        fontsize=7.0,
        handlelength=2.2,
    )

    save_figure(fig, "fig3_budget_scaling_and_convergence")


def plot_fig4_scv_component_breakdown(stage_metrics: dict[str, dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, 2.70), sharey=True)
    fig.subplots_adjust(left=0.080, right=0.988, top=0.80, bottom=0.17, wspace=0.07)

    panels = [
        ("stage_a", r"$\mathbf{(a)}$ Stage A: 50k Random", ["Pure_ELS", "Targeted_SA", "Simulated_Annealing", "HAGA", "GA_ELS"]),
        ("stage_b", r"$\mathbf{(b)}$ Stage B: 50k DSATUR", ["Pure_ELS", "GA_ELS", "HAGA", "Targeted_SA", "Simulated_Annealing", "Canonical_GA"]),
        ("stage_e", r"$\mathbf{(c)}$ Stage E: 500k DSATUR", ["Targeted_SA", "Simulated_Annealing", "Pure_ELS", "GA_ELS"]),
    ]
    comp_specs = [
        ("curriculum_compactness", "Curriculum Compactness (+2)", "#244C7E"),
        ("min_working_days", "Min Working Days (+5)", "#6B9EC2"),
        ("room_stability", "Room Stability (+1)", "#DCE6EE"),
        ("room_capacity", "Room Capacity (+1/stud.)", "#B5382A"),
    ]
    short_names = {
        "Pure_ELS": "Pure\nELS",
        "Targeted_SA": "Targ.\nSA",
        "Simulated_Annealing": "Std.\nSA",
        "HAGA": "HAGA",
        "GA_ELS": "GA+\nELS",
        "Canonical_GA": "Can.\nGA",
    }

    for ax, (skey, title, arms) in zip(axes, panels):
        bd = stage_metrics[skey]["scv_breakdown"]
        x = np.arange(len(arms))
        bottom = np.zeros(len(arms))
        for comp_k, _, col in comp_specs:
            vals = np.array([bd[a]["mean"][comp_k] for a in arms], dtype=float)
            ax.bar(
                x,
                vals,
                width=0.60,
                bottom=bottom,
                color=col,
                edgecolor="#222222",
                linewidth=0.45,
            )
            if skey == "stage_a" and comp_k == "room_capacity":
                for idx, (val, bot, arm) in enumerate(zip(vals, bottom, arms)):
                    cap_pct = bd[arm]["share_pct"]["room_capacity"]
                    if val >= 120:
                        ax.text(
                            idx,
                            bot + val / 2.0,
                            f"{cap_pct:.0f}%",
                            ha="center",
                            va="center",
                            fontsize=6.5,
                            color="white",
                        )
            bottom += vals

        for idx, arm in enumerate(arms):
            tot = bottom[idx]
            ax.text(idx, tot + 18, f"{tot:.0f}", ha="center", va="bottom", fontsize=6.6, color="black")

        ax.set_xticks(x)
        ax.set_xticklabels([short_names[a] for a in arms], fontsize=7.0)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", top=False)
        ax.set_title(title, loc="left", pad=5)
        ax.set_ylim(0, 1340)

    axes[0].set_ylabel("Mean Feasible SCV Breakdown")
    fig.legend(
        handles=[Patch(facecolor=c, edgecolor="#222222", linewidth=0.5, label=lbl) for _, lbl, c in comp_specs],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=False,
        fontsize=6.8,
        handlelength=1.4,
        columnspacing=1.0,
    )

    save_figure(fig, "fig4_scv_component_breakdown")


def plot_fig5_per_instance_profile(stages_stats: dict[str, dict[str, Any]]) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 3.90))
    fig.subplots_adjust(left=0.078, right=0.988, top=0.82, bottom=0.115, wspace=0.22)

    # Panel (a): Stage E SCV Advantage of Targeted SA (20 unique instances)
    se = stages_stats["stage_e"]
    per_inst_e = {row["instance"]: row for row in se["per_instance"] if row["instance"] != DUPLICATE_INSTANCE}
    w_els = {row["instance"]: row for row in se["wilcoxon_pairs"]["Targeted_SA_vs_Pure_ELS"]}
    w_sa = {row["instance"]: row for row in se["wilcoxon_pairs"]["Targeted_SA_vs_Simulated_Annealing"]}

    inst_order_a = sorted(per_inst_e.keys())
    y = np.arange(len(inst_order_a))
    diff_els = [per_inst_e[i]["arms"]["Pure_ELS"]["feasible_scv_median"] - per_inst_e[i]["arms"]["Targeted_SA"]["feasible_scv_median"] for i in inst_order_a]
    diff_sa = [per_inst_e[i]["arms"]["Simulated_Annealing"]["feasible_scv_median"] - per_inst_e[i]["arms"]["Targeted_SA"]["feasible_scv_median"] for i in inst_order_a]

    h = 0.36
    ax_a.barh(
        y - h / 2,
        diff_els,
        height=h,
        color=ARMS_STYLE["Pure_ELS"]["bar_fill"],
        edgecolor="#222222",
        linewidth=0.35,
        label="Pure ELS \u2212 Targeted SA",
    )
    ax_a.barh(
        y + h / 2,
        diff_sa,
        height=h,
        color=ARMS_STYLE["Simulated_Annealing"]["bar_fill"],
        edgecolor=ARMS_STYLE["Simulated_Annealing"]["color"],
        linewidth=0.65,
        label="Standard SA \u2212 Targeted SA",
    )

    for idx, inst in enumerate(inst_order_a):
        if w_els[inst]["p_holm"] <= 0.05:
            ax_a.text(diff_els[idx] + 1.1, y[idx] - h / 2 + 0.04, "*", va="center", ha="left", fontsize=7.5, color="black")
        if w_sa[inst]["p_holm"] <= 0.05 and diff_sa[idx] > 0:
            ax_a.text(diff_sa[idx] + 1.1, y[idx] + h / 2 + 0.04, "*", va="center", ha="left", fontsize=7.5, color="black")

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(inst_order_a, fontsize=6.9)
    ax_a.yaxis.set_minor_locator(NullLocator())
    ax_a.tick_params(axis="y", right=False)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 84)
    ax_a.set_xlabel("Median SCV Reduction by Targeted SA (500k DSATUR)")
    ax_a.set_title(r"$\mathbf{(a)}$ Stage E SCV Advantage (500k DSATUR)", loc="left", pad=30)
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.008), ncol=1, frameon=False, fontsize=6.8, handlelength=1.4, labelspacing=0.35)

    # Panel (b): 200k Random-Start Feasibility on non-trivial unique instances (<100% in >=1 arm)
    sd = stages_stats["stage_d"]
    per_inst_d = {row["instance"]: row for row in sd["per_instance"] if row["instance"] != DUPLICATE_INSTANCE}
    nontrivial = [
        inst
        for inst in sorted(per_inst_d.keys())
        if any(per_inst_d[inst]["arms"][a]["feasible"] < 30 for a in ["Targeted_SA", "Simulated_Annealing", "Pure_ELS", "GA_ELS"])
    ]
    y_b = np.arange(len(nontrivial))
    bw = 0.20
    arms_b = ["Targeted_SA", "GA_ELS", "Simulated_Annealing", "Pure_ELS"]
    offsets_b = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]
    for arm, off in zip(arms_b, offsets_b):
        st_arm = ARMS_STYLE[arm]
        rates = [100.0 * per_inst_d[i]["arms"][arm]["feasible"] / 30.0 for i in nontrivial]
        ax_b.barh(
            y_b + off,
            rates,
            height=bw,
            color=st_arm["bar_fill"],
            edgecolor="#222222" if st_arm["filled"] else st_arm["color"],
            linewidth=0.35 if st_arm["filled"] else 0.60,
            label=st_arm["label"],
        )

    if "comp05" in nontrivial:
        idx05 = nontrivial.index("comp05")
        ax_b.text(2.5, y_b[idx05], "0/30 feasible across all arms", va="center", ha="left", fontsize=6.6, style="italic", color="black")

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(nontrivial, fontsize=7.0)
    ax_b.yaxis.set_minor_locator(NullLocator())
    ax_b.tick_params(axis="y", right=False)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 106)
    ax_b.set_xlabel("Feasibility Rate (%) at 200k Random-Start")
    ax_b.set_title(r"$\mathbf{(b)}$ Stage D Feasibility on Hard Instances (200k RS)", loc="left", pad=30)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.008), ncol=2, frameon=False, fontsize=6.8, handlelength=1.4, columnspacing=1.2, labelspacing=0.35)

    save_figure(fig, "fig5_per_instance_profile")


def build_or_load_convergence_cache() -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Load cached Stage E convergence traces or compute and cache them from Stage E Parquet files."""
    if CONVERGENCE_CACHE.is_file():
        cached = json.loads(CONVERGENCE_CACHE.read_text(encoding="utf-8"))
        return np.asarray(cached["eval_grid"], dtype=int), cached["comp01"], cached["comp07"]

    eval_grid = np.unique(
        np.concatenate([
            np.array([50, 250, 500, 1000, 2500], dtype=int),
            np.arange(5000, 500001, 5000, dtype=int),
        ])
    )
    conv_comp01 = compute_convergence_curves("comp01", eval_grid)
    conv_comp07 = compute_convergence_curves("comp07", eval_grid)
    CONVERGENCE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    CONVERGENCE_CACHE.write_text(
        json.dumps({"eval_grid": eval_grid.tolist(), "comp01": conv_comp01, "comp07": conv_comp07}) + "\n",
        encoding="utf-8",
    )
    return eval_grid, conv_comp01, conv_comp07


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Re-render all 5 figures using cached tables_data.json + convergence_cache.json (skips full 15,750-run re-scan).",
    )
    args = parser.parse_args()

    stages_stats = {
        spec["key"]: json.loads(spec["stats_json"].read_text(encoding="utf-8"))
        for spec in STAGE_SPECS
    }

    if args.from_cache and SUMMARY_OUT.is_file():
        tables_data = json.loads(SUMMARY_OUT.read_text(encoding="utf-8"))
        dsatur_init = tables_data["dsatur_init_eval50"]
        stage_metrics = {
            k: {
                "quantiles": v["quantiles"],
                "scv_breakdown": v["scv_breakdown"],
                "wilcoxon_win_counts": v["wilcoxon_win_counts"],
            }
            for k, v in tables_data["stages"].items()
        }
        eval_grid, conv_comp01, conv_comp07 = build_or_load_convergence_cache()
        plot_fig1_nemenyi_cd_grid(stages_stats)
        plot_fig2_reliability_quality_frontier(stages_stats, stage_metrics, dsatur_init)
        plot_fig3_budget_scaling_and_convergence(stages_stats, conv_comp01, conv_comp07, eval_grid)
        plot_fig4_scv_component_breakdown(stage_metrics)
        plot_fig5_per_instance_profile(stages_stats)
        return 0

    instances = load_instances()
    stage_metrics = {}

    for spec in STAGE_SPECS:
        skey = spec["key"]
        st = stages_stats[skey]
        metrics = collect_stage_runs(spec["run_globs"], instances)
        metrics["wilcoxon_win_counts"] = compute_wilcoxon_win_counts(st)
        # Cross-check quantiles vs stats_report.json exact pooled medians
        for row in st["feasibility"]:
            arm = row["algorithm"]
            q = metrics["quantiles"][arm]
            assert q["n_feasible"] == row["feasible"], f"Mismatch n_feasible {skey}/{arm}"
            if row["feasible_scv_median_pooled"] is not None:
                assert abs(q["median"] - row["feasible_scv_median_pooled"]) < 1e-6, f"Mismatch median {skey}/{arm}"
        stage_metrics[skey] = metrics

    dsatur_init = compute_dsatur_init_stats()

    eval_grid = np.unique(
        np.concatenate([
            np.array([50, 250, 500, 1000, 2500], dtype=int),
            np.arange(5000, 500001, 5000, dtype=int),
        ])
    )
    conv_comp01 = compute_convergence_curves("comp01", eval_grid)
    conv_comp07 = compute_convergence_curves("comp07", eval_grid)
    CONVERGENCE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    CONVERGENCE_CACHE.write_text(
        json.dumps({"eval_grid": eval_grid.tolist(), "comp01": conv_comp01, "comp07": conv_comp07}) + "\n",
        encoding="utf-8",
    )

    plot_fig1_nemenyi_cd_grid(stages_stats)
    plot_fig2_reliability_quality_frontier(stages_stats, stage_metrics, dsatur_init)
    plot_fig3_budget_scaling_and_convergence(stages_stats, conv_comp01, conv_comp07, eval_grid)
    plot_fig4_scv_component_breakdown(stage_metrics)
    plot_fig5_per_instance_profile(stages_stats)

    # Export verified master JSON for manuscript tables
    payload = {
        "dsatur_init_eval50": dsatur_init,
        "stages": {
            spec["key"]: {
                "title": spec["title"],
                "budget": spec["budget"],
                "init_mode": spec["init_mode"],
                "runs_analysed": stages_stats[spec["key"]]["runs"],
                "friedman": stages_stats[spec["key"]]["friedman"],
                "iman_davenport": stages_stats[spec["key"]]["iman_davenport"],
                "kendall_w": stages_stats[spec["key"]]["kendall_w"],
                "nemenyi_cd_05": stages_stats[spec["key"]]["nemenyi_cd_05"],
                "nemenyi_cd_10": stages_stats[spec["key"]]["nemenyi_cd_10"],
                "mean_ranks": stages_stats[spec["key"]]["mean_ranks"],
                "pairwise": stages_stats[spec["key"]]["pairwise"],
                "feasibility": stages_stats[spec["key"]]["feasibility"],
                "quantiles": stage_metrics[spec["key"]]["quantiles"],
                "scv_breakdown": stage_metrics[spec["key"]]["scv_breakdown"],
                "wilcoxon_win_counts": stage_metrics[spec["key"]]["wilcoxon_win_counts"],
                "per_instance": stages_stats[spec["key"]]["per_instance"],
            }
            for spec in STAGE_SPECS
        },
    }
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {SUMMARY_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
