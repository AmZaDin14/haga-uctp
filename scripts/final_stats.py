#!/usr/bin/env python3
"""Final statistics for the HAGA benchmark, computed from stored chromosomes.

Ground truth is re-derived from each run's chromosome with the current
evaluator (capacity soft, singleton compactness). comp15 is a duplicate of
comp03 and is excluded from all inferential tests; it remains in descriptive
tables for completeness.

Outputs a Markdown report and a JSON payload.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiment_store import ExperimentStore  # noqa: E402
from src.loader import parse_ctt  # noqa: E402
from src.problem import TimetablingProblem  # noqa: E402
from src.stats import compute_nemenyi_cd  # noqa: E402

ALGORITHMS = [
    "Canonical_GA",
    "Discrete_PSO",
    "Simulated_Annealing",
    "Targeted_SA",
    "Pure_ELS",
    "GA_ELS",
    "HAGA",
]
DUPLICATE = "comp15"
KEY_WILCOXON_PAIRS = [
    ("Pure_ELS", "Simulated_Annealing"),
    ("Pure_ELS", "GA_ELS"),
    ("Targeted_SA", "Simulated_Annealing"),
    ("Targeted_SA", "Pure_ELS"),
    ("HAGA", "Simulated_Annealing"),
]


def load_instances() -> dict[str, tuple]:
    instances = {}
    for n in range(1, 22):
        name = f"comp{n:02d}"
        inst = parse_ctt(str(ROOT / "data" / "itc2007" / f"{name}.ctt"))
        instances[name] = (inst, TimetablingProblem(inst))
    return instances


def collect(patterns: list[str], instances: dict) -> pd.DataFrame:
    paths = sorted({
        Path(match).resolve()
        for pattern in patterns
        for match in glob.glob(pattern)
    })
    rows = []
    seen_keys: set[tuple[str, str, int]] = set()
    for path in paths:
        record = ExperimentStore.read_run_metadata(path)
        summary = record["summary"]
        instance = summary["instance"]
        algorithm = summary["algorithm"]
        seed = int(summary["seed"])
        key = (instance, algorithm, seed)
        if key in seen_keys:
            raise ValueError(f"Duplicate run key across input patterns: {key} at {path}")
        seen_keys.add(key)
        problem = instances[instance][1]
        chromosome = np.array(record["best_chromosome"], dtype=int)
        hcv, scv, fitness = problem.evaluate(chromosome)
        rows.append({
            "instance": instance,
            "algorithm": algorithm,
            "seed": seed,
            "hcv": hcv,
            "scv": scv,
            "fitness": fitness,
            "feasible": hcv == 0,
            "runtime_seconds": float(summary.get("runtime_seconds", 0.0)),
        })
    return pd.DataFrame(rows)


def wilson(x: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = x / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(pvalues) - rank) * pvalues[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def load_best_known(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    df = pd.read_csv(path)
    return {str(row["instance"]): float(row["best_known_ub"]) for _, row in df.iterrows()}


def paired_wilcoxon_holm(
    data: pd.DataFrame, unique_instances: list[str], arm_a: str, arm_b: str
) -> list[dict]:
    rows = []
    raw_p = []
    for instance in unique_instances:
        block = data[(data.instance == instance) & data.algorithm.isin([arm_a, arm_b])]
        wide = block.pivot(index="seed", columns="algorithm", values="fitness").dropna()
        if len(wide) < 5 or arm_a not in wide.columns or arm_b not in wide.columns:
            continue
        diffs = wide[arm_a] - wide[arm_b]
        if bool((diffs == 0).all()):
            p = 1.0
        else:
            try:
                _, p = wilcoxon(wide[arm_a], wide[arm_b], zero_method="wilcox")
            except ValueError:
                continue
        rows.append({
            "instance": instance,
            "p": float(p),
            "median_diff": float(diffs.median()),
            "a_better_seeds": int((diffs < 0).sum()),
            "b_better_seeds": int((diffs > 0).sum()),
            "n_seeds": int(len(wide)),
        })
        raw_p.append(float(p))
    if raw_p:
        for row, adj in zip(rows, holm(raw_p)):
            row["p_holm"] = adj
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        default=[str(ROOT / "results" / "batch*/comp*/runs/*/*.json")],
        help="glob pattern(s) of stored run JSONs",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "final-21instances")
    parser.add_argument("--algorithms", nargs="+", default=ALGORITHMS)
    args = parser.parse_args()

    instances = load_instances()
    data = collect(args.runs, instances)
    if data.empty:
        raise SystemExit("no runs found")
    algorithms = [a for a in args.algorithms if a in set(data.algorithm)]
    best_known = load_best_known(ROOT / "results" / "best_known_itc2007.csv")

    # Per-instance medians, all instances (descriptive).
    medians = data.groupby(["instance", "algorithm"]).agg(
        scv_median=("scv", "median"),
        fitness_median=("fitness", "median"),
        hcv_median=("hcv", "median"),
        feasible=("feasible", "sum"),
        runs=("seed", "count"),
        runtime_median=("runtime_seconds", "median"),
    ).reset_index()

    # Inferential set: 20 unique instances.
    unique = sorted(set(data.instance) - {DUPLICATE})
    pivot = medians[medians.instance.isin(unique)].pivot(
        index="instance", columns="algorithm", values="fitness_median"
    ).loc[unique, algorithms]
    ranks = pivot.rank(axis=1)
    chi2_stat, p_value = friedmanchisquare(*[pivot[a].to_numpy() for a in algorithms])
    n, k = pivot.shape
    mean_ranks = ranks.mean().to_dict()

    denominator = n * (k - 1) - chi2_stat
    iman_davenport = None if abs(denominator) < 1e-12 else (n - 1) * chi2_stat / denominator
    kendall_w = float(chi2_stat / (n * (k - 1))) if n * (k - 1) > 0 else None

    cd = {alpha: compute_nemenyi_cd(k, n, alpha) for alpha in (0.05, 0.10)}

    pairs = []
    for i, a in enumerate(algorithms):
        for b in algorithms[i + 1:]:
            diff = abs(mean_ranks[a] - mean_ranks[b])
            pairs.append({
                "a": a,
                "b": b,
                "rank_diff": round(diff, 3),
                "significant_05": bool(diff > cd[0.05]),
                "significant_10": bool(diff > cd[0.10]),
            })

    wilcoxon_pairs: dict[str, list[dict]] = {}
    for arm_a, arm_b in KEY_WILCOXON_PAIRS:
        if arm_a in algorithms and arm_b in algorithms:
            wilcoxon_pairs[f"{arm_a}_vs_{arm_b}"] = paired_wilcoxon_holm(data, unique, arm_a, arm_b)

    # Preserve legacy key for HAGA vs Simulated_Annealing
    legacy_haga_sa = [
        {
            "instance": row["instance"],
            "p": row["p"],
            "median_diff": row["median_diff"],
            "haga_better_seeds": row["a_better_seeds"],
            "p_holm": row.get("p_holm"),
        }
        for row in wilcoxon_pairs.get("HAGA_vs_Simulated_Annealing", [])
    ]

    # Feasibility, conditional SCV, and best-known gap summaries
    feasibility = []
    for algorithm in algorithms:
        subset = data[data.algorithm == algorithm]
        feas_sub = subset[subset.feasible]
        x = int(subset.feasible.sum())
        total = len(subset)
        lo, hi = wilson(x, total)
        pooled_feas_scv = float(feas_sub["scv"].median()) if not feas_sub.empty else None
        inst_feas_meds = feas_sub.groupby("instance")["scv"].median() if not feas_sub.empty else pd.Series(dtype=float)
        med_of_inst_scv = float(inst_feas_meds.median()) if not inst_feas_meds.empty else None
        ratios_all = [
            float(val) / best_known[inst]
            for inst, val in inst_feas_meds.items()
            if inst in best_known and best_known[inst] > 0
        ]
        ratios_unique = [
            float(val) / best_known[inst]
            for inst, val in inst_feas_meds.items()
            if inst != DUPLICATE and inst in best_known and best_known[inst] > 0
        ]
        feasibility.append({
            "algorithm": algorithm,
            "feasible": x,
            "runs": total,
            "rate": x / total if total else 0.0,
            "ci_low": lo,
            "ci_high": hi,
            "feasible_scv_median_pooled": pooled_feas_scv,
            "feasible_scv_median_of_instance_medians": med_of_inst_scv,
            "median_gap_best_known_all": float(np.median(ratios_all)) if ratios_all else None,
            "median_gap_best_known_unique": float(np.median(ratios_unique)) if ratios_unique else None,
            "runtime_median": float(subset["runtime_seconds"].median()),
        })

    # Per-instance feasibility and feasible median SCV matrix (all 21 instances)
    per_instance = []
    for instance in sorted(set(data.instance)):
        row_entry: dict[str, object] = {
            "instance": instance,
            "best_known_ub": best_known.get(instance),
            "arms": {},
        }
        arms_dict: dict[str, dict[str, object]] = {}
        for algorithm in algorithms:
            sub = data[(data.instance == instance) & (data.algorithm == algorithm)]
            fsub = sub[sub.feasible]
            arms_dict[algorithm] = {
                "feasible": int(sub.feasible.sum()),
                "runs": int(len(sub)),
                "feasible_scv_median": float(fsub["scv"].median()) if not fsub.empty else None,
                "hcv_median": float(sub["hcv"].median()) if not sub.empty else None,
                "fitness_median": float(sub["fitness"].median()) if not sub.empty else None,
            }
        row_entry["arms"] = arms_dict
        per_instance.append(row_entry)

    payload = {
        "runs": int(len(data)),
        "instances_in_inference": unique,
        "excluded_duplicate": DUPLICATE,
        "algorithms": algorithms,
        "friedman": {"chi2": float(chi2_stat), "p": float(p_value), "n": n, "k": k},
        "iman_davenport": iman_davenport,
        "kendall_w": kendall_w,
        "mean_ranks": {a: float(mean_ranks[a]) for a in algorithms},
        "nemenyi_cd_05": cd[0.05],
        "nemenyi_cd_10": cd[0.10],
        "pairwise": pairs,
        "wilcoxon_haga_vs_sa": legacy_haga_sa,
        "wilcoxon_pairs": wilcoxon_pairs,
        "feasibility": feasibility,
        "per_instance": per_instance,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "stats_report.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# HAGA benchmark — final statistics",
        "",
        f"- Runs analysed: **{len(data)}**",
        f"- Inferential instances: **{len(unique)}** ({DUPLICATE} excluded as a duplicate of comp03)",
        "",
        "## Mean ranks (20 unique instances)",
        "",
        "| Algorithm | Mean rank |",
        "|---|---|",
    ]
    for a in sorted(algorithms, key=lambda x: mean_ranks[x]):
        lines.append(f"| {a} | {mean_ranks[a]:.3f} |")
    lines += [
        "",
        f"Friedman chi2 = {chi2_stat:.4f}, p = {p_value:.3e}, df = {k - 1}",
        f"Iman-Davenport F = {iman_davenport if iman_davenport is None else round(iman_davenport, 4)}",
        f"Kendall's W = {kendall_w if kendall_w is None else round(kendall_w, 4)}",
        f"Nemenyi CD (alpha=0.05) = {cd[0.05]:.4f}",
        f"Nemenyi CD (alpha=0.10) = {cd[0.10]:.4f}",
        "",
        "## Pairwise rank differences",
        "",
        "| A | B | Δ rank | Significant (0.05) | Significant (0.10) |",
        "|---|---|---|---|---|",
    ]
    for row in pairs:
        lines.append(
            f"| {row['a']} | {row['b']} | {row['rank_diff']:.3f} | "
            f"{'yes' if row['significant_05'] else 'no'} | "
            f"{'yes' if row['significant_10'] else 'no'} |"
        )
    lines += [
        "",
        "## Feasibility, Conditional SCV & Best-Known Gap",
        "",
        "| Algorithm | Feasible | Runs | Rate | 95% Wilson | Feasible SCV (pooled) | Feasible SCV (inst med) | Gap to BK (all / unique) | Median time |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in feasibility:
        scv_p = f"{row['feasible_scv_median_pooled']:.1f}" if row["feasible_scv_median_pooled"] is not None else "--"
        scv_i = f"{row['feasible_scv_median_of_instance_medians']:.1f}" if row["feasible_scv_median_of_instance_medians"] is not None else "--"
        g_all = f"{row['median_gap_best_known_all']:.1f}x" if row["median_gap_best_known_all"] is not None else "--"
        g_uni = f"{row['median_gap_best_known_unique']:.1f}x" if row["median_gap_best_known_unique"] is not None else "--"
        lines.append(
            f"| {row['algorithm']} | {row['feasible']} | {row['runs']} | {100*row['rate']:.1f}% | "
            f"[{100*row['ci_low']:.1f}, {100*row['ci_high']:.1f}] | {scv_p} | {scv_i} | {g_all} / {g_uni} | {row['runtime_median']:.1f} s |"
        )

    for pair_key, wrows in wilcoxon_pairs.items():
        arm_a, arm_b = pair_key.split("_vs_", 1)
        lines += [
            "",
            f"## {arm_a} vs {arm_b}, per-instance paired Wilcoxon on fitness (Holm)",
            "",
            f"| Instance | Median Δ fitness | {arm_a} better | p | p_Holm |",
            "|---|---|---|---|---|",
        ]
        for row in wrows:
            lines.append(
                f"| {row['instance']} | {row['median_diff']:.1f} | {row['a_better_seeds']}/{row['n_seeds']} | "
                f"{row['p']:.3e} | {row.get('p_holm', float('nan')):.3f} |"
            )

    lines += ["", "## Per-instance feasibility and feasible median SCV (21 instances)", ""]
    header = "| Instance | BK | " + " | ".join(algorithms) + " |"
    sep = "|---|---|" + "|".join(["---"] * len(algorithms)) + "|"
    lines += [header, sep]
    for entry in per_instance:
        bk_val = entry["best_known_ub"]
        bk_str = f"{int(bk_val)}" if bk_val is not None else "--"
        cells = []
        arms_dict = entry["arms"]
        assert isinstance(arms_dict, dict)
        for a in algorithms:
            info = arms_dict[a]
            f_cnt, r_cnt = info["feasible"], info["runs"]
            scv_m = info["feasible_scv_median"]
            hcv_m = info["hcv_median"]
            val_str = f"{scv_m:.0f}" if scv_m is not None else f"H={hcv_m:.0f}"
            cells.append(f"{f_cnt}/{r_cnt} ({val_str})")
        lines.append(f"| {entry['instance']} | {bk_str} | " + " | ".join(cells) + " |")

    (args.output_dir / "stats_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
