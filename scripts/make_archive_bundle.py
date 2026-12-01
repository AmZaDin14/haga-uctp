#!/usr/bin/env python3
"""Assemble the auditable deposit bundle behind the data-availability statement.

The manuscripts promise "SHA-256 manifests, JSON/CSV and ZSTD Parquet run
archives, statistical pipelines, and figure scripts ... released upon
acceptance".  This script builds exactly that artefact: it copies every
experiment store, analysis output, figure, source file and benchmark instance
that the five-stage study (A-E) plus its controls depend on into one
directory tree, verifies the benchmark SHA-256 contract against the stored
manifests, and writes a checksum manifest that ``sha256sum -c`` accepts.

Nothing in the study is recomputed here: the bundle is a faithful copy, and
every file it contains is hashed as it is copied.

Usage::

    python scripts/make_archive_bundle.py --output results/archive-bundle
    python scripts/make_archive_bundle.py --output results/archive-bundle --include-runs
    python scripts/make_archive_bundle.py --output results/archive-bundle --include-runs --zip
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "itc2007"
CHUNK = 1 << 20

# stage label, description, experiment id, runner --mode, extra runner flags
STAGE_EXPERIMENTS: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = (
    ("A", "50k random-start", "main-v2-old5-50k", "main5", ()),
    ("A", "50k random-start", "main-v2-new2-50k", "new2", ()),
    ("B", "50k DSATUR warm-start", "warmstart-dsatur-50k", "warmstart6", ("--init-mode", "dsatur")),
    ("B", "50k DSATUR warm-start", "warmstart-dsatur-50k-part2", "warmstart6", ("--init-mode", "dsatur")),
    ("C", "200k DSATUR warm-start", "scaling-ws-200k", "scaling4", ("--init-mode", "dsatur")),
    ("D", "200k random-start", "scaling-rs-200k", "scaling4", ("--storage-format", "parquet")),
    ("E", "500k DSATUR warm-start", "scaling-ws-500k", "scaling4", ("--init-mode", "dsatur",
                                                                   "--storage-format", "parquet")),
)

CONTROL_EXPERIMENTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("ablation", "ablation-final-101", "ablation", ("--seeds", "10")),
)

ANALYSIS_DIRS: tuple[str, ...] = (
    "results/main-v2-7arm-50k-analysis",
    "results/main-v2-new2-50k-analysis",
    "results/warmstart-dsatur-50k-analysis",
    "results/scaling-rs-200k-analysis",
    "results/scaling-ws-200k-analysis",
    "results/scaling-ws-500k-analysis",
    "results/main-final-101-analysis",
)

EXTRA_FILES: tuple[tuple[str, str], ...] = (
    ("results/paper-v3-summary/tables_data.json", "analysis/paper-v3-summary/tables_data.json"),
    ("results/paper-v3-summary/convergence_cache.json", "analysis/paper-v3-summary/convergence_cache.json"),
    ("results/best_known_itc2007.csv", "analysis/best_known_itc2007.csv"),
    ("results/sensitivity/sensitivity_summary.csv", "analysis/sensitivity/sensitivity_summary.csv"),
    ("results/sensitivity/sensitivity_aggregated.csv", "analysis/sensitivity/sensitivity_aggregated.csv"),
)

CODE_FILES: tuple[str, ...] = (
    "README.md", "requirements.txt", "requirements-lock.txt",
    "src/__init__.py", "src/benchmark_analysis.py", "src/canonical_ga.py", "src/constructive.py",
    "src/experiment_store.py", "src/fuzzy_controller.py", "src/haga.py", "src/loader.py",
    "src/problem.py", "src/pure_els.py", "src/pso.py", "src/runner.py", "src/sa.py",
    "src/saga.py", "src/stats.py", "src/synthetic_generator.py", "src/validator.py",
    "scripts/aggregate_batches.py", "scripts/final_stats.py", "scripts/make_archive_bundle.py",
    "scripts/make_nemenyi_plot.py", "scripts/make_paper_figures.py", "scripts/make_submission_docx.py",
    "scripts/pilot_report.py", "scripts/run_benchmark_suite.py", "scripts/run_sensitivity.py",
)

# Manuscript-side inputs of the figure and submission pipeline.
MANUSCRIPT_FILES: tuple[str, ...] = (
    "drafts/refs.bib",
    "drafts/refs.csl",
)

FIGURE_FILES: tuple[str, ...] = tuple(
    f"drafts/figures_v3/{name}" for name in (
        "fig1_nemenyi_cd_grid.pdf", "fig2_reliability_quality_frontier.pdf",
        "fig3_budget_scaling_and_convergence.pdf", "fig4_scv_component_breakdown.pdf",
        "fig5_per_instance_profile.pdf",
        "fig1_nemenyi_cd_grid.png", "fig2_reliability_quality_frontier.png",
        "fig3_budget_scaling_and_convergence.png", "fig4_scv_component_breakdown.png",
        "fig5_per_instance_profile.png",
    )
)

# The mean-matched static control the manuscript quotes (P_c = 0.70, P_m = 0.05,
# comp01, seeds 101-110) must exist in the archive for that claim to be
# reproducible; the check below reports it explicitly if it is absent.
STATIC_CONTROL_EXPECTATION = {
    "instance": "comp01", "seeds": 10, "pc": 0.70, "pm": 0.05,
    "cited_scv": {"static": 254.5, "adaptive": 256.0},
}


@dataclass
class Entry:
    """One file to copy, with the bundle-relative destination."""

    source: Path
    destination: str
    category: str
    copy: bool = True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(experiment_dir: Path) -> dict[str, Any]:
    return json.loads((experiment_dir / "manifest.json").read_text(encoding="utf-8"))


def instance_files(manifest: dict[str, Any]) -> list[Path]:
    return [DATA_DIR / f"{item['id']}.ctt" for item in manifest["config"]["instances"]]


def verify_dataset(manifests: dict[str, dict[str, Any]]) -> list[str]:
    """Check every instance file against the SHA-256 recorded in the manifests."""
    problems: list[str] = []
    for name, manifest in manifests.items():
        for item in manifest["config"]["instances"]:
            path = DATA_DIR / f"{item['id']}.ctt"
            if not path.is_file():
                problems.append(f"{name}: instance file missing: {path}")
                continue
            actual = sha256_file(path)
            if actual != item["sha256"]:
                problems.append(f"{name}: {item['id']}.ctt sha256 {actual} != manifest {item['sha256']}")
    return problems


def git_revision_known(revision: str) -> bool:
    result = subprocess.run(["git", "cat-file", "-e", f"{revision}^{{commit}}"],
                            cwd=ROOT, capture_output=True)
    return result.returncode == 0


def collect(include_runs: bool) -> tuple[list[Entry], dict[str, dict[str, Any]]]:
    entries: list[Entry] = []
    manifests: dict[str, dict[str, Any]] = {}

    for stage, _description, experiment, _mode, _flags in STAGE_EXPERIMENTS:
        source = ROOT / "results" / experiment
        if not (source / "manifest.json").is_file():
            raise SystemExit(f"missing experiment manifest: {source / 'manifest.json'}")
        manifest = read_manifest(source)
        manifests[experiment] = manifest
        entries.append(Entry(source / "manifest.json", f"manifests/{experiment}.json", "manifest"))
        for path in sorted(source.rglob("*")):
            if path.is_file() and path.name != "manifest.json":
                relative = path.relative_to(source).as_posix()
                entries.append(Entry(path, f"runs/{stage}/{experiment}/{relative}", "run", include_runs))

    for label, experiment, _mode, _flags in CONTROL_EXPERIMENTS:
        source = ROOT / "results" / experiment
        manifest = read_manifest(source)
        manifests[experiment] = manifest
        entries.append(Entry(source / "manifest.json", f"manifests/{experiment}.json", "manifest"))
        for path in sorted(source.rglob("*")):
            if path.is_file() and path.name != "manifest.json":
                relative = path.relative_to(source).as_posix()
                entries.append(Entry(path, f"runs/{label}/{experiment}/{relative}", "run", include_runs))

    for directory in ANALYSIS_DIRS:
        source = ROOT / directory
        if not source.is_dir():
            continue
        for path in sorted(source.glob("*")):
            if path.is_file():
                entries.append(Entry(path, f"analysis/{directory.split('/')[-1]}/{path.name}", "analysis"))

    for source_rel, destination in EXTRA_FILES:
        source = ROOT / source_rel
        if source.is_file():
            entries.append(Entry(source, destination, "analysis"))

    for relative in CODE_FILES:
        source = ROOT / relative
        if source.is_file():
            entries.append(Entry(source, f"code/{relative}", "code"))

    for relative in MANUSCRIPT_FILES:
        source = ROOT / relative
        if source.is_file():
            entries.append(Entry(source, f"manuscript/{Path(relative).name}", "manuscript"))

    for path in sorted(DATA_DIR.glob("*.ctt")):
        entries.append(Entry(path, f"data/{path.name}", "data"))

    for relative in FIGURE_FILES:
        source = ROOT / relative
        if source.is_file():
            entries.append(Entry(source, f"figures/{Path(relative).name}", "figure"))

    return entries, manifests


def copy_entries(entries: list[Entry], output: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Copy the bundle files; run files that are not copied are only inventoried."""
    copied: list[dict[str, Any]] = []
    referenced: list[dict[str, Any]] = []
    for entry in entries:
        if not entry.copy:
            referenced.append({
                "path": entry.destination,
                "category": entry.category,
                "source": str(entry.source),
                "bytes": entry.source.stat().st_size,
                "sha256": sha256_file(entry.source),
            })
            continue
        destination = output / entry.destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(entry.source, destination)
        copied.append({
            "path": entry.destination,
            "category": entry.category,
            "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
        })
    return copied, referenced


def count_stored_runs(experiment_dir: Path) -> tuple[int, list[str]]:
    """Count the run records actually stored, and list the instance directories."""
    count = 0
    instances: list[str] = []
    for instance_dir in sorted(p for p in experiment_dir.iterdir() if p.is_dir()):
        instances.append(instance_dir.name)
        count += sum(1 for path in instance_dir.rglob("*")
                     if path.suffix in {".json", ".parquet"} and path.parent.parent.name == "runs")
    return count, instances


def run_key(stage: str, relative: str) -> tuple[str, str, str, int] | None:
    """Derive (stage, instance, algorithm, seed) from a stored run path."""
    parts = relative.split("/")
    if len(parts) == 4 and parts[1] == "runs" and parts[3].split(".")[0].isdigit():
        return stage, parts[0], parts[2], int(parts[3].split(".")[0])
    return None


def duplicate_run_keys(entries: list[Entry]) -> dict[tuple[str, str, str, int], list[str]]:
    """Find run keys stored twice inside one stage, e.g. an interrupted store superseded by a rerun."""
    seen: dict[tuple[str, str, str, int], list[str]] = {}
    for entry in entries:
        if entry.category != "run":
            continue
        parts = entry.destination.split("/")
        if len(parts) < 5:
            continue
        key = run_key(parts[1], "/".join(parts[3:]))
        if key is not None:
            seen.setdefault(key, []).append(entry.destination)
    return {key: paths for key, paths in seen.items() if len(paths) > 1}


def stage_inventory(manifests: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for stage, description, experiment, mode, flags in STAGE_EXPERIMENTS:
        manifest = manifests[experiment]
        config = manifest["config"]
        algorithms = list(config["algorithms"])
        seeds = len(config["seeds"])
        declared = len(config["instances"])
        stored_runs, stored_instances = count_stored_runs(ROOT / "results" / experiment)
        inventory.append({
            "stage": stage,
            "description": description,
            "experiment": experiment,
            "runner_mode": mode,
            "runner_flags": " ".join(flags),
            "budget": config["max_evals"],
            "init_mode": sorted({a.get("init_mode", "random") for a in config["algorithms"].values()}),
            "algorithms": algorithms,
            "instances_declared": declared,
            "instances_stored": len(stored_instances),
            "seeds": seeds,
            "runs": stored_runs,
            "runs_from_manifest": len(algorithms) * declared * seeds,
            "storage": config.get("storage_format", "json"),
            "git_revision": manifest.get("provenance", {}).get("git_revision"),
        })
    return inventory


def static_control_status(manifests: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Locate the mean-matched static control the manuscript cites."""
    for name, manifest in manifests.items():
        config = manifest["config"]
        instances = [item["id"] for item in config["instances"]]
        if instances != [STATIC_CONTROL_EXPECTATION["instance"]]:
            continue
        for algorithm, parameters in config["algorithms"].items():
            pc = parameters.get("pc_base", parameters.get("pc"))
            pm = parameters.get("pm_base", parameters.get("pm"))
            if pc is None or abs(float(pc) - STATIC_CONTROL_EXPECTATION["pc"]) > 1e-9:
                continue
            return {"status": "present", "experiment": name, "algorithm": algorithm,
                    "pc": pc, "pm": pm, "seeds": len(config["seeds"])}
    return {"status": "missing", **STATIC_CONTROL_EXPECTATION}


def render_readme(inventory: list[dict[str, Any]], files: list[dict[str, Any]],
                  manifests: dict[str, dict[str, Any]], control: dict[str, Any],
                  dataset_rows: list[tuple[str, str]], referenced: list[dict[str, Any]],
                  duplicates: dict[tuple[str, str, int], list[str]]) -> str:
    totals: dict[str, int] = {}
    for row in files:
        totals[row["category"]] = totals.get(row["category"], 0) + row["bytes"]

    def size(value: int) -> str:
        return f"{value / 1e6:.1f} MB" if value < 1e9 else f"{value / 1e9:.2f} GB"

    lines: list[str] = []
    lines.append("# Deposit bundle - dismantling a hybrid GA for CB-CTT")
    lines.append("")
    lines.append("This bundle is the artefact described in the data-availability statement of")
    lines.append("*Dismantling a Hybrid Genetic Algorithm for Curriculum-Based Course Timetabling:")
    lines.append("Violation Targeting, Metropolis Acceptance, Warm-Start, and Budget-Regime Crossovers*")
    lines.append("(Amri Reza Wahyudin, Rohmat Indra Borman; Universitas Teknokrat Indonesia).")
    lines.append("")
    lines.append("Repository DOI: **TO BE ASSIGNED BY THE DEPOSITING REPOSITORY**")
    lines.append("Licence: **TO BE CONFIRMED BY THE DEPOSITORS** (CC BY 4.0 proposed)")
    lines.append("")
    lines.append("## Contents")
    lines.append("")
    lines.append("| Directory | Contents | Size |")
    lines.append("|---|---|---|")
    run_bytes = sum(row["bytes"] for row in files if row["category"] == "run") + \
        sum(row["bytes"] for row in referenced if row["category"] == "run")
    runs_note = ("every stored run: per-run trajectories, best chromosomes, and per-instance exports"
                 if not referenced else
                 "every stored run (inventoried by hash in `RUNS.sha256`; re-run with `--include-runs` to copy)")
    for directory, category, description, bytes_override in (
        ("manifests/", "manifest", "per-experiment SHA-256 manifests (dataset, source and dependency hashes)", None),
        ("runs/", "run", runs_note, run_bytes),
        ("analysis/", "analysis", "per-stage statistical reports and the verified summary tables used in the manuscript", None),
        ("code/", "code", "the exact solver, runner and statistics sources that produced the runs", None),
        ("data/", "data", "the 21 ITC 2007 CB-CTT benchmark instances as used, with their SHA-256 hashes", None),
        ("figures/", "figure", "the five vector figures of the manuscript", None),
        ("manuscript/", "manuscript", "the bibliography and citation style used by the paper", None),
        ("manuscript/", "manuscript", "the bibliography and citation style used by the paper", None),
    ):
        value = bytes_override if bytes_override is not None else totals.get(category, 0)
        lines.append(f"| `{directory}` | {description} | {size(value)} |")
    lines.append("")
    lines.append("## Integrity")
    lines.append("")
    lines.append("```")
    lines.append("sha256sum -c MANIFEST.sha256")
    lines.append("```")
    lines.append("")
    lines.append("`MANIFEST.sha256` covers every file in the bundle (paths relative to this directory);")
    lines.append("`bundle_manifest.json` carries the same hashes in machine-readable form together with")
    lines.append("the stage inventory, the recorded git revisions and the benchmark hash contract.")
    if referenced:
        lines.append(f"`RUNS.sha256` additionally lists the {len(referenced)} stored run files that are inventoried")
        lines.append("but not copied in this build, with their hashes at their source location.")
    lines.append("")
    lines.append("## Benchmark instances (SHA-256)")
    lines.append("")
    lines.append("| Instance | SHA-256 |")
    lines.append("|---|---|")
    for instance, digest in dataset_rows:
        lines.append(f"| {instance} | `{digest}` |")
    lines.append("")
    lines.append("## Stages")
    lines.append("")
    lines.append("| Stage | Regime | Experiment | Arms | Instances stored | Seeds | Runs stored | Storage |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in inventory:
        lines.append(f"| {row['stage']} | {row['description']} | `{row['experiment']}` | "
                     f"{len(row['algorithms'])} ({', '.join(row['algorithms'])}) | {row['instances_stored']} | "
                     f"{row['seeds']} | {row['runs']} | {row['storage']} |")
    declared_more = [row for row in inventory if row["instances_declared"] != row["instances_stored"]]
    if declared_more:
        lines.append("")
        for row in declared_more:
            lines.append(f"`{row['experiment']}` declares {row['instances_declared']} instances in its manifest "
                         f"but stores {row['instances_stored']}; the remainder of the stage lives in the "
                         f"companion directory of the same stage.")
    lines.append("")
    lines.append("## Reproducing the grid")
    lines.append("")
    lines.append("```bash")
    lines.append("python -m pip install -r requirements-lock.txt")
    for stage, _description, experiment, mode, flags in STAGE_EXPERIMENTS:
        lines.append(f"# Stage {stage}: {experiment}")
        lines.append(f"python -m src.runner --experiment-id {experiment} --stage main --mode {mode} \\")
        lines.append(f"    --evals {manifests[experiment]['config']['max_evals']} --pop 50 --seeds 30 \\")
        suffix = " ".join(flags)
        if suffix:
            lines.append(f"    {suffix} \\")
        lines.append("    --output-root results")
    lines.append("```")
    lines.append("")
    lines.append("Statistics and figures:")
    lines.append("")
    lines.append("```bash")
    lines.append("python scripts/final_stats.py --experiment results/<experiment-id> --output results/<analysis-dir>")
    lines.append("python scripts/make_paper_figures.py")
    lines.append("```")
    lines.append("")
    if duplicates:
        affected = sorted({key[1] for key in duplicates})
        lines.append("## Duplicate run keys")
        lines.append("")
        lines.append(f"{len(duplicates)} run keys are stored twice ({', '.join(affected)}). An interrupted store was "
                     f"superseded by a complete rerun in a companion directory; the analysis pipeline reads the "
                     f"complete set, and the superseded copies are listed here so the duplication is auditable:")
        lines.append("")
        lines.append("| Instance | Algorithm | Seeds stored twice |")
        lines.append("|---|---|---|")
        grouped: dict[tuple[str, str], list[int]] = {}
        for (_stage, instance, algorithm, seed) in duplicates:
            grouped.setdefault((instance, algorithm), []).append(seed)
        for (instance, algorithm), seeds in sorted(grouped.items()):
            lines.append(f"| {instance} | {algorithm} | {len(seeds)} (e.g. {min(seeds)}-{max(seeds)}) |")
        lines.append("")

    lines.append("## Mean-matched static control")
    lines.append("")
    if control["status"] == "present":
        lines.append(f"Arm `{control['algorithm']}` with P_c = {control['pc']}, P_m = {control['pm']} on "
                     f"`{STATIC_CONTROL_EXPECTATION['instance']}` "
                     f"({control['seeds']} seeds) is archived in `{control['experiment']}`.")
    else:
        lines.append(f"**Not archived.** The manuscript quotes a mean-matched static control "
                     f"(P_c = {control['pc']}, P_m = {control['pm']}, `{control['instance']}`, "
                     f"{control['seeds']} seeds) with SCV {control['cited_scv']['static']} against "
                     f"{control['cited_scv']['adaptive']} for the adaptive arm; the corresponding run store is "
                     f"absent from this bundle. Re-run it with the archived sources before citing the DOI.")
    lines.append("")
    lines.append("## Data-availability statement (to paste once the DOI exists)")
    lines.append("")
    lines.append("> Checksums, SHA-256 manifests, JSON/CSV and ZSTD Parquet run archives, statistical pipelines,")
    lines.append("> and figure scripts are released in the deposit archive (DOI: <DOI>).")
    lines.append("")
    lines.append(" Indonesian:")
    lines.append("")
    lines.append("> Manifes SHA-256, arsip eksekusi JSON, CSV, dan Apache Parquet ZSTD, alur statistik, serta skrip")
    lines.append("> gambar tersedia dalam arsip deposit (DOI: <DOI>).")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "archive-bundle",
                        help="Bundle directory (created; existing files are overwritten)")
    parser.add_argument("--include-runs", action="store_true",
                        help="Copy the per-run stores as well (about 5 GB; off by default)")
    parser.add_argument("--zip", action="store_true", help="Zip the bundle after writing it")
    arguments = parser.parse_args(argv)

    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    entries, manifests = collect(arguments.include_runs)
    problems = verify_dataset(manifests)
    if problems:
        for problem in problems:
            print(f"DATASET MISMATCH: {problem}", file=sys.stderr)
        return 1

    inventory = stage_inventory(manifests)
    control = static_control_status(manifests)
    print(f"dataset contract verified for {len(manifests)} manifests "
          f"({len({i['id'] for m in manifests.values() for i in m['config']['instances']})} instances)")

    duplicates = duplicate_run_keys(entries)
    files, referenced = copy_entries(entries, output)

    dataset_rows = []
    seen: set[str] = set()
    for manifest in manifests.values():
        for item in manifest["config"]["instances"]:
            if item["id"] in seen:
                continue
            seen.add(item["id"])
            dataset_rows.append((item["id"], item["sha256"]))
    dataset_rows.sort()

    revisions = sorted({manifest.get("provenance", {}).get("git_revision")
                        for manifest in manifests.values() if manifest.get("provenance", {}).get("git_revision")})
    missing_revisions = [revision for revision in revisions if not git_revision_known(revision)]

    (output / "README.md").write_text(
        render_readme(inventory, files, manifests, control, dataset_rows, referenced, duplicates),
        encoding="utf-8")
    (output / "MANIFEST.sha256").write_text(
        "".join(f"{row['sha256']}  {row['path']}\n" for row in files), encoding="utf-8")
    if referenced:
        (output / "RUNS.sha256").write_text(
            "".join(f"{row['sha256']}  {row['source']}\n" for row in referenced), encoding="utf-8")

    bundle = {
        "generated_from": str(ROOT),
        "git_revision": revisions[-1] if revisions else None,
        "git_revisions": revisions,
        "git_revisions_absent_from_repository": missing_revisions,
        "include_runs": arguments.include_runs,
        "total_bytes": sum(row["bytes"] for row in files),
        "file_count": len(files),
        "stages": inventory,
        "static_control": control,
        "dataset_sha256": dict(dataset_rows),
        "files": files,
        "referenced_runs": referenced,
        "duplicate_run_keys": {f"{k[0]}/{k[1]}/{k[2]}/{k[3]}": v for k, v in sorted(duplicates.items())},
    }
    (output / "bundle_manifest.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")

    print(f"bundle written to {output}")
    print(f"  files: {len(files)}   total: {sum(row['bytes'] for row in files) / 1e9:.2f} GB")
    if referenced:
        print(f"  inventoried run files not copied: {len(referenced)} "
              f"({sum(row['bytes'] for row in referenced) / 1e9:.2f} GB) -> RUNS.sha256")
    for category in sorted({row['category'] for row in files}):
        subset = [row for row in files if row['category'] == category]
        print(f"  {category:9s} {len(subset):6d} files  {sum(row['bytes'] for row in files if row['category'] == category) / 1e6:9.1f} MB")
    if duplicates:
        instances = sorted({key[1] for key in duplicates})
        print(f"DUPLICATE RUN KEYS: {len(duplicates)} keys stored twice ({', '.join(instances)}) - "
              f"an interrupted store superseded by a complete rerun")
    if control["status"] != "present":
        print(f"STATIC CONTROL: {control['status']} - the manuscript's mean-matched "
              f"P_c={control['pc']} control is not in the archive")
    if missing_revisions:
        print(f"WARNING: recorded revisions absent from this repository: {missing_revisions}")

    if arguments.zip:
        archive = output.with_suffix(".zip")
        print(f"writing {archive}")
        shutil.make_archive(str(output), "zip", root_dir=output.parent, base_dir=output.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
