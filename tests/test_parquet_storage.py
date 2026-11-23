"""Tests for opt-in ZSTD Parquet storage across store, exports, validator, and stats."""

from __future__ import annotations

from copy import deepcopy
import errno
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.final_stats import collect, load_instances
from src.benchmark_analysis import aggregate_results, export_instance
from src.experiment_store import ExperimentStore
from src.runner import _parameters, _run_one
from src.validator import load_and_validate_run


class ParquetExperimentStoreTests(unittest.TestCase):
    def _manifest(self, root: Path, storage_format: str = "parquet") -> dict:
        return {
            "schema_version": 1,
            "experiment_id": "parquet-regression",
            "stage": "smoke",
            "config": {
                "instances": [{
                    "id": "tiny",
                    "path": str(root.parent / "tiny.ctt"),
                    "sha256": "0" * 64,
                }],
                "algorithms": {"HAGA": {"pop_size": 2, "max_evaluations": 4}},
                "seeds": [7],
                "max_evals": 4,
                "pop_size": 2,
                "storage_format": storage_format,
            },
            "provenance": {"fixture": "parquet-test"},
        }

    @staticmethod
    def _record() -> dict:
        identity = {"instance": "tiny", "algorithm": "HAGA", "seed": 7}
        return {
            "schema_version": 1,
            **identity,
            "summary": {
                **identity,
                "best_hcv": 0,
                "best_scv": 3,
                "best_fitness": 3,
                "feasible": 1,
                "evaluations": 4,
                "generations": 1,
                "runtime_seconds": 0.125,
            },
            "best_chromosome": [0, 1],
            "history": [
                {
                    **identity,
                    "generation": 0,
                    "evaluations": 2,
                    "best_hcv": 1,
                    "best_scv": 5,
                    "best_fitness": 100005,
                    "mean_fitness": 1200.0,
                    "h_norm": 0.5,
                    "pc": 0.8,
                    "pm": 0.1,
                },
                {
                    **identity,
                    "generation": 1,
                    "evaluations": 4,
                    "best_hcv": 0,
                    "best_scv": 3,
                    "best_fitness": 3,
                    "mean_fitness": 3.5,
                    "h_norm": 0.25,
                    "pc": 0.8,
                    "pm": 0.1,
                },
            ],
        }

    def test_parquet_roundtrip_immutability_and_corruption_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "exp"
            manifest = self._manifest(root)
            record = self._record()
            pq_path = root / "tiny" / "runs" / "HAGA" / "7.parquet"

            with ExperimentStore(root, manifest) as store:
                self.assertIsNone(store.load("tiny", "HAGA", 7))
                store.fail("tiny", "HAGA", 7, "transient failure")
                self.assertTrue(pq_path.with_suffix(".failed.json").is_file())
                store.save(record)
                self.assertTrue(pq_path.is_file())
                self.assertFalse(pq_path.with_suffix(".failed.json").exists())
                self.assertEqual(store.load("tiny", "HAGA", 7), record)

                with self.assertRaises(FileExistsError):
                    store.save(record)

            # Reopen and footer-only metadata read
            with ExperimentStore(root, deepcopy(manifest)) as store:
                self.assertEqual(store.load("tiny", "HAGA", 7), record)
            meta = ExperimentStore.read_run_metadata(pq_path)
            self.assertEqual(meta["summary"], record["summary"])
            self.assertEqual(meta["best_chromosome"], record["best_chromosome"])

            # Manifest storage_format mismatch rejected
            wrong = deepcopy(manifest)
            wrong["config"]["storage_format"] = "json"
            with self.assertRaisesRegex(ValueError, "manifest"):
                with ExperimentStore(root, wrong):
                    pass

            # Corrupt parquet bytes are treated as cache miss and rerunnable
            with ExperimentStore(root, manifest) as store:
                pq_path.write_bytes(b"PAR1truncated")
                self.assertIsNone(store.load("tiny", "HAGA", 7))
                store.save(record)
                self.assertEqual(store.load("tiny", "HAGA", 7), record)

                # PermissionError / EIO still propagate
                for error in (PermissionError(errno.EACCES, "denied"), OSError(errno.EIO, "io")):
                    with patch("pathlib.Path.open", side_effect=error):
                        with self.assertRaises(type(error)):
                            store.load("tiny", "HAGA", 7)

    def test_invalid_storage_format_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "exp"
            with self.assertRaisesRegex(ValueError, "storage_format"):
                ExperimentStore(root, self._manifest(root, storage_format="feather"))


class ParquetExportAndPipelineTests(unittest.TestCase):
    def test_benchmark_analysis_parquet_exports(self) -> None:
        instances = ["comp01", "comp07"]
        algorithms = ["Pure_ELS", "Targeted_SA", "GA_ELS"]
        seeds = [101, 102, 103]
        summary = pd.DataFrame([
            {
                "instance": inst, "algorithm": algo, "seed": seed,
                "best_hcv": 0, "best_scv": val, "best_fitness": val,
                "feasible": 1, "evaluations": 200, "generations": 2,
                "runtime_seconds": 0.1,
            }
            for inst in instances for algo in algorithms
            for seed, val in zip(seeds, [10, 20, 30])
        ])
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            inst_dir = base / "comp01"
            inst_sum = summary[summary["instance"] == "comp01"].copy()
            inst_hist = pd.DataFrame([
                {"instance": "comp01", "algorithm": algo, "seed": seed, "evaluations": 200, "best_fitness": 20}
                for algo in algorithms for seed in seeds
            ])
            export_instance(inst_sum, inst_hist, inst_dir, export_format="parquet")
            self.assertTrue((inst_dir / "experiment_summary.parquet").is_file())
            self.assertTrue((inst_dir / "experiment_convergence.parquet").is_file())
            self.assertFalse((inst_dir / "experiment_summary.csv").exists())
            self.assertFalse((inst_dir / "experiment_convergence.csv").exists())
            self.assertTrue((inst_dir / "convergence.png").is_file())
            self.assertTrue((inst_dir / "boxplot.png").is_file())

            agg_dir = base / "agg"
            aggregate_results(summary, instances, algorithms, seeds, agg_dir, inferential=True, export_format="parquet")
            self.assertTrue((agg_dir / "experiment_summary.parquet").is_file())
            self.assertTrue((agg_dir / "per_instance_algorithm_summary.parquet").is_file())
            self.assertTrue((agg_dir / "instance_fitness_medians.parquet").is_file())
            self.assertTrue((agg_dir / "analysis.json").is_file())
            self.assertFalse((agg_dir / "experiment_summary.csv").exists())

            med_df = pd.read_parquet(agg_dir / "instance_fitness_medians.parquet", use_threads=False)
            self.assertEqual(med_df.shape, (2, 3))
            self.assertTrue((med_df == 20.0).all().all())

    def test_bit_identical_run_validator_and_stats_parity(self) -> None:
        ctt_path = Path("data/itc2007/comp01.ctt").resolve()
        params = _parameters("Pure_ELS", pop_size=50, budget=2000, init_mode="dsatur")
        record = _run_one("comp01", str(ctt_path), "Pure_ELS", 101, params)

        with tempfile.TemporaryDirectory() as tmpdir:
            root_json = Path(tmpdir) / "json_run"
            root_pq = Path(tmpdir) / "pq_run"

            def make_manifest(exp_id: str, fmt: str) -> dict:
                cfg = {
                    "instances": [{"id": "comp01", "path": str(ctt_path), "sha256": "dummy"}],
                    "algorithms": {"Pure_ELS": params},
                    "seeds": [101],
                    "max_evals": 2000,
                    "pop_size": 50,
                }
                if fmt != "json":
                    cfg["storage_format"] = fmt
                return {
                    "schema_version": 1,
                    "experiment_id": exp_id,
                    "stage": "smoke",
                    "config": cfg,
                    "provenance": {"git_revision": "test"},
                }

            with ExperimentStore(root_json, make_manifest("j", "json")) as s_json:
                s_json.save(record)
                loaded_json = s_json.load("comp01", "Pure_ELS", 101)
            with ExperimentStore(root_pq, make_manifest("p", "parquet")) as s_pq:
                s_pq.save(record)
                loaded_pq = s_pq.load("comp01", "Pure_ELS", 101)

            self.assertEqual(loaded_json, loaded_pq)

            json_file = root_json / "comp01" / "runs" / "Pure_ELS" / "101.json"
            pq_file = root_pq / "comp01" / "runs" / "Pure_ELS" / "101.parquet"
            self.assertLess(pq_file.stat().st_size, json_file.stat().st_size)

            audit_json = load_and_validate_run(ctt_path, json_file)
            audit_pq = load_and_validate_run(ctt_path, pq_file)
            self.assertEqual(audit_json, audit_pq)

            instances = load_instances()
            df_json = collect([str(json_file)], instances)
            df_pq = collect([str(pq_file)], instances)
            pd.testing.assert_frame_equal(df_json, df_pq)


if __name__ == "__main__":
    unittest.main()
