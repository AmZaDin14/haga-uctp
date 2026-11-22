"""Tests for optimized evaluator, DSATUR warm-start, Pure_ELS, and Targeted_SA."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.canonical_ga import CanonicalGA
from src.constructive import dsatur_soft_schedule, shared_dsatur_pool
from src.experiment_store import ExperimentStore
from src.haga import HAGA
from src.loader import parse_ctt
from src.problem import HARD_CONSTRAINT_WEIGHT, TimetablingProblem
from src.pure_els import PureELS
from src.runner import _manifest, _parameters, _run_one
from src.sa import SimulatedAnnealing
from src.validator import validate_solution


class FastEvaluatorConformanceTests(unittest.TestCase):
    def test_matches_validator_on_random_and_edge_schedules(self) -> None:
        instance = parse_ctt("data/itc2007/comp07.ctt")
        problem = TimetablingProblem(instance)
        rng = np.random.default_rng(7)
        # Include all-zero collision stress case + random schedules
        schedules = [np.zeros(problem.total_lectures, dtype=np.int32)]
        schedules.extend(
            rng.integers(0, problem.total_slots, size=problem.total_lectures, dtype=np.int32)
            for _ in range(15)
        )
        for chrom in schedules:
            hcv, scv, fit = problem.evaluate(chrom)
            audit = validate_solution(instance, chrom)
            self.assertEqual(hcv, audit["hcv"])
            self.assertEqual(scv, audit["scv"])
            self.assertEqual(fit, HARD_CONSTRAINT_WEIGHT * audit["hcv"] + audit["scv"])

    def test_targeting_helpers_identify_hard_and_soft_violations(self) -> None:
        instance = parse_ctt("data/itc2007/comp01.ctt")
        problem = TimetablingProblem(instance)
        # All-zero schedule definitely has room/teacher/curriculum conflicts
        zero = np.zeros(problem.total_lectures, dtype=np.int32)
        self.assertEqual(problem.get_conflicted_lectures(zero), list(range(problem.total_lectures)))

        # DSATUR schedule should be feasible with empty hard-conflict pool
        sched = dsatur_soft_schedule(problem, seed=101)
        self.assertEqual(problem.get_conflicted_lectures(sched), [])
        soft_pool = problem.get_soft_violation_lectures(sched)
        self.assertIsInstance(soft_pool, list)
        self.assertTrue(all(0 <= i < problem.total_lectures for i in soft_pool))


class ConstructiveWarmStartTests(unittest.TestCase):
    def test_dsatur_reaches_zero_hcv_on_hard_instances(self) -> None:
        for name in ("comp01", "comp05", "comp07", "comp12"):
            instance = parse_ctt(f"data/itc2007/{name}.ctt")
            problem = TimetablingProblem(instance)
            pool = shared_dsatur_pool(problem, base_seed=101, pool_size=5)
            hcvs = [problem.evaluate(ch)[0] for ch in pool]
            self.assertIn(0, hcvs, f"DSATUR failed to find HCV=0 on {name}")

    def test_shared_dsatur_pool_is_deterministic(self) -> None:
        problem = TimetablingProblem(parse_ctt("data/itc2007/comp01.ctt"))
        p1 = shared_dsatur_pool(problem, base_seed=105, pool_size=6)
        p2 = shared_dsatur_pool(problem, base_seed=105, pool_size=6)
        for a, b in zip(p1, p2):
            self.assertTrue(np.array_equal(a, b))


class NewArmsAndWarmStartExecutionTests(unittest.TestCase):
    def _verify_store_roundtrip(self, algorithm: str, init_mode: str, budget: int = 200) -> None:
        ctt_path = Path("data/itc2007/comp01.ctt").resolve()
        params = _parameters(algorithm, pop_size=20, budget=budget, init_mode=init_mode)
        manifest = {
            "schema_version": 1,
            "experiment_id": f"test-{algorithm}-{init_mode}",
            "stage": "smoke",
            "config": {
                "instances": [{"id": "comp01", "path": str(ctt_path), "sha256": "dummy"}],
                "algorithms": {algorithm: params},
                "seeds": [101],
                "max_evals": budget,
                "pop_size": 20,
            },
            "provenance": {"git_revision": "test"},
        }
        record = _run_one("comp01", str(ctt_path), algorithm, 101, params)
        with tempfile.TemporaryDirectory() as tmpdir:
            with ExperimentStore(Path(tmpdir), manifest) as store:
                store.save(record)
                loaded = store.load("comp01", algorithm, 101)
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(loaded["summary"]["evaluations"], budget)
                if init_mode == "dsatur":
                    self.assertEqual(loaded["history"][0]["evaluations"], 20)

    def test_pure_els_and_targeted_sa_store_compliance(self) -> None:
        for algo in ("Pure_ELS", "Targeted_SA"):
            for mode in ("random", "dsatur"):
                self._verify_store_roundtrip(algo, mode, budget=250)

    def test_ga_arms_dsatur_budget_parity(self) -> None:
        for algo in ("Canonical_GA", "HAGA", "GA_ELS"):
            self._verify_store_roundtrip(algo, "dsatur", budget=200)

    def test_runner_parameter_mapping(self) -> None:
        p_els = _parameters("Pure_ELS", 50, 50_000)
        self.assertEqual(p_els["label"], "Pure_ELS")
        self.assertEqual(p_els["els_target"], "violations")

        p_tsa = _parameters("Targeted_SA", 50, 50_000)
        self.assertEqual(p_tsa["label"], "Targeted_SA")
        self.assertEqual(p_tsa["neighbor_mode"], "violations")

        p_sa = _parameters("Simulated_Annealing", 50, 50_000)
        self.assertEqual(p_sa["label"], "Simulated_Annealing")
        self.assertEqual(p_sa["neighbor_mode"], "random")


if __name__ == "__main__":
    unittest.main()
