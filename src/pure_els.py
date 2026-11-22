"""Pure Violation-Directed Elite Local Search (0/100 baseline without GA population)."""

from __future__ import annotations

import time
from typing import Any
import numpy as np

from src.constructive import shared_dsatur_pool
from src.problem import TimetablingProblem


class PureELS:
    """Single-trajectory first-improvement local search with violation-directed targeting."""

    def __init__(
        self,
        problem: TimetablingProblem,
        els_target: str = "violations",
        pool_refresh: int = 10,
        log_interval: int = 50,
        init_mode: str = "random",
        init_pool_size: int = 50,
        label: str = "Pure_ELS",
        max_evaluations: int = 25000,
        random_seed: int | None = None,
    ):
        if els_target not in {"violations", "random"}:
            raise ValueError("els_target must be 'violations' or 'random'")
        if init_mode not in {"random", "dsatur"}:
            raise ValueError("init_mode must be 'random' or 'dsatur'")
        self.problem = problem
        self.els_target = els_target
        self.pool_refresh = pool_refresh
        self.log_interval = log_interval
        self.init_mode = init_mode
        self.init_pool_size = init_pool_size
        self.label = label
        self.max_evaluations = max_evaluations
        self._random_seed = 0 if random_seed is None else int(random_seed)
        self.rng = np.random.default_rng(random_seed)
        self.eval_count = 0

    def _eval(self, chromosome: np.ndarray) -> tuple[int, int, int]:
        self.eval_count += 1
        return self.problem.evaluate(chromosome)

    def run(self) -> dict[str, Any]:
        """Run single-trajectory violation-directed local search until budget exhaustion."""
        start_time = time.time()
        self.eval_count = 0

        if self.init_mode == "dsatur":
            pool_n = min(self.init_pool_size, self.max_evaluations)
            init_pool = shared_dsatur_pool(self.problem, self._random_seed, pool_n)
            best_init = None
            fit_sum = 0.0
            for cand in init_pool:
                h, s, f = self._eval(cand)
                fit_sum += f
                if best_init is None or f < best_init[2]:
                    best_init = (h, s, f, cand)
            assert best_init is not None
            curr_hcv, curr_scv, curr_fit, curr_chrom = best_init
            curr_chrom = curr_chrom.copy()
            mean_init_fit = fit_sum / len(init_pool)
        else:
            curr_chrom = self.rng.integers(
                0, self.problem.total_slots, size=self.problem.total_lectures, dtype=np.int32
            )
            curr_hcv, curr_scv, curr_fit = self._eval(curr_chrom)
            mean_init_fit = float(curr_fit)

        best_chrom = curr_chrom.copy()
        best_hcv = int(curr_hcv)
        best_scv = int(curr_scv)
        best_fitness = int(curr_fit)

        iteration = 0
        history: list[dict[str, Any]] = [{
            "generation": 0,
            "evaluations": self.eval_count,
            "best_hcv": best_hcv,
            "best_scv": best_scv,
            "best_fitness": best_fitness,
            "mean_fitness": float(mean_init_fit),
        }]

        pool: list[int] = []
        step = 0
        while self.eval_count < self.max_evaluations:
            iteration += 1
            block_steps = min(self.log_interval, self.max_evaluations - self.eval_count)
            for _ in range(block_steps):
                if self.els_target == "random":
                    pool = []
                elif step % self.pool_refresh == 0:
                    conflicted = self.problem.get_conflicted_lectures(curr_chrom)
                    pool = conflicted if conflicted else self.problem.get_soft_violation_lectures(curr_chrom)

                if pool:
                    target_lec = int(self.rng.choice(pool))
                else:
                    target_lec = int(self.rng.integers(0, self.problem.total_lectures))

                candidate = curr_chrom.copy()
                if self.rng.random() < 0.5:
                    other = int(self.rng.integers(0, self.problem.total_lectures))
                    candidate[target_lec], candidate[other] = (
                        candidate[other],
                        candidate[target_lec],
                    )
                else:
                    candidate[target_lec] = self.rng.integers(0, self.problem.total_slots)

                cand_hcv, cand_scv, cand_fit = self._eval(candidate)
                if cand_fit < curr_fit:
                    curr_chrom = candidate
                    curr_hcv, curr_scv, curr_fit = cand_hcv, cand_scv, cand_fit
                    if curr_fit < best_fitness:
                        best_chrom = curr_chrom.copy()
                        best_hcv = int(curr_hcv)
                        best_scv = int(curr_scv)
                        best_fitness = int(curr_fit)
                step += 1

            history.append({
                "generation": iteration,
                "evaluations": self.eval_count,
                "best_hcv": best_hcv,
                "best_scv": best_scv,
                "best_fitness": best_fitness,
                "mean_fitness": float(curr_fit),
            })

        elapsed = time.time() - start_time
        return {
            "algorithm": self.label,
            "best_chromosome": best_chrom,
            "best_hcv": int(best_hcv),
            "best_scv": int(best_scv),
            "best_fitness": int(best_fitness),
            "total_evaluations": self.eval_count,
            "generations": iteration,
            "history": history,
            "runtime_seconds": elapsed,
        }
