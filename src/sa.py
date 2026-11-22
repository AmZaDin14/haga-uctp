"""
Simulated Annealing (SA) for University Course Timetabling (UCTP).
Implements a single-solution trajectory metaheuristic benchmark with strict evaluation budget accounting.
"""

from __future__ import annotations

import math
import time
from typing import Any
import numpy as np

from src.constructive import shared_dsatur_pool
from src.problem import TimetablingProblem


class SimulatedAnnealing:
    """Simulated Annealing solver for UCTP."""

    problem: TimetablingProblem
    t_init: float
    t_min: float
    cooling_rate: float
    steps_per_temp: int
    neighbor_mode: str
    pool_refresh: int
    init_mode: str
    init_pool_size: int
    label: str
    max_evaluations: int
    rng: np.random.Generator
    eval_count: int

    def __init__(
        self,
        problem: TimetablingProblem,
        t_init: float = 100.0,
        t_min: float = 0.001,
        cooling_rate: float = 0.995,
        steps_per_temp: int = 50,
        neighbor_mode: str = "random",
        pool_refresh: int = 10,
        init_mode: str = "random",
        init_pool_size: int = 50,
        label: str = "Simulated_Annealing",
        max_evaluations: int = 25000,
        random_seed: int | None = None,
    ):
        if neighbor_mode not in {"random", "violations"}:
            raise ValueError("neighbor_mode must be 'random' or 'violations'")
        if init_mode not in {"random", "dsatur"}:
            raise ValueError("init_mode must be 'random' or 'dsatur'")
        self.problem = problem
        self.t_init = t_init
        self.t_min = t_min
        self.cooling_rate = cooling_rate
        self.steps_per_temp = steps_per_temp
        self.neighbor_mode = neighbor_mode
        self.pool_refresh = pool_refresh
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

    def generate_neighbor(self, current: np.ndarray) -> np.ndarray:
        """Perturb solution by reassigning a random lecture or swapping two lectures."""
        neighbor = current.copy()
        if self.rng.random() < 0.70:
            # Reassign single lecture to a random slot
            gene_idx = int(self.rng.integers(0, self.problem.total_lectures))
            neighbor[gene_idx] = int(self.rng.integers(0, self.problem.total_slots))
        else:
            # Swap two lecture assignments
            pair = [int(x) for x in self.rng.choice(self.problem.total_lectures, size=2, replace=False).tolist()]
            idx1, idx2 = pair[0], pair[1]
            neighbor[idx1], neighbor[idx2] = neighbor[idx2], neighbor[idx1]
        return neighbor

    def generate_targeted_neighbor(self, current: np.ndarray, pool: list[int]) -> np.ndarray:
        """Perturb a lecture from the violation pool using 50/50 swap or reassignment."""
        target_lec = (
            int(self.rng.choice(pool))
            if pool
            else int(self.rng.integers(0, self.problem.total_lectures))
        )
        neighbor = current.copy()
        if self.rng.random() < 0.5:
            other = int(self.rng.integers(0, self.problem.total_lectures))
            neighbor[target_lec], neighbor[other] = neighbor[other], neighbor[target_lec]
        else:
            neighbor[target_lec] = int(self.rng.integers(0, self.problem.total_slots))
        return neighbor

    def run(self) -> dict[str, Any]:
        """Execute Simulated Annealing until evaluation quota B_max is exhausted."""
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
            c_hcv, c_scv, c_fit, best_init_chrom = best_init
            current_state = best_init_chrom.copy()
            init_mean_fit = fit_sum / len(init_pool)
        else:
            # Initialize random solution
            current_state = self.rng.integers(
                0, self.problem.total_slots, size=self.problem.total_lectures
            )
            c_hcv, c_scv, c_fit = self._eval(current_state)
            init_mean_fit = float(c_fit)

        best_state: np.ndarray = current_state.copy()
        best_hcv: int = int(c_hcv)
        best_scv: int = int(c_scv)
        best_fitness: int = int(c_fit)

        history: list[dict[str, Any]] = [{
            "generation": 0,
            "evaluations": self.eval_count,
            "best_hcv": best_hcv,
            "best_scv": best_scv,
            "best_fitness": best_fitness,
            "mean_fitness": float(init_mean_fit),
            "temperature": float(self.t_init),
        }]

        t = self.t_init
        iteration = 0
        step = 0
        target_pool: list[int] = []

        while self.eval_count < self.max_evaluations:
            iteration += 1

            for _ in range(self.steps_per_temp):
                if self.eval_count >= self.max_evaluations:
                    break

                if self.neighbor_mode == "violations":
                    if step % self.pool_refresh == 0:
                        conflicted = self.problem.get_conflicted_lectures(current_state)
                        target_pool = (
                            conflicted
                            if conflicted
                            else self.problem.get_soft_violation_lectures(current_state)
                        )
                    candidate = self.generate_targeted_neighbor(current_state, target_pool)
                else:
                    candidate = self.generate_neighbor(current_state)
                step += 1

                h_new, s_new, f_new = self._eval(candidate)
                delta = f_new - c_fit

                accept = False
                if delta <= 0:
                    accept = True
                else:
                    p_accept = math.exp(-min(delta / max(t, 1e-8), 50.0))
                    if self.rng.random() < p_accept:
                        accept = True

                if accept:
                    current_state = candidate
                    c_hcv = h_new
                    c_scv = s_new
                    c_fit = f_new

                    if c_fit < best_fitness:
                        best_state = current_state.copy()
                        best_hcv = int(c_hcv)
                        best_scv = int(c_scv)
                        best_fitness = int(c_fit)

            # Cool down
            t = max(self.t_min, t * self.cooling_rate)

            history.append({
                "generation": iteration,
                "evaluations": self.eval_count,
                "best_hcv": best_hcv,
                "best_scv": best_scv,
                "best_fitness": best_fitness,
                "mean_fitness": float(c_fit),
                "temperature": float(t),
            })

        elapsed = time.time() - start_time

        return {
            "algorithm": self.label,
            "best_chromosome": best_state,
            "best_hcv": int(best_hcv),
            "best_scv": int(best_scv),
            "best_fitness": int(best_fitness),
            "total_evaluations": self.eval_count,
            "generations": iteration,
            "history": history,
            "runtime_seconds": elapsed,
        }
