"""Shared DSATUR-based constructive warm-start for ITC 2007 CB-CTT (soft capacity)."""

from __future__ import annotations

from collections import defaultdict
import numpy as np

from src.problem import TimetablingProblem


def dsatur_soft_schedule(problem: TimetablingProblem, seed: int) -> np.ndarray:
    """Build a conflict-oriented initial schedule using DSATUR and greedy room matching.

    Room capacity excess is treated as a soft penalty per official ITC 2007 CB-CTT
    semantics: timeslot selection prioritizes teacher/curriculum/unavailability/slot
    feasibility, and room matching assigns the smallest fitting room first (or the
    largest remaining room to minimize overflow when all fitting rooms are taken).
    """
    rng = np.random.default_rng(int(seed))
    num_lectures = problem.total_lectures
    num_timeslots = problem.total_timeslots
    num_rooms = problem.num_rooms

    lec_courses = problem.lecture_courses.tolist()
    teachers = [int(problem.course_teachers[c]) for c in lec_courses]
    students = [int(problem.course_students[c]) for c in lec_courses]
    curricula = [problem.course_to_curricula[c] for c in lec_courses]
    unavail = [
        {t for t in range(num_timeslots) if problem.unavailable[c, t]}
        for c in lec_courses
    ]

    adj: list[set[int]] = [set() for _ in range(num_lectures)]
    by_teacher: dict[int, list[int]] = defaultdict(list)
    by_curriculum: dict[int, list[int]] = defaultdict(list)
    for i in range(num_lectures):
        by_teacher[teachers[i]].append(i)
        for q in curricula[i]:
            by_curriculum[q].append(i)
    for group in list(by_teacher.values()) + list(by_curriculum.values()):
        for i in group:
            adj[i].update(group)
    for i in range(num_lectures):
        adj[i].discard(i)

    slot_count = [0] * num_timeslots
    ts_assign = [-1] * num_lectures
    forbidden: list[set[int]] = [set(unavail[i]) for i in range(num_lectures)]
    unassigned = set(range(num_lectures))

    while unassigned:
        best_lec = max(
            unassigned,
            key=lambda i: (len(forbidden[i]), len(adj[i]), students[i], rng.random()),
        )
        unassigned.remove(best_lec)

        candidates = [
            t for t in range(num_timeslots)
            if t not in forbidden[best_lec] and slot_count[t] < num_rooms
        ]
        if not candidates:
            candidates = [t for t in range(num_timeslots) if t not in forbidden[best_lec]]
        if not candidates:
            candidates = [t for t in range(num_timeslots) if slot_count[t] < num_rooms]
        if not candidates:
            candidates = list(range(num_timeslots))

        chosen_ts = min(candidates, key=lambda t: (slot_count[t], rng.random()))
        ts_assign[best_lec] = chosen_ts
        slot_count[chosen_ts] += 1
        for nb in adj[best_lec]:
            if nb in unassigned:
                forbidden[nb].add(chosen_ts)

    by_timeslot: dict[int, list[int]] = defaultdict(list)
    for i, ts in enumerate(ts_assign):
        by_timeslot[ts].append(i)

    room_order = sorted(range(num_rooms), key=lambda r: int(problem.room_capacities[r]))
    chromosome = np.zeros(num_lectures, dtype=np.int32)
    for ts, lectures in by_timeslot.items():
        free = list(room_order)
        for lec in sorted(lectures, key=lambda idx: -students[idx]):
            fitting = [r for r in free if problem.room_capacities[r] >= students[lec]]
            if fitting:
                room = fitting[0]
                free.remove(room)
            elif free:
                # Largest remaining room minimizes soft capacity excess.
                room = free.pop()
            else:
                room = room_order[-1]
            chromosome[lec] = ts * num_rooms + room

    return chromosome


def shared_dsatur_pool(
    problem: TimetablingProblem,
    base_seed: int,
    pool_size: int = 50,
) -> list[np.ndarray]:
    """Generate a deterministic shared pool of DSATUR schedules for a given (problem, base_seed)."""
    pool: list[np.ndarray] = []
    for idx in range(pool_size):
        child_seed = int(np.random.SeedSequence([int(base_seed), idx]).generate_state(1, dtype=np.uint64)[0])
        pool.append(dsatur_soft_schedule(problem, child_seed))
    return pool
