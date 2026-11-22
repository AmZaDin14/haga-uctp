"""
ITC 2007 Curriculum-based Course Timetabling (CB-CTT) Constraint Evaluator.
Computes Hard Constraint Violations (HCV), Soft Constraint Violations (SCV),
and composite fitness with budget tracking.
"""

from typing import Dict, List, Set, Tuple
import numpy as np

from src.loader import ProblemInstance

HARD_CONSTRAINT_WEIGHT: int = 100_000


class TimetablingProblem:
    def __init__(self, instance: ProblemInstance):
        self.instance = instance
        self.num_courses = instance.num_courses
        self.num_rooms = instance.num_rooms
        self.num_days = instance.num_days
        self.periods_per_day = instance.periods_per_day
        self.total_timeslots = instance.total_timeslots
        self.total_slots = instance.total_slots
        self.total_lectures = instance.total_lectures

        # Precompute lookup arrays
        self.lecture_courses = np.array(instance.lecture_to_course, dtype=np.int32)
        
        course_names = list(instance.courses.keys())
        self.course_students = np.zeros(self.num_courses, dtype=np.int32)
        self.course_min_days = np.zeros(self.num_courses, dtype=np.int32)
        self.course_teachers = np.zeros(self.num_courses, dtype=np.int32)
        
        teacher_names = list(set(c.teacher for c in instance.courses.values()))
        teacher_to_idx = {t: i for i, t in enumerate(teacher_names)}
        
        for c_id, course in instance.courses.items():
            idx = instance.course_id_to_idx[c_id]
            self.course_students[idx] = course.num_students
            self.course_min_days[idx] = course.min_working_days
            self.course_teachers[idx] = teacher_to_idx[course.teacher]

        self.room_capacities = np.array([r.capacity for r in instance.rooms], dtype=np.int32)

        # Unavailability table: [num_courses, total_timeslots]
        self.unavailable = np.zeros((self.num_courses, self.total_timeslots), dtype=bool)
        for c_id, day, period in instance.unavailability:
            c_idx = instance.course_id_to_idx[c_id]
            t_idx = day * self.periods_per_day + period
            if 0 <= t_idx < self.total_timeslots:
                self.unavailable[c_idx, t_idx] = True

        # Teacher conflict matrix: [num_courses, num_courses]
        self.teacher_conflict = np.zeros((self.num_courses, self.num_courses), dtype=bool)
        for i in range(self.num_courses):
            for j in range(self.num_courses):
                if i != j and self.course_teachers[i] == self.course_teachers[j]:
                    self.teacher_conflict[i, j] = True

        # Curriculum membership: [num_curricula, num_courses]
        self.num_curricula = len(instance.curricula)
        self.curriculum_courses: List[List[int]] = []
        self.course_to_curricula: List[List[int]] = [[] for _ in range(self.num_courses)]
        
        for curr_idx, (curr_id, c_list) in enumerate(instance.curricula.items()):
            c_indices = [instance.course_id_to_idx[c] for c in c_list if c in instance.course_id_to_idx]
            self.curriculum_courses.append(c_indices)
            for c_idx in c_indices:
                self.course_to_curricula[c_idx].append(curr_idx)

        # Curriculum conflict matrix: [num_courses, num_courses]
        self.curriculum_conflict = np.zeros((self.num_courses, self.num_courses), dtype=bool)
        for c_indices in self.curriculum_courses:
            for i in c_indices:
                for j in c_indices:
                    if i != j:
                        self.curriculum_conflict[i, j] = True

        # Precomputed Python lookup tables and bitmasks for fast exact evaluation
        self._e = self.total_lectures
        self._r = self.num_rooms
        self._t = self.total_timeslots
        self._d = self.num_days
        self._p = self.periods_per_day
        self._c = self.num_courses
        self._q = self.num_curricula
        self._qd = self._q * self._d

        self._lec_course: List[int] = self.lecture_courses.tolist()
        self._lec_teacher_mul_t: List[int] = [
            int(self.course_teachers[c]) * self._t for c in self._lec_course
        ]
        self._lec_course_mul_t: List[int] = [c * self._t for c in self._lec_course]
        self._lec_students: List[int] = [int(self.course_students[c]) for c in self._lec_course]
        self._room_caps: List[int] = self.room_capacities.tolist()
        self._course_min_days: List[int] = self.course_min_days.tolist()

        self._unavail_flat: List[bool] = [
            bool(self.unavailable[c, t]) for c in range(self._c) for t in range(self._t)
        ]

        curr_sets = [set(ci) for ci in self.curriculum_courses]
        lec_currs = [
            tuple(q for q, cset in enumerate(curr_sets) if c in cset)
            for c in self._lec_course
        ]
        self._lec_currs_mul_t: List[Tuple[int, ...]] = [
            tuple(q * self._t for q in cs) for cs in lec_currs
        ]
        self._lec_currs_mul_d: List[Tuple[int, ...]] = [
            tuple(q * self._d for q in cs) for cs in lec_currs
        ]
        self._total_curr_memberships: int = sum(len(cs) for cs in lec_currs)

        self._ts_to_day: List[int] = [ts // self._p for ts in range(self._t)]
        self._ts_to_pbit: List[int] = [1 << (ts % self._p) for ts in range(self._t)]
        self._room_bits: List[int] = [1 << r for r in range(self._r)]
        self._day_bits: List[int] = [1 << d for d in range(self._d)]

    @staticmethod
    def _to_int_list(chromosome: np.ndarray | List[int]) -> List[int]:
        if isinstance(chromosome, np.ndarray):
            return chromosome.tolist()
        if isinstance(chromosome, list) and (not chromosome or type(chromosome[0]) is int):
            return chromosome
        return [int(x) for x in chromosome]

    def decode(self, chromosome: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convert 1D chromosome to (timeslots, rooms)."""
        timeslots = chromosome // self.num_rooms
        rooms = chromosome % self.num_rooms
        return timeslots, rooms

    def evaluate(self, chromosome: np.ndarray | List[int]) -> Tuple[int, int, int]:
        """
        Evaluate chromosome and return (HCV, SCV, composite_fitness).
        composite_fitness = HARD_CONSTRAINT_WEIGHT * HCV + SCV (Strict Feasibility Dominance)
        """
        chrom_list = self._to_int_list(chromosome)
        e_count = self._e
        num_rooms = self._r

        # 1. Room occupancy: at most 1 lecture per (timeslot, room)
        hcv = e_count - len(set(chrom_list))

        lec_course = self._lec_course
        lec_t_mul_t = self._lec_teacher_mul_t
        lec_c_mul_t = self._lec_course_mul_t
        lec_students = self._lec_students
        room_caps = self._room_caps
        unavail_flat = self._unavail_flat
        lec_currs_mul_t = self._lec_currs_mul_t
        lec_currs_mul_d = self._lec_currs_mul_d
        ts_to_day = self._ts_to_day
        ts_to_pbit = self._ts_to_pbit
        room_bits = self._room_bits
        day_bits = self._day_bits

        teacher_keys: Set[int] = set()
        curr_ts_keys: Set[int] = set()
        course_day_mask = [0] * self._c
        course_room_mask = [0] * self._c
        curr_day_mask = [0] * self._qd

        scv = 0
        for i, slot in enumerate(chrom_list):
            ts = slot // num_rooms
            r = slot - ts * num_rooms
            c = lec_course[i]

            teacher_keys.add(lec_t_mul_t[i] + ts)
            if unavail_flat[lec_c_mul_t[i] + ts]:
                hcv += 1

            diff = lec_students[i] - room_caps[r]
            if diff > 0:
                scv += diff

            d = ts_to_day[ts]
            course_day_mask[c] |= day_bits[d]
            course_room_mask[c] |= room_bits[r]

            q_ts = lec_currs_mul_t[i]
            if q_ts:
                pbit = ts_to_pbit[ts]
                q_ds = lec_currs_mul_d[i]
                for idx_q in range(len(q_ts)):
                    curr_ts_keys.add(q_ts[idx_q] + ts)
                    curr_day_mask[q_ds[idx_q] + d] |= pbit

        hcv += (e_count - len(teacher_keys)) + (self._total_curr_memberships - len(curr_ts_keys))

        min_days = self._course_min_days
        for c in range(self._c):
            md = min_days[c]
            ud = course_day_mask[c].bit_count()
            if ud < md:
                scv += 5 * (md - ud)
            ur = course_room_mask[c].bit_count()
            if ur > 1:
                scv += ur - 1

        for mask in curr_day_mask:
            if mask:
                # A lecture on a day with neither p-1 nor p+1 present is isolated (+2).
                iso = mask & ~(mask << 1) & ~(mask >> 1)
                if iso:
                    scv += 2 * iso.bit_count()

        fitness = HARD_CONSTRAINT_WEIGHT * hcv + scv
        return int(hcv), int(scv), int(fitness)

    def get_conflicted_lectures(self, chromosome: np.ndarray | List[int]) -> List[int]:
        """Identify which lectures are involved in hard constraint violations."""
        chrom_list = self._to_int_list(chromosome)
        num_rooms = self._r
        lec_t_mul_t = self._lec_teacher_mul_t
        lec_c_mul_t = self._lec_course_mul_t
        unavail_flat = self._unavail_flat
        lec_currs_mul_t = self._lec_currs_mul_t

        slot_first: Dict[int, int] = {}
        teacher_first: Dict[int, int] = {}
        curr_first: Dict[int, int] = {}
        conflicted: Set[int] = set()

        for i, slot in enumerate(chrom_list):
            if slot in slot_first:
                conflicted.add(i)
                conflicted.add(slot_first[slot])
            else:
                slot_first[slot] = i

            ts = slot // num_rooms
            if unavail_flat[lec_c_mul_t[i] + ts]:
                conflicted.add(i)

            t_key = lec_t_mul_t[i] + ts
            if t_key in teacher_first:
                conflicted.add(i)
                conflicted.add(teacher_first[t_key])
            else:
                teacher_first[t_key] = i

            for q_t in lec_currs_mul_t[i]:
                c_key = q_t + ts
                if c_key in curr_first:
                    conflicted.add(i)
                    conflicted.add(curr_first[c_key])
                else:
                    curr_first[c_key] = i

        return sorted(conflicted)

    def get_soft_violation_lectures(self, chromosome: np.ndarray | List[int]) -> List[int]:
        """Lectures participating in at least one soft-constraint violation.

        Used by ELS once a schedule is hard-feasible: instead of sampling a
        uniformly random lecture, target courses that are short of working
        days, unstable across rooms, or isolated inside a curriculum-day.
        """
        chrom_list = self._to_int_list(chromosome)
        num_rooms = self._r
        lec_course = self._lec_course
        ts_to_day = self._ts_to_day
        ts_to_pbit = self._ts_to_pbit
        day_bits = self._day_bits
        room_bits = self._room_bits
        lec_currs_mul_d = self._lec_currs_mul_d

        course_day_mask = [0] * self._c
        course_room_mask = [0] * self._c
        curr_day_mask = [0] * self._qd

        for i, slot in enumerate(chrom_list):
            ts = slot // num_rooms
            r = slot - ts * num_rooms
            c = lec_course[i]
            d = ts_to_day[ts]
            course_day_mask[c] |= day_bits[d]
            course_room_mask[c] |= room_bits[r]
            q_ds = lec_currs_mul_d[i]
            if q_ds:
                pbit = ts_to_pbit[ts]
                for q_d in q_ds:
                    curr_day_mask[q_d + d] |= pbit

        bad_courses: Set[int] = set()
        min_days = self._course_min_days
        for c in range(self._c):
            if course_day_mask[c].bit_count() < min_days[c] or course_room_mask[c].bit_count() > 1:
                bad_courses.add(c)

        iso_masks = [mask & ~(mask << 1) & ~(mask >> 1) for mask in curr_day_mask]

        flagged: Set[int] = set()
        for i, slot in enumerate(chrom_list):
            c = lec_course[i]
            if c in bad_courses:
                flagged.add(i)
                continue
            q_ds = lec_currs_mul_d[i]
            if q_ds:
                ts = slot // num_rooms
                d = ts_to_day[ts]
                pbit = ts_to_pbit[ts]
                for q_d in q_ds:
                    if iso_masks[q_d + d] & pbit:
                        flagged.add(i)
                        break

        return sorted(flagged)
