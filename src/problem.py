"""
Problem definition and schedule simulation for the Job Scheduling Problem.

Encoding: integer array of length total_ops.
  - Index i = global operation id (0-indexed, sequential across all jobs)
  - Value = machine assignment (0-indexed, 0..n_machines-1)

Objectives:
  f1: makespan  = max over machines of (sum of processing times assigned to that machine)
  f2: energy    = sum of c_ij * x_ij  for all (operation i, machine j)
  f3: balance   = W_max - W_min  (number of ops on busiest vs least busy machine)
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from collections import deque


@dataclass
class ProblemData:
    n_jobs: int
    n_machines: int
    n_op_types: int
    time_matrix: np.ndarray    # shape (n_op_types, n_machines)
    energy_matrix: np.ndarray  # shape (n_op_types, n_machines)
    jobs: List[List[int]]      # jobs[j] = list of op_types (0-indexed) in execution order

    @property
    def total_ops(self) -> int:
        return sum(len(j) for j in self.jobs)

    @property
    def search_space_size(self) -> int:
        return self.n_machines ** self.total_ops


def load_problem(filepath: str) -> ProblemData:
    """
    Parse the input file and return a ProblemData instance.

    Supports two formats:
      - Keyword format  : lines starting with N_JOBS, TIME_MATRIX, etc.
      - Comment format  : sections separated by '#' comment lines,
                          jobs defined as J1={O1,O3,...}.
    """
    with open(filepath, encoding="utf-8") as f:
        lines = f.readlines()

    # Detect format: keyword format has 'N_JOBS' as first data token
    first_data = next(
        (ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")),
        "",
    )
    if first_data.startswith("N_"):
        return _load_keyword_format(lines)
    return _load_comment_format(lines)


def _load_keyword_format(lines) -> ProblemData:
    """Original keyword-based format (N_JOBS, TIME_MATRIX, ...)."""
    import re as _re
    raw = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]

    n_jobs = n_machines = n_op_types = None
    time_rows: List[List[float]] = []
    energy_rows: List[List[float]] = []
    jobs: List[List[int]] = []
    section = None

    for line in raw:
        tok = line.split()
        if tok[0] == "N_JOBS":
            n_jobs = int(tok[1])
        elif tok[0] == "N_MACHINES":
            n_machines = int(tok[1])
        elif tok[0] == "N_OP_TYPES":
            n_op_types = int(tok[1])
        elif tok[0] == "TIME_MATRIX":
            section = "time"
        elif tok[0] == "ENERGY_MATRIX":
            section = "energy"
        elif tok[0] == "JOBS":
            section = "jobs"
        elif section == "time":
            time_rows.append([float(x) for x in tok])
            if len(time_rows) == n_op_types:
                section = None
        elif section == "energy":
            energy_rows.append([float(x) for x in tok])
            if len(energy_rows) == n_op_types:
                section = None
        elif section == "jobs":
            jobs.append([int(x) - 1 for x in tok])

    return ProblemData(
        n_jobs=n_jobs,
        n_machines=n_machines,
        n_op_types=n_op_types,
        time_matrix=np.array(time_rows),
        energy_matrix=np.array(energy_rows),
        jobs=jobs,
    )


def _load_comment_format(lines) -> ProblemData:
    """
    Comment-delimited format:
      #tiempos ...  -> time matrix rows follow
      #consumo ...  -> energy matrix rows follow
      #Trabajos     -> job definitions follow as J1={O1,O3,...}
    """
    import re as _re

    section = None
    time_rows: List[List[float]] = []
    energy_rows: List[List[float]] = []
    jobs: List[List[int]] = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("#"):
            low = line.lower()
            if "tiempo" in low:
                section = "time"
            elif "consumo" in low or "energe" in low:
                section = "energy"
            elif "trabajo" in low:
                section = "jobs"
            continue

        if section == "time":
            vals = line.split()
            if vals:
                time_rows.append([float(x) for x in vals])
        elif section == "energy":
            vals = line.split()
            if vals:
                energy_rows.append([float(x) for x in vals])
        elif section == "jobs":
            m = _re.match(r"J\d+\s*=\s*\{([^}]+)\}", line)
            if m:
                ops = [int(tok[1:]) - 1 for tok in m.group(1).split(",")]
                jobs.append(ops)

    n_op_types  = len(time_rows)
    n_machines  = len(time_rows[0]) if time_rows else 0
    n_jobs      = len(jobs)

    return ProblemData(
        n_jobs=n_jobs,
        n_machines=n_machines,
        n_op_types=n_op_types,
        time_matrix=np.array(time_rows),
        energy_matrix=np.array(energy_rows),
        jobs=jobs,
    )


def simulate(chromosome: np.ndarray, problem: ProblemData):
    """
    Simulate the schedule for a given chromosome using topological sort.

    Precedence constraints modelled as a DAG:
      - Job constraint:     op at position k in job J depends on op at position k-1.
      - Machine constraint: op at position i in a machine queue depends on the op before it
                            (FIFO within each machine, ordered by job arrival then local index).

    Returns
    -------
    schedule   : list of dicts {machine, job, global_op_id, op_type, start, end, energy}
    makespan   : float
    energy     : float (total)
    balance    : int   (W_max - W_min)
    """
    jobs = problem.jobs
    T = problem.time_matrix
    C = problem.energy_matrix
    n_m = problem.n_machines
    n = problem.total_ops

    # ---- Build flat operation metadata ----------------------------------------
    ops_job  = np.empty(n, dtype=int)
    ops_pos  = np.empty(n, dtype=int)
    ops_type = np.empty(n, dtype=int)
    ops_mach = np.asarray(chromosome, dtype=int)

    g = 0
    for jid, jops in enumerate(jobs):
        for pos, ot in enumerate(jops):
            ops_job[g]  = jid
            ops_pos[g]  = pos
            ops_type[g] = ot
            g += 1

    # ---- Machine queues (FIFO: sort by job id, then position) ------------------
    machine_queues: List[List[int]] = [[] for _ in range(n_m)]
    for g in range(n):
        machine_queues[ops_mach[g]].append(g)
    for mq in machine_queues:
        mq.sort(key=lambda g: (ops_job[g], ops_pos[g]))

    # ---- Predecessors ----------------------------------------------------------
    job_pred  = np.full(n, -1, dtype=int)   # previous op in same job
    mach_pred = np.full(n, -1, dtype=int)   # previous op on same machine (queue order)

    g = 0
    for jops in jobs:
        for pos in range(len(jops)):
            if pos > 0:
                job_pred[g] = g - 1
            g += 1

    for mq in machine_queues:
        for k in range(1, len(mq)):
            mach_pred[mq[k]] = mq[k - 1]

    # ---- Build DAG for topological sort ----------------------------------------
    # Each op can have at most 2 predecessors (job_pred and mach_pred).
    # Use sets to avoid double-counting when both predecessors coincide.
    succ       = [[] for _ in range(n)]
    in_degree  = np.zeros(n, dtype=int)

    for g in range(n):
        preds = set()
        if job_pred[g]  >= 0: preds.add(int(job_pred[g]))
        if mach_pred[g] >= 0: preds.add(int(mach_pred[g]))
        in_degree[g] = len(preds)
        for p in preds:
            succ[p].append(g)

    # ---- Topological sort + compute start / end times -------------------------
    start_t = np.zeros(n)
    end_t   = np.zeros(n)

    queue = deque(g for g in range(n) if in_degree[g] == 0)

    while queue:
        g = queue.popleft()
        m  = int(ops_mach[g])
        jp = int(job_pred[g])
        mp = int(mach_pred[g])

        t_jp = end_t[jp] if jp >= 0 else 0.0
        t_mp = end_t[mp] if mp >= 0 else 0.0

        start_t[g] = max(t_jp, t_mp)
        end_t[g]   = start_t[g] + T[ops_type[g], m]

        for s in succ[g]:
            in_degree[s] -= 1
            if in_degree[s] == 0:
                queue.append(s)

    # ---- Objectives ------------------------------------------------------------
    makespan = float(np.max(end_t))
    energy   = float(np.sum(C[ops_type, ops_mach]))

    machine_load = np.bincount(ops_mach, minlength=n_m)
    balance = int(machine_load.max() - machine_load.min())

    # ---- Build schedule list ---------------------------------------------------
    schedule = [
        {
            "machine":      int(ops_mach[g]),
            "job":          int(ops_job[g]),
            "global_op_id": g,
            "op_type":      int(ops_type[g]),
            "start":        float(start_t[g]),
            "end":          float(end_t[g]),
            "energy":       float(C[ops_type[g], ops_mach[g]]),
        }
        for g in range(n)
    ]

    return schedule, makespan, energy, balance


def evaluate(chromosome: np.ndarray, problem: ProblemData, n_obj: int = 2) -> np.ndarray:
    """Return objective vector for *chromosome*. n_obj in {2, 3}."""
    _, makespan, energy, balance = simulate(chromosome, problem)
    if n_obj == 2:
        return np.array([makespan, energy], dtype=float)
    return np.array([makespan, energy, float(balance)], dtype=float)


def random_chromosome(problem: ProblemData, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, problem.n_machines, size=problem.total_ops)
