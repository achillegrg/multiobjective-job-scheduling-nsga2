"""
NSGA-II implementation for multi-objective job scheduling.

Reference: Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002).
"A fast and elitist multiobjective genetic algorithm: NSGA-II."
IEEE Transactions on Evolutionary Computation, 6(2), 182-197.

Chromosome encoding: integer array, index = global op id, value = machine (0-indexed).
Operators:
  - Crossover: two-point crossover (preserves machine assignments for sub-sequences)
  - Mutation:  random resetting (each gene reassigned with probability pm)
Selection: binary tournament using crowded comparison (rank then crowding distance).
"""

from __future__ import annotations
import numpy as np
from typing import List, Tuple, Optional
from src.problem import ProblemData, evaluate, random_chromosome


# ---------------------------------------------------------------------------
# Individual
# ---------------------------------------------------------------------------

class Individual:
    __slots__ = ["chromosome", "objectives", "rank", "crowding_distance"]

    def __init__(self, chromosome: np.ndarray, objectives: np.ndarray):
        self.chromosome       = chromosome.copy()
        self.objectives       = objectives.copy()
        self.rank             = 0
        self.crowding_distance = 0.0

    def __repr__(self) -> str:
        obj_str = ", ".join(f"{v:.3f}" for v in self.objectives)
        return f"Individual(rank={self.rank}, obj=[{obj_str}], cd={self.crowding_distance:.3f})"


# ---------------------------------------------------------------------------
# Pareto dominance
# ---------------------------------------------------------------------------

def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """True if solution *a* dominates *b* (strict Pareto dominance, minimisation)."""
    return bool(np.all(a <= b) and np.any(a < b))


def fast_nondominated_sort(pop: List[Individual]) -> List[List[int]]:
    """
    Fast non-dominated sort (O(M·N^2)).

    Returns a list of fronts; each front is a list of indices into *pop*.
    Also writes each individual's rank attribute in place.
    """
    n = len(pop)
    dom_count = [0] * n          # how many solutions dominate solution i
    dom_set   = [[] for _ in range(n)]  # solutions dominated by i

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(pop[i].objectives, pop[j].objectives):
                dom_set[i].append(j)
            elif dominates(pop[j].objectives, pop[i].objectives):
                dom_count[i] += 1

        if dom_count[i] == 0:
            pop[i].rank = 1

    fronts: List[List[int]] = [[i for i in range(n) if dom_count[i] == 0]]

    k = 0
    while fronts[k]:
        next_front: List[int] = []
        for i in fronts[k]:
            for j in dom_set[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    pop[j].rank = k + 2
                    next_front.append(j)
        fronts.append(next_front)   # always append (empty list breaks the while)
        k += 1

    return [f for f in fronts if f]  # strip trailing empty front


# ---------------------------------------------------------------------------
# Crowding distance
# ---------------------------------------------------------------------------

def assign_crowding_distance(front_idx: List[int], pop: List[Individual]) -> None:
    """
    Assign crowding distances to individuals in *front_idx* (modifies in place).

    Boundary solutions (sorted extremes per objective) receive infinite distance.
    All others receive the normalised sum of inter-neighbour distances.
    """
    n = len(front_idx)
    for i in front_idx:
        pop[i].crowding_distance = 0.0

    if n <= 2:
        for i in front_idx:
            pop[i].crowding_distance = float("inf")
        return

    n_obj = len(pop[front_idx[0]].objectives)

    for m in range(n_obj):
        sorted_f = sorted(front_idx, key=lambda i: pop[i].objectives[m])
        pop[sorted_f[0]].crowding_distance  = float("inf")
        pop[sorted_f[-1]].crowding_distance = float("inf")

        f_min = pop[sorted_f[0]].objectives[m]
        f_max = pop[sorted_f[-1]].objectives[m]
        if f_max == f_min:
            continue

        for k in range(1, n - 1):
            pop[sorted_f[k]].crowding_distance += (
                (pop[sorted_f[k + 1]].objectives[m] - pop[sorted_f[k - 1]].objectives[m])
                / (f_max - f_min)
            )


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def binary_tournament(pop: List[Individual], rng: np.random.Generator) -> int:
    """Binary tournament: returns index of the winner (crowded comparison)."""
    a, b = rng.choice(len(pop), size=2, replace=False)
    pa, pb = pop[a], pop[b]
    if pa.rank < pb.rank:
        return int(a)
    if pb.rank < pa.rank:
        return int(b)
    # Same rank: prefer higher crowding distance (more isolated = more diverse)
    if pa.crowding_distance >= pb.crowding_distance:
        return int(a)
    return int(b)


# ---------------------------------------------------------------------------
# Variation operators
# ---------------------------------------------------------------------------

def two_point_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    pc: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Two-point crossover for integer-encoded chromosomes.

    Chosen because it preserves contiguous machine-assignment blocks,
    which tends to maintain feasible machine loads within segments.
    """
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() < pc:
        n = len(p1)
        pts = np.sort(rng.choice(n + 1, size=2, replace=False))
        a, b = int(pts[0]), int(pts[1])
        c1 = np.concatenate([p1[:a], p2[a:b], p1[b:]])
        c2 = np.concatenate([p2[:a], p1[a:b], p2[b:]])
    return c1, c2


def random_resetting_mutation(
    chromosome: np.ndarray,
    pm: float,
    n_machines: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Random-resetting mutation: each gene reassigned to a random machine with prob *pm*.

    Default pm = 1/n_ops provides one expected mutation per individual,
    which is standard practice for combinatorial encodings.
    """
    mutated = chromosome.copy()
    mask = rng.random(len(chromosome)) < pm
    if mask.any():
        mutated[mask] = rng.integers(0, n_machines, size=int(mask.sum()))
    return mutated


# ---------------------------------------------------------------------------
# Generation snapshot (for plotting)
# ---------------------------------------------------------------------------

def _snapshot(pop: List[Individual], gen: int) -> dict:
    objs = np.array([ind.objectives for ind in pop])
    ranks = np.array([ind.rank for ind in pop])
    # Cap inf crowding distance for storage
    cds = np.array([
        ind.crowding_distance if not np.isinf(ind.crowding_distance) else 1e9
        for ind in pop
    ])
    fronts_dict: dict = {}
    for i, ind in enumerate(pop):
        fronts_dict.setdefault(ind.rank, []).append(i)
    fronts = [fronts_dict[r] for r in sorted(fronts_dict)]
    return {
        "generation":        gen,
        "objectives":        objs,
        "ranks":             ranks,
        "crowding_distances": cds,
        "fronts":            fronts,
        "chromosomes":       np.array([ind.chromosome for ind in pop]),
    }


# ---------------------------------------------------------------------------
# NSGA-II main loop
# ---------------------------------------------------------------------------

def nsga2(
    problem: ProblemData,
    n_obj: int = 2,
    pop_size: int = 100,
    n_gen: int = 200,
    pc: float = 0.9,
    pm: Optional[float] = None,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[List[Individual], List[dict]]:
    """
    Run NSGA-II.

    Parameters
    ----------
    problem   : ProblemData
    n_obj     : 2 (f1, f2) or 3 (f1, f2, f3)
    pop_size  : population size N  (offspring size is also N)
    n_gen     : number of generations
    pc        : crossover probability
    pm        : mutation probability per gene (default 1/total_ops)
    seed      : RNG seed for reproducibility
    verbose   : print progress every 20 generations

    Returns
    -------
    population : final population (list of Individual)
    history    : list of snapshots for each generation (0 = initial)
    """
    rng    = np.random.default_rng(seed)
    n_ops  = problem.total_ops
    n_m    = problem.n_machines
    if pm is None:
        pm = 1.0 / n_ops

    # ---- Initialise population ------------------------------------------------
    pop: List[Individual] = []
    for _ in range(pop_size):
        chrom = random_chromosome(problem, rng)
        obj   = evaluate(chrom, problem, n_obj)
        pop.append(Individual(chrom, obj))

    fronts = fast_nondominated_sort(pop)
    for f in fronts:
        assign_crowding_distance(f, pop)

    history = [_snapshot(pop, 0)]

    # ---- Main loop ------------------------------------------------------------
    for gen in range(1, n_gen + 1):

        # --- Offspring generation (N children) ---
        offspring: List[Individual] = []
        while len(offspring) < pop_size:
            p1 = binary_tournament(pop, rng)
            p2 = binary_tournament(pop, rng)

            c1_c, c2_c = two_point_crossover(pop[p1].chromosome, pop[p2].chromosome, pc, rng)
            c1_c = random_resetting_mutation(c1_c, pm, n_m, rng)
            c2_c = random_resetting_mutation(c2_c, pm, n_m, rng)

            offspring.append(Individual(c1_c, evaluate(c1_c, problem, n_obj)))
            offspring.append(Individual(c2_c, evaluate(c2_c, problem, n_obj)))

        # --- Combined population R_t = P_t U Q_t (size 2N) ---
        combined = pop + offspring[:pop_size]

        # --- Non-dominated sort + crowding distance ---
        fronts = fast_nondominated_sort(combined)
        for f in fronts:
            assign_crowding_distance(f, combined)

        # --- Elitist selection: fill P_{t+1} front by front ---
        new_pop: List[Individual] = []
        for f in fronts:
            if len(new_pop) + len(f) <= pop_size:
                new_pop.extend(combined[i] for i in f)
            else:
                # Last front: take individuals with highest crowding distance
                remaining = pop_size - len(new_pop)
                sorted_f  = sorted(f, key=lambda i: -combined[i].crowding_distance)
                new_pop.extend(combined[i] for i in sorted_f[:remaining])
                break

        pop = new_pop

        # Re-sort for accurate rank / crowding distance in snapshot
        fronts = fast_nondominated_sort(pop)
        for f in fronts:
            assign_crowding_distance(f, pop)

        history.append(_snapshot(pop, gen))

        if verbose and (gen <= 5 or gen % 20 == 0 or gen == n_gen):
            f1_best = pop[fronts[0][0]].objectives[0]  # not necessarily min, just first
            pf_objs = np.array([pop[i].objectives for i in fronts[0]])
            print(
                f"  Gen {gen:3d}/{n_gen} | |F1|={len(fronts[0]):3d} "
                f"| makespan∈[{pf_objs[:,0].min():.2f},{pf_objs[:,0].max():.2f}] "
                f"| energy∈[{pf_objs[:,1].min():.2f},{pf_objs[:,1].max():.2f}]"
            )

    return pop, history


# ---------------------------------------------------------------------------
# Utility: extract Pareto front from final population
# ---------------------------------------------------------------------------

def get_pareto_front(pop: List[Individual]) -> List[Individual]:
    """Return individuals with rank == 1 (non-dominated solutions)."""
    return [ind for ind in pop if ind.rank == 1]
