"""
Main entry point for NSGA-II Job Scheduling.

Usage
-----
  python main.py                          # run both problems, pop=100, gen=200
  python main.py --problem 1              # only Problem 1 (f1, f2)
  python main.py --problem 2              # only Problem 2 (f1, f2, f3)
  python main.py --pop 50 --gen 100       # custom parameters
  python main.py --seed 0                 # reproducible run

Outputs (written to results/)
-------------------------------
  problem1/
    schedule_table.txt      – output table (min-makespan solution)
    gantt_makespan.png      – Gantt for min-makespan solution
    gantt_energy.png        – Gantt for min-energy solution
    pareto_gen1_2_3.png     – Pareto fronts for gens 1, 2, 3
    crowding_distance.png   – Crowding distance illustration
    final_pareto.png        – Final Pareto front
    convergence.png         – f1 and f2 convergence curves
  problem2/
    (same, with 3-objective plots)
"""

import argparse
import os
import sys
import time

import numpy as np

from src.problem import load_problem, simulate, evaluate
from src.nsga2   import nsga2, get_pareto_front
from src.visualization import (
    plot_gantt,
    plot_pareto_generations,
    plot_crowding_distance,
    plot_final_pareto,
    plot_convergence,
    save_output_table,
    print_nondominated,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"    Saved → {os.path.relpath(path)}")


def _best_by(pop, obj_idx: int):
    """Return individual with minimum value for objective *obj_idx*."""
    return min(pop, key=lambda ind: ind.objectives[obj_idx])


def run_problem(problem, n_obj: int, pop_size: int, n_gen: int, seed: int,
                results_dir: str) -> None:
    """Run NSGA-II for one problem variant and save all required outputs."""

    label = f"Problem {n_obj - 1} ({n_obj} objectives)"
    sep   = "=" * 60
    print(f"\n{sep}")
    print(f"  {label}")
    print(f"  pop={pop_size}  gen={n_gen}  seed={seed}")
    print(f"  Search space: {problem.n_machines}^{problem.total_ops} = {problem.search_space_size:.2e}")
    print(sep)

    t0  = time.perf_counter()
    pop, history = nsga2(
        problem,
        n_obj    = n_obj,
        pop_size = pop_size,
        n_gen    = n_gen,
        seed     = seed,
        verbose  = True,
    )
    elapsed = time.perf_counter() - t0
    print(f"\n  Done in {elapsed:.1f}s\n")

    pareto = get_pareto_front(pop)

    # ---- Best solutions -------------------------------------------------------
    best_ms  = _best_by(pareto, 0)   # min makespan
    best_en  = _best_by(pareto, 1)   # min energy

    print(f"  Pareto front size : {len(pareto)}")
    print(f"  Best makespan sol.: makespan={best_ms.objectives[0]:.3f}  "
          f"energy={best_ms.objectives[1]:.3f}")
    print(f"  Best energy sol.  : makespan={best_en.objectives[0]:.3f}  "
          f"energy={best_en.objectives[1]:.3f}")

    # ---- Print non-dominated solutions ----------------------------------------
    print_nondominated(pop, n_obj)

    os.makedirs(results_dir, exist_ok=True)

    # ---- Schedule table (best makespan solution) ------------------------------
    sched, ms, en, bal = simulate(best_ms.chromosome, problem)
    table_path = os.path.join(results_dir, "schedule_table.txt")
    table = save_output_table(sched, ms, en, bal, problem.energy_matrix, table_path)
    print(f"\n  Schedule table (min-makespan solution):\n")
    print(table)

    # ---- Gantt charts ---------------------------------------------------------
    print("\n  Generating Gantt charts …")
    _save(
        plot_gantt(sched, title=f"Gantt – Min Makespan | ms={ms:.2f} | en={en:.2f}"),
        os.path.join(results_dir, "gantt_makespan.png"),
    )

    sched2, ms2, en2, bal2 = simulate(best_en.chromosome, problem)
    _save(
        plot_gantt(sched2, title=f"Gantt – Min Energy | ms={ms2:.2f} | en={en2:.2f}"),
        os.path.join(results_dir, "gantt_energy.png"),
    )

    # ---- Pareto fronts for generations 1, 2, 3 --------------------------------
    print("  Generating Pareto-front plots (gen 1, 2, 3) …")
    _save(
        plot_pareto_generations(
            history, gen_nums=[1, 2, 3],
            title_prefix=f"[{n_obj}-obj] ",
        ),
        os.path.join(results_dir, "pareto_gen1_2_3.png"),
    )

    # ---- Crowding distance (3 cases) ------------------------------------------
    print("  Generating crowding-distance plot …")
    _save(
        plot_crowding_distance(history, gen_idx=1, n_cases=3),
        os.path.join(results_dir, "crowding_distance.png"),
    )

    # ---- Final Pareto front ---------------------------------------------------
    print("  Generating final Pareto-front plot …")
    _save(
        plot_final_pareto(
            history, n_obj=n_obj,
            title=f"Final Pareto Front – {n_obj}-Objective Problem",
        ),
        os.path.join(results_dir, "final_pareto.png"),
    )

    # ---- Convergence ----------------------------------------------------------
    print("  Generating convergence plot …")
    _save(
        plot_convergence(history, n_obj=n_obj),
        os.path.join(results_dir, "convergence.png"),
    )

    print(f"\n  All results saved to '{results_dir}'")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="NSGA-II for multi-objective Job Scheduling",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",   default="data/input.txt", help="Input data file")
    parser.add_argument("--problem", default="both", choices=["1", "2", "both"],
                        help="Which problem variant to solve")
    parser.add_argument("--pop",     type=int, default=100,  help="Population size")
    parser.add_argument("--gen",     type=int, default=200,  help="Number of generations")
    parser.add_argument("--seed",    type=int, default=42,   help="Random seed")
    parser.add_argument("--outdir",  default="results",      help="Output directory")
    args = parser.parse_args()

    # Resolve paths relative to this file
    base   = os.path.dirname(os.path.abspath(__file__))
    input_ = os.path.join(base, args.input)
    outdir = os.path.join(base, args.outdir)

    if not os.path.isfile(input_):
        sys.exit(f"Input file not found: {input_}")

    problem = load_problem(input_)
    print(f"\n  Loaded problem: {problem.n_jobs} jobs, {problem.n_machines} machines, "
          f"{problem.n_op_types} op types, {problem.total_ops} total operations")

    if args.problem in ("1", "both"):
        run_problem(problem, n_obj=2, pop_size=args.pop, n_gen=args.gen,
                    seed=args.seed, results_dir=os.path.join(outdir, "problem1"))

    if args.problem in ("2", "both"):
        run_problem(problem, n_obj=3, pop_size=args.pop, n_gen=args.gen,
                    seed=args.seed, results_dir=os.path.join(outdir, "problem2"))


if __name__ == "__main__":
    main()
