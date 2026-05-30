"""
Visualisation helpers for the NSGA-II Job Scheduling results.

Functions
---------
plot_gantt               – Gantt chart for a schedule
plot_pareto_generations  – Pareto dominance plots for specified generations
plot_crowding_distance   – Crowding-distance illustration (3 cases)
plot_final_pareto        – Final Pareto front (2-obj or 3-obj)
save_output_table        – Write schedule table + aggregates to a text file
print_nondominated       – Print non-dominated solution values to console
"""

from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 (needed for projection='3d')
from typing import List, Optional
import os

from src.nsga2 import Individual

# Colour palettes
_JOB_COLORS_BASE = [
    "#2196F3", "#E53935", "#43A047", "#FB8C00", "#8E24AA", "#00ACC1",
    "#FF6F00", "#558B2F", "#AD1457", "#00838F", "#6A1B9A", "#2E7D32",
]
_RANK_CMAP = "plasma"


def _job_color(jid: int) -> str:
    return _JOB_COLORS_BASE[jid % len(_JOB_COLORS_BASE)]


def _op_name(ot: int) -> str:
    return f"O{ot + 1}"


# ---------------------------------------------------------------------------
# Gantt chart
# ---------------------------------------------------------------------------

def plot_gantt(schedule: list, title: str = "Gantt Chart – Job Schedule") -> plt.Figure:
    """
    Draw a Gantt chart for *schedule*.

    Parameters
    ----------
    schedule : list of dicts returned by ``problem.simulate``
    title    : plot title
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    n_machines = max(s["machine"] for s in schedule) + 1

    for s in schedule:
        m     = s["machine"]
        jid   = s["job"]
        otype = s["op_type"]
        dur   = s["end"] - s["start"]

        ax.barh(
            m, dur, left=s["start"],
            height=0.55, align="center",
            color=_job_color(jid),
            edgecolor="black", linewidth=0.6, alpha=0.88,
        )
        if dur > 0.3:
            cx = s["start"] + dur / 2
            ax.text(
                cx, m, f"J{jid+1}({_op_name(otype)})",
                ha="center", va="center", fontsize=6.5, fontweight="bold", color="white",
            )

    makespan = max(s["end"] for s in schedule)
    ax.axvline(makespan, color="crimson", lw=2, ls="--", label=f"Makespan = {makespan:.2f}")

    ax.set_yticks(range(n_machines))
    ax.set_yticklabels([f"Machine {m+1}" for m in range(n_machines)])
    ax.set_xlabel("Time (s)")
    ax.set_title(title, fontsize=12)
    ax.grid(axis="x", alpha=0.3)

    n_jobs = max(s["job"] for s in schedule) + 1
    patches = [mpatches.Patch(color=_job_color(j), label=f"Job {j+1}") for j in range(n_jobs)]
    patches.append(
        mpatches.Patch(color="crimson", linestyle="--", fill=False, label=f"Makespan={makespan:.2f}")
    )
    ax.legend(handles=patches, loc="upper right", fontsize=7, ncol=2)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Pareto front per generation
# ---------------------------------------------------------------------------

def plot_pareto_generations(
    history: List[dict],
    gen_nums: Optional[List[int]] = None,
    title_prefix: str = "",
) -> plt.Figure:
    """
    Plot Pareto dominance ordering for each generation in *gen_nums*.

    Individuals are coloured by rank; rank-1 (Pareto front) highlighted with stars.
    *gen_nums* are 1-indexed NSGA-II iterations (history[0] = initial population).
    """
    if gen_nums is None:
        gen_nums = [1, 2, 3]

    fig, axes = plt.subplots(1, len(gen_nums), figsize=(5.5 * len(gen_nums), 5), sharey=False)
    if len(gen_nums) == 1:
        axes = [axes]

    for ax, gn in zip(axes, gen_nums):
        if gn >= len(history):
            ax.text(0.5, 0.5, f"Gen {gn} not available", ha="center", transform=ax.transAxes)
            continue

        data  = history[gn]
        objs  = data["objectives"]   # shape (pop_size, n_obj)
        ranks = data["ranks"]

        is_f1 = ranks == 1

        sc = ax.scatter(
            objs[~is_f1, 0], objs[~is_f1, 1],
            c=ranks[~is_f1], cmap=_RANK_CMAP,
            s=35, alpha=0.65, edgecolors="none",
            vmin=1, vmax=max(ranks),
        )
        ax.scatter(
            objs[is_f1, 0], objs[is_f1, 1],
            c="gold", s=90, marker="*", zorder=5,
            edgecolors="darkorange", linewidths=0.7, label=f"Front 1 (n={is_f1.sum()})",
        )
        # Connect Pareto front
        pf = objs[is_f1]
        pf_s = pf[np.argsort(pf[:, 0])]
        ax.plot(pf_s[:, 0], pf_s[:, 1], "--", color="darkorange", lw=1.2, alpha=0.8)

        cbar = plt.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("Rank", fontsize=8)
        ax.set_xlabel("Makespan f₁", fontsize=9)
        ax.set_ylabel("Energy f₂", fontsize=9)
        ax.set_title(f"{title_prefix}Generation {gn}", fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)

    plt.suptitle(f"{title_prefix}Pareto Dominance by Generation", fontsize=12, y=1.01)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Crowding distance illustration
# ---------------------------------------------------------------------------

def plot_crowding_distance(
    history: List[dict],
    gen_idx: int = 1,
    n_cases: int = 3,
) -> plt.Figure:
    """
    Illustrate crowding distance for *n_cases* individuals in the first Pareto
    front of generation *gen_idx*.

    Each subplot highlights one individual and draws the bounding box that
    defines its crowding distance contribution.
    """
    data   = history[min(gen_idx, len(history) - 1)]
    objs   = data["objectives"]
    ranks  = data["ranks"]
    cds    = data["crowding_distances"]
    fronts = data["fronts"]

    f1_idx  = np.array(fronts[0])          # indices in population for front 1
    f1_objs = objs[f1_idx]                  # objectives of front-1 solutions
    f1_cds  = cds[f1_idx]

    # Sort front by f1 to get neighbours
    sort_order = np.argsort(f1_objs[:, 0])
    f1_objs_s  = f1_objs[sort_order]
    f1_cds_s   = f1_cds[sort_order]
    nf         = len(f1_objs_s)

    # Pick *n_cases* representative points: boundary, middle, near-boundary
    n_cases = min(n_cases, max(nf - 2, 1))
    picks   = np.linspace(1, nf - 2, n_cases, dtype=int) if nf > 2 else [0] * n_cases

    fig, axes = plt.subplots(1, n_cases, figsize=(5.5 * n_cases, 5))
    if n_cases == 1:
        axes = [axes]

    case_labels = [
        ("High CD (centre)", "#e74c3c"),
        ("Medium CD", "#f39c12"),
        ("Low CD (dense region)", "#27ae60"),
    ]

    for ax_i, (ax, pick) in enumerate(zip(axes, picks)):
        # Background: full front
        ax.scatter(
            f1_objs_s[:, 0], f1_objs_s[:, 1],
            s=50, c="#3498db", alpha=0.6, zorder=3, label="Pareto Front 1",
        )
        ax.plot(f1_objs_s[:, 0], f1_objs_s[:, 1], "--", c="#3498db", lw=0.8, alpha=0.5)

        # Highlight chosen point
        px, py = f1_objs_s[pick, 0], f1_objs_s[pick, 1]
        label, colour = case_labels[ax_i % len(case_labels)]
        cd_val = f1_cds_s[pick]
        ax.scatter(px, py, s=160, c=colour, zorder=6, edgecolors="black", lw=1,
                   label=f"{label}\nCD={'∞' if cd_val > 1e8 else f'{cd_val:.3f}'}")

        # Draw bounding rectangle if neighbours exist
        if 0 < pick < nf - 1:
            x_prev, y_prev = f1_objs_s[pick - 1, 0], f1_objs_s[pick - 1, 1]
            x_next, y_next = f1_objs_s[pick + 1, 0], f1_objs_s[pick + 1, 1]

            rect_x = min(x_prev, x_next)
            rect_y = min(y_prev, y_next)
            rect_w = abs(x_next - x_prev)
            rect_h = abs(y_next - y_prev)

            if rect_w > 0 or rect_h > 0:
                rect = mpatches.FancyBboxPatch(
                    (rect_x, rect_y), rect_w if rect_w > 0 else 1e-6,
                    rect_h if rect_h > 0 else 1e-6,
                    boxstyle="square,pad=0",
                    linewidth=1.5, edgecolor=colour, facecolor=colour, alpha=0.12,
                )
                ax.add_patch(rect)
                ax.annotate("", xy=(x_next, py), xytext=(x_prev, py),
                            arrowprops=dict(arrowstyle="<->", color=colour, lw=1.5))
                ax.annotate("", xy=(px, y_next), xytext=(px, y_prev),
                            arrowprops=dict(arrowstyle="<->", color=colour, lw=1.5))

        ax.set_xlabel("Makespan f₁", fontsize=9)
        ax.set_ylabel("Energy f₂", fontsize=9)
        ax.set_title(f"Case {ax_i + 1} – Gen {data['generation']}", fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.25)

    plt.suptitle("Crowding Distance – 3 Cases", fontsize=12, y=1.02)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Final Pareto front
# ---------------------------------------------------------------------------

def plot_final_pareto(
    history: List[dict],
    n_obj: int = 2,
    title: str = "Final Pareto Front",
) -> plt.Figure:
    """Plot the Pareto front of the last generation."""
    data  = history[-1]
    objs  = data["objectives"]
    ranks = data["ranks"]
    is_f1 = ranks == 1

    if n_obj == 2:
        fig, ax = plt.subplots(figsize=(8, 6))

        ax.scatter(objs[~is_f1, 0], objs[~is_f1, 1],
                   c="lightgray", s=25, alpha=0.5, label="Dominated", zorder=2)
        ax.scatter(objs[is_f1, 0], objs[is_f1, 1],
                   c="crimson", s=100, marker="*", zorder=5,
                   edgecolors="darkred", lw=0.7,
                   label=f"Pareto Front (n={is_f1.sum()})")

        pf = objs[is_f1]
        pf_s = pf[np.argsort(pf[:, 0])]
        ax.plot(pf_s[:, 0], pf_s[:, 1], "--", color="crimson", lw=1.5, alpha=0.7)

        # Annotate extreme solutions
        idx_min_ms = np.argmin(pf[:, 0])
        idx_min_en = np.argmin(pf[:, 1])
        ax.annotate(f"Min makespan\n({pf[idx_min_ms,0]:.2f}, {pf[idx_min_ms,1]:.2f})",
                    xy=(pf[idx_min_ms,0], pf[idx_min_ms,1]),
                    xytext=(pf[idx_min_ms,0]+0.5, pf[idx_min_ms,1]+0.5),
                    fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8))
        ax.annotate(f"Min energy\n({pf[idx_min_en,0]:.2f}, {pf[idx_min_en,1]:.2f})",
                    xy=(pf[idx_min_en,0], pf[idx_min_en,1]),
                    xytext=(pf[idx_min_en,0]+0.5, pf[idx_min_en,1]-2),
                    fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8))

        ax.set_xlabel("Makespan f₁", fontsize=11)
        ax.set_ylabel("Energy f₂", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    else:
        fig = plt.figure(figsize=(10, 7))
        ax3 = fig.add_subplot(111, projection="3d")

        ax3.scatter(objs[~is_f1, 0], objs[~is_f1, 1], objs[~is_f1, 2],
                    c="lightgray", s=15, alpha=0.35)
        ax3.scatter(objs[is_f1, 0], objs[is_f1, 1], objs[is_f1, 2],
                    c="crimson", s=60, marker="*",
                    label=f"Pareto Front (n={is_f1.sum()})")

        ax3.set_xlabel("Makespan f₁", fontsize=9)
        ax3.set_ylabel("Energy f₂", fontsize=9)
        ax3.set_zlabel("Balance f₃", fontsize=9)
        ax3.set_title(title, fontsize=12)
        ax3.legend(fontsize=8)

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Convergence plot
# ---------------------------------------------------------------------------

def plot_convergence(history: List[dict], n_obj: int = 2) -> plt.Figure:
    """Plot best f1 and f2 of the Pareto front over generations."""
    gens, best_f1, best_f2 = [], [], []
    for snap in history:
        objs  = snap["objectives"]
        ranks = snap["ranks"]
        pf    = objs[ranks == 1]
        gens.append(snap["generation"])
        best_f1.append(pf[:, 0].min())
        best_f2.append(pf[:, 1].min())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(gens, best_f1, color="#2196F3", lw=1.8)
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Best makespan (f₁)")
    ax1.set_title("Convergence – Makespan")
    ax1.grid(alpha=0.3)

    ax2.plot(gens, best_f2, color="#E53935", lw=1.8)
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Best energy (f₂)")
    ax2.set_title("Convergence – Energy")
    ax2.grid(alpha=0.3)

    plt.suptitle("NSGA-II Convergence", fontsize=12)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Output table
# ---------------------------------------------------------------------------

def save_output_table(
    schedule: list,
    makespan: float,
    energy: float,
    balance: int,
    energy_matrix: np.ndarray,
    output_path: str,
) -> str:
    """
    Write the schedule table to *output_path* and return the table as a string.

    Format mirrors the example in the assignment brief:
      Machine | Job(Op) | Start | End | Partial Energy (cumulative per machine)
    """
    OP = {i: f"O{i+1}" for i in range(max(s["op_type"] for s in schedule) + 1)}

    sorted_sched = sorted(schedule, key=lambda s: (s["machine"], s["start"]))
    n_machines   = max(s["machine"] for s in sorted_sched) + 1

    W = 70
    lines = [
        "=" * W,
        "  JOB SCHEDULING RESULTS",
        "=" * W,
        f"  {'Machine':<10}{'Job(Op)':<12}{'Start':>8}{'End':>10}{'Energy(part.)':>15}",
        "-" * W,
    ]

    cumul_energy: dict = {m: 0.0 for m in range(n_machines)}
    prev_machine = -1

    for s in sorted_sched:
        m     = s["machine"]
        jid   = s["job"]
        ot    = s["op_type"]
        e_op  = float(energy_matrix[ot, m])
        cumul_energy[m] += e_op

        machine_label = str(m + 1) if m != prev_machine else ""
        prev_machine  = m

        lines.append(
            f"  {machine_label:<10}"
            f"J{jid+1}({OP[ot]}){'':<6}"
            f"{s['start']:>8.2f}"
            f"{s['end']:>10.2f}"
            f"{cumul_energy[m]:>15.2f}"
        )

    machine_counts = [sum(1 for s in schedule if s["machine"] == m) for m in range(n_machines)]
    avg_ops = sum(machine_counts) / n_machines

    lines += [
        "-" * W,
        f"  Makespan (tiempo total):                   {makespan:>10.2f} s",
        f"  Total energy:                              {energy:>10.2f}",
        f"  Load balance (W_max - W_min):              {balance:>10d}",
        f"  Avg ops/machine:                           {avg_ops:>10.2f}",
        "=" * W,
    ]

    table = "\n".join(lines)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(table)
    return table


# ---------------------------------------------------------------------------
# Console: print non-dominated solutions
# ---------------------------------------------------------------------------

def print_nondominated(pop: List[Individual], n_obj: int = 2) -> None:
    """Print objective values of all non-dominated (rank-1) solutions."""
    pf = [ind for ind in pop if ind.rank == 1]
    pf.sort(key=lambda ind: ind.objectives[0])

    headers = ["Makespan (f1)", "Energy (f2)"] + (["Balance (f3)"] if n_obj == 3 else [])
    widths  = [14] * len(headers)

    header_line = "  ".join(f"{h:>{w}}" for h, w in zip(headers, widths))
    sep         = "-" * len(header_line)

    print(f"\n  Non-dominated solutions (n={len(pf)})")
    print(sep)
    print(header_line)
    print(sep)
    for ind in pf:
        row = "  ".join(f"{v:>{w}.4f}" for v, w in zip(ind.objectives, widths))
        print(row)
    print(sep)
