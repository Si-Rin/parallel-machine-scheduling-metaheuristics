"""Gantt chart of a schedule (one colour per mold)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .base import Solution  # noqa: E402
from .instance import Instance  # noqa: E402


def plot_gantt(inst: Instance, sol: Solution, path: str | Path, title: str = "") -> None:
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(13, 2.8))
    for job in range(inst.nb_tasks):
        mold = inst.molds[job]
        ax.barh(sol.machines[job], inst.durations[job], left=sol.starts[job], height=0.7,
                color=cmap((mold - 1) % 20), edgecolor="black", linewidth=0.4)
        if inst.durations[job] >= max(2, sol.makespan / 60):
            ax.text(sol.starts[job] + inst.durations[job] / 2, sol.machines[job], str(job),
                    ha="center", va="center", fontsize=6)
    ax.axvline(inst.lower_bound, color="red", linestyle="--", linewidth=1,
               label=f"lower bound = {inst.lower_bound}")
    ax.set_yticks([0, 1], ["Machine 1", "Machine 2"])
    ax.set_xlabel("time")
    ax.set_title(f"{title} - makespan {sol.makespan}  (instance {inst.key}; colour = mold; label = job)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
