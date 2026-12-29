"""Maps of the planned routes."""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from robot_delivery.solution import Solution, route_distance

COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def plot_campus(solutions: dict[str, Solution], path: Path) -> None:
    """Draw one map per solution, next to each other."""
    fig, axes = plt.subplots(1, len(solutions), figsize=(7 * len(solutions), 5.5), squeeze=False)
    for ax, (title, solution) in zip(axes[0], solutions.items(), strict=True):
        _draw_map(ax, solution)
        ax.set_title(f"{title}: {solution.distance:.2f} km", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark(rows: list[dict], time_limit: float, path: Path) -> None:
    """Compare the heuristic, the model and the lower bound on each benchmark instance."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for y, row in enumerate(rows):
        ax.plot([row["lower_bound"], row["heuristic_cost"]], [y, y], color="#d0d0d0", zorder=1)
    for order, (key, label, color, marker) in enumerate(
        (
            ("lower_bound", "Lower bound", "#666666", "|"),
            ("model_cost", f"Mathematical model ({time_limit / 60:g} min)", COLORS[0], "o"),
            ("heuristic_cost", "Savings heuristic + 2-opt", COLORS[1], "D"),
        )
    ):
        values = [row[key] for row in rows]
        size = {"|": 140, "o": 40, "D": 70}[marker]
        ax.scatter(
            values,
            range(len(rows)),
            s=size,
            color=color,
            marker=marker,
            label=label,
            zorder=4 - order,
        )
    ax.set_yticks(range(len(rows)), [row["instance"] for row in rows])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Objective: distance plus 2,752 per robot")
    ax.set_title("Benchmark with 100 customers", loc="left", pad=28)
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1), frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _draw_map(ax: plt.Axes, solution: Solution) -> None:
    """Draw the routes with arrows and the customers with their numbers."""
    locations = solution.problem.locations
    for number, route in enumerate(sorted(solution.routes, key=min)):
        color = COLORS[number % len(COLORS)]
        stops = [locations[i] for i in (0, *route, 0)]
        for a, b in zip(stops, stops[1:], strict=False):
            arrow = {"arrowstyle": "-|>", "color": color, "lw": 2, "shrinkA": 9, "shrinkB": 9}
            ax.annotate("", xy=(b.y, b.x), xytext=(a.y, a.x), arrowprops=arrow)
        names = " → ".join(str(i) for i in route)
        length = route_distance(solution.problem, route)
        ax.plot([], [], color=color, lw=2, label=f"{names} ({length:.2f} km)")
    for i, place in enumerate(locations):
        face = "black" if i == 0 else "white"
        ax.scatter(place.y, place.x, s=230, color=face, edgecolor="black", zorder=3)
        color = "white" if i == 0 else "black"
        label = "D" if i == 0 else str(i)
        ax.text(place.y, place.x, label, ha="center", va="center", color=color, fontsize=8)
    # One degree of longitude is shorter than one degree of latitude away from the equator.
    ax.set_aspect(1 / math.cos(math.radians(locations[0].x)))
    ax.margins(0.07)
    ax.set_axis_off()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=2, frameon=False, fontsize=9)
