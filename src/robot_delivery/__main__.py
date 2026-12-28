"""Solve the campus problem and the benchmark: python -m robot_delivery"""

import argparse
import json
from pathlib import Path

from robot_delivery import data
from robot_delivery.milp import MathematicalModel
from robot_delivery.plots import plot_campus
from robot_delivery.savings import SavingsHeuristic, two_opt
from robot_delivery.solution import Solution

RESULTS = Path("results")


def describe(solution: Solution) -> dict:
    """Return the main figures of a solution."""
    return {
        "robots": len(solution.routes),
        "distance": round(solution.distance, 4),
        "cost": round(solution.cost, 4),
    }


def solve_campus(time_limit: float) -> dict:
    """Solve the campus problem with every method and draw the routes."""
    problem = data.load_campus()
    savings = SavingsHeuristic(problem).solve()
    improved = two_opt(savings)
    result = MathematicalModel(problem).solve(time_limit)
    print(f"Mathematical model: {result.runtime:.1f} s, optimal: {result.proven_optimal}")

    solutions = {
        "Savings heuristic": savings,
        "Savings heuristic + 2-opt": improved,
        "Mathematical model": result.solution,
    }
    for solution in solutions.values():
        solution.check()
    shown = ("Savings heuristic", "Mathematical model")
    plot_campus({name: solutions[name] for name in shown}, RESULTS / "campus_routes.png")

    summary = {
        name: {**describe(solution), "routes": sorted(solution.routes)}
        for name, solution in solutions.items()
    }
    summary["Mathematical model"]["proven_optimal"] = result.proven_optimal
    return summary


def solve_benchmark() -> dict:
    """Solve the 10 benchmark instances with the savings heuristic, with and without 2-opt."""
    summary = {}
    for path in data.benchmark_files():
        problem = data.load_benchmark(path)
        savings = SavingsHeuristic(problem).solve()
        improved = two_opt(savings)
        savings.check()
        improved.check()
        summary[problem.name] = {
            "robots": len(savings.routes),
            "distance_savings": round(savings.distance, 2),
            "distance_with_2opt": round(improved.distance, 2),
        }
    return summary


def main() -> None:
    """Run everything, print the results and save them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--time-limit", type=float, default=300, help="seconds for the mathematical model"
    )
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    summary = {"campus": solve_campus(args.time_limit), "benchmark": solve_benchmark()}
    text = json.dumps(summary, indent=2) + "\n"
    (RESULTS / "summary.json").write_text(text, encoding="utf-8", newline="\n")

    for name, row in summary["campus"].items():
        print(f"{name:28}{row['robots']:3} robots{row['distance']:9.3f} km{row['cost']:12.2f} cost")
    print(f"\n{'Benchmark':12}{'Robots':>8}{'Savings':>10}{'+ 2-opt':>10}")
    for name, row in summary["benchmark"].items():
        values = f"{row['distance_savings']:10.2f}{row['distance_with_2opt']:10.2f}"
        print(f"{name:12}{row['robots']:8}{values}")


if __name__ == "__main__":
    main()
