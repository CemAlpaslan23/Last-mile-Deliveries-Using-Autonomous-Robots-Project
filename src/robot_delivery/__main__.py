"""Solve the campus problem and the benchmark: python -m robot_delivery"""

import argparse
import json
from pathlib import Path

from robot_delivery import data
from robot_delivery.benchmark import solve_with_heuristic, solve_with_model
from robot_delivery.milp import MathematicalModel
from robot_delivery.plots import plot_benchmark, plot_campus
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


def solve_campus() -> dict:
    """Solve the campus problem with every method and draw the routes."""
    problem = data.load_campus()
    savings = SavingsHeuristic(problem).solve()
    improved = two_opt(savings)
    result = MathematicalModel(problem).solve()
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


def save(name: str, content: dict) -> None:
    """Write results to a JSON file."""
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(content, indent=2) + "\n"
    (RESULTS / name).write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    """Run everything, print the results and save them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--large-model",
        action="store_true",
        help="solve the benchmark with the mathematical model (needs a full Gurobi licence)",
    )
    parser.add_argument(
        "--time-limit", type=float, default=300, help="seconds per instance for --large-model"
    )
    args = parser.parse_args()
    if args.large_model:
        result = solve_with_model(args.time_limit)
        save("benchmark_model.json", result)
        plot_benchmark(result["instances"], RESULTS / "benchmark.png")
        print(f"{'Instance':12}{'Heuristic':>10}{'Model':>10}{'Bound':>10}{'Gap':>8}{'Time':>8}")
        for row in result["instances"]:
            print(
                f"{row['instance']:12}{row['heuristic_distance']:10.2f}{row['model_distance']:10.2f}"
                f"{row['lower_bound']:10.2f}{row['gap']:8.1%}{row['seconds']:8.1f} s"
            )
        return

    RESULTS.mkdir(exist_ok=True)
    summary = {"campus": solve_campus(), "benchmark": solve_with_heuristic()}
    save("summary.json", summary)

    for name, row in summary["campus"].items():
        print(f"{name:28}{row['robots']:3} robots{row['distance']:9.3f} km{row['cost']:12.2f} cost")
    print(f"\n{'Benchmark':12}{'Robots':>8}{'Savings':>10}{'+ 2-opt':>10}")
    for name, row in summary["benchmark"].items():
        values = f"{row['distance_savings']:10.2f}{row['distance_with_2opt']:10.2f}"
        print(f"{name:12}{row['robots']:8}{values}")


if __name__ == "__main__":
    main()
