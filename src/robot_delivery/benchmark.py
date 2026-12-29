"""Solve the benchmark instances with the heuristic and with the mathematical model."""

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

from robot_delivery import data
from robot_delivery.milp import LARGE_PROBLEM, MathematicalModel, SolverSettings
from robot_delivery.savings import SavingsHeuristic, two_opt

PARALLEL_RUNS = 3
LOOSE_BIG_M = 10_000


def solve_with_heuristic() -> dict:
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


def _solve_one(path: Path, settings: SolverSettings) -> dict:
    """Solve one benchmark instance with the model, starting from the heuristic solution."""
    problem = data.load_benchmark(path)
    heuristic = two_opt(SavingsHeuristic(problem).solve())
    model = MathematicalModel(problem)
    result = model.solve(settings, start=heuristic)
    result.solution.check()
    return {
        "instance": problem.name,
        "max_robots": problem.max_robots,
        "capacity": problem.robot.capacity,
        "battery": problem.robot.battery,
        "heuristic_robots": len(heuristic.routes),
        "heuristic_distance": round(heuristic.distance, 2),
        "model_robots": len(result.solution.routes),
        "model_distance": round(result.solution.distance, 2),
        "heuristic_cost": round(heuristic.cost, 2),
        "model_cost": round(result.solution.cost, 2),
        "lower_bound": round(result.lower_bound, 2),
        "gap": round(result.gap, 5),
        "proven_optimal": result.proven_optimal,
        "seconds": round(result.runtime, 1),
        "relaxation_tight_big_m": round(model.relaxation_bound(), 2),
        "relaxation_loose_big_m": round(
            MathematicalModel(problem, big_m=LOOSE_BIG_M).relaxation_bound(), 2
        ),
        "model_routes": sorted(result.solution.routes),
    }


def solve_with_model(time_limit: float) -> dict:
    """Solve all benchmark instances with the model, a few at a time."""
    threads = max(1, (os.cpu_count() or 1) // PARALLEL_RUNS)
    settings = replace(LARGE_PROBLEM, time_limit=time_limit, threads=threads)
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        rows = list(pool.map(partial(_solve_one, settings=settings), data.benchmark_files()))
    return {"settings": asdict(settings), "instances": rows}
