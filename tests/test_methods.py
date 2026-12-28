import math
from dataclasses import replace

import pytest
from helpers import best_cost, make_problem, random_problem

from robot_delivery import data
from robot_delivery.milp import LARGE_PROBLEM, MathematicalModel
from robot_delivery.problem import Location
from robot_delivery.savings import SavingsHeuristic, two_opt
from robot_delivery.solution import Solution


@pytest.mark.parametrize("seed", range(6))
def test_mathematical_model_finds_the_optimum(seed):
    """Compare the model with an exhaustive search on small random problems."""
    problem = random_problem(seed)
    result = MathematicalModel(problem).solve()
    result.solution.check()
    assert result.proven_optimal
    assert result.solution.cost == pytest.approx(best_cost(problem), abs=1e-3)


@pytest.mark.parametrize("seed", range(6))
def test_tight_big_m_is_stronger_and_keeps_the_optimum(seed):
    """Check that tight constants give the same optimum and a lower bound at least as good."""
    problem = random_problem(seed)
    tight, loose = MathematicalModel(problem), MathematicalModel(problem, big_m=10_000)
    assert tight.relaxation_bound() >= loose.relaxation_bound() - 1e-6
    costs = [model.solve().solution.cost for model in (tight, loose)]
    assert costs[0] == pytest.approx(costs[1], abs=1e-3)


def test_solver_settings_start_and_no_battery_limit():
    """Check the large-problem settings on a problem without a battery limit."""
    limited = random_problem(1)
    problem = replace(limited, robot=replace(limited.robot, battery=math.inf, consumption=0))
    start = SavingsHeuristic(problem).solve()
    result = MathematicalModel(problem).solve(LARGE_PROBLEM, start=start)
    result.solution.check()
    assert result.gap == pytest.approx(0, abs=1e-6)
    assert result.solution.cost == pytest.approx(best_cost(problem), abs=1e-3)


@pytest.mark.parametrize("seed", range(6))
def test_heuristic_is_feasible_and_not_better_than_the_optimum(seed):
    """Check the heuristic against the same exhaustive search."""
    problem = random_problem(seed)
    solution = two_opt(SavingsHeuristic(problem).solve())
    solution.check()
    assert solution.cost >= best_cost(problem) - 1e-6


def test_heuristic_rejects_a_customer_that_nobody_can_serve():
    """Check that an impossible customer gives a clear error."""
    problem = make_problem(Location(1, 40, 0, 1, 0, 99, 0))
    with pytest.raises(ValueError, match="Customer 1 cannot be served: battery"):
        SavingsHeuristic(problem).solve()


def test_two_opt_removes_a_crossing():
    """Check that a route that crosses itself gets shorter."""
    square = [(0, 5), (5, 5), (5, 0)]
    problem = make_problem(*(Location(i, *p, 1, 0, 199, 0) for i, p in enumerate(square, 1)))
    improved = two_opt(Solution(problem, ((2, 1, 3),)))
    assert improved.distance == pytest.approx(20)


def test_two_opt_respects_time_windows():
    """Check that a shorter route is refused when it makes a customer late."""
    problem = make_problem(
        Location(1, 0, 5, 1, 30, 199, 0),
        Location(2, 5, 5, 1, 0, 8, 0),
        Location(3, 5, 0, 1, 30, 199, 0),
    )
    route = ((2, 1, 3),)
    assert two_opt(Solution(problem, route)).routes == route


def test_campus_heuristic_matches_the_model():
    """Check the campus results that are reported in the README."""
    problem = data.load_campus()
    heuristic = two_opt(SavingsHeuristic(problem).solve())
    result = MathematicalModel(problem).solve()
    result.solution.check()
    assert result.proven_optimal
    assert len(heuristic.routes) == len(result.solution.routes) == problem.min_robots == 5
    assert heuristic.distance == pytest.approx(result.solution.distance, abs=1e-3)


@pytest.mark.parametrize("path", data.benchmark_files(), ids=lambda path: path.stem)
def test_benchmark_solutions_are_feasible(path):
    """Check that every benchmark route follows the rules and that 2-opt does no harm."""
    problem = data.load_benchmark(path)
    assert len(problem.customers) == 100
    savings = SavingsHeuristic(problem).solve()
    improved = two_opt(savings)
    savings.check()
    improved.check()
    assert improved.distance <= savings.distance
