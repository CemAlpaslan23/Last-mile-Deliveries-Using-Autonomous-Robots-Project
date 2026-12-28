"""Small problems and an exhaustive search for the tests."""

import random
from itertools import combinations, permutations

from robot_delivery.problem import Location, Problem, Robot, euclidean
from robot_delivery.solution import Solution, find_violation

ROBOT = Robot(capacity=10, speed=1, cost=100, battery=60, consumption=1)


def make_problem(*customers: Location, robot: Robot = ROBOT, closing: float = 200) -> Problem:
    """Return a problem with a depot at the origin and the given customers."""
    depot = Location(0, 0, 0, 0, 0, closing, 0)
    return Problem("test", (depot, *customers), robot, euclidean)


def random_problem(seed: int, size: int = 5) -> Problem:
    """Return a random problem in which every customer can be served alone."""
    rng = random.Random(seed)
    customers = []
    for i in range(1, size + 1):
        earliest = rng.randint(0, 60)
        customers.append(
            Location(
                id=i,
                x=rng.randint(-15, 15),
                y=rng.randint(-15, 15),
                demand=rng.randint(1, 5),
                earliest=earliest,
                latest=earliest + rng.randint(25, 60),
                service_time=5,
            )
        )
    return make_problem(*customers)


def best_cost(problem: Problem) -> float:
    """Try every possible set of routes and return the lowest cost."""
    size = len(problem.customers)
    best = float("inf")
    for order in permutations(problem.customers):
        for count in range(size):
            for cuts in combinations(range(1, size), count):
                bounds = (0, *cuts, size)
                routes = tuple(order[a:b] for a, b in zip(bounds, bounds[1:], strict=False))
                if all(find_violation(problem, route) is None for route in routes):
                    best = min(best, Solution(problem, routes).cost)
    return best
