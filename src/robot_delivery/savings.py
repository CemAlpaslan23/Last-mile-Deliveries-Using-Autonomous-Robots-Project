"""Savings heuristic with capacity, battery and time window checks."""

from robot_delivery.problem import Problem
from robot_delivery.solution import Route, Solution, find_violation, route_distance


class SavingsHeuristic:
    """Start with one route per customer and join routes, largest saving first."""

    def __init__(self, problem: Problem):
        """Store the problem to solve."""
        self.problem = problem

    def solve(self) -> Solution:
        """Build the routes with the savings method."""
        for customer in self.problem.customers:
            if violation := find_violation(self.problem, (customer,)):
                raise ValueError(f"Customer {customer} cannot be served: {violation} limit.")

        route_of: dict[int, Route] = {c: (c,) for c in self.problem.customers}
        for i, j in self._pairs_by_saving():
            first, second = route_of[i], route_of[j]
            joins_ends = first != second and first[-1] == i and second[0] == j
            if joins_ends and find_violation(self.problem, first + second) is None:
                for customer in first + second:
                    route_of[customer] = first + second
        solution = Solution(self.problem, tuple(dict.fromkeys(route_of.values())))
        solution.check()  # raises an error if there are not enough robots
        return solution

    def _pairs_by_saving(self) -> list[tuple[int, int]]:
        """Return all customer pairs, sorted by the distance saved by visiting j right after i."""
        distance = self.problem.distance
        customers = self.problem.customers
        pairs = [(i, j) for i in customers for j in customers if i != j]
        return sorted(
            pairs,
            key=lambda p: distance[p[0]][0] + distance[0][p[1]] - distance[p[0]][p[1]],
            reverse=True,
        )


def two_opt(solution: Solution) -> Solution:
    """Shorten each route by reversing parts of it, as long as it stays feasible."""
    problem = solution.problem
    return Solution(problem, tuple(_improve(problem, route) for route in solution.routes))


def _improve(problem: Problem, route: Route) -> Route:
    """Apply improving reversals to one route until none is left."""
    improved = True
    while improved:
        improved = False
        for start in range(len(route) - 1):
            for end in range(start + 2, len(route) + 1):
                candidate = route[:start] + route[start:end][::-1] + route[end:]
                shorter = route_distance(problem, candidate) < route_distance(problem, route) - 1e-9
                if shorter and find_violation(problem, candidate) is None:
                    route = candidate
                    improved = True
    return route
