"""Routes and the rules they have to follow."""

from dataclasses import dataclass

from robot_delivery.problem import Problem

Route = tuple[int, ...]  # customers in visiting order, without the depot

TOLERANCE = 1e-6


def route_distance(problem: Problem, route: Route) -> float:
    """Return the length of a route, including the trips from and to the depot."""
    stops = (0, *route, 0)
    return sum(problem.distance[i][j] for i, j in zip(stops, stops[1:], strict=False))


def find_violation(problem: Problem, route: Route) -> str | None:
    """Return the first rule that a route breaks, or None if the route is feasible."""
    robot = problem.robot
    if sum(problem.locations[i].demand for i in route) > robot.capacity + TOLERANCE:
        return "capacity"
    if route_distance(problem, route) * robot.consumption > robot.battery + TOLERANCE:
        return "battery"

    depot = problem.locations[0]
    departure = depot.earliest + depot.service_time
    previous = 0
    for stop in (*route, 0):
        location = problem.locations[stop]
        arrival = departure + problem.travel_time(previous, stop)
        if arrival > location.latest + TOLERANCE:
            return "time window"
        departure = max(arrival, location.earliest) + location.service_time
        previous = stop
    return None


@dataclass(frozen=True)
class Solution:
    """A set of routes, one per robot."""

    problem: Problem
    routes: tuple[Route, ...]

    @property
    def distance(self) -> float:
        """Return the total length of all routes."""
        return sum(route_distance(self.problem, route) for route in self.routes)

    @property
    def cost(self) -> float:
        """Return the objective value: total distance plus the fixed cost of the robots."""
        return self.distance + self.problem.robot.cost * len(self.routes)

    def check(self) -> None:
        """Raise an error if a customer is missed or repeated, or a rule is broken."""
        visited = sorted(customer for route in self.routes for customer in route)
        if visited != list(self.problem.customers):
            raise ValueError("Every customer must be visited exactly once.")
        limit = self.problem.max_robots
        if limit is not None and len(self.routes) > limit:
            raise ValueError(f"The plan needs {len(self.routes)} robots, but only {limit} exist.")
        for route in self.routes:
            if violation := find_violation(self.problem, route):
                raise ValueError(f"Route {route} breaks the {violation} limit.")
