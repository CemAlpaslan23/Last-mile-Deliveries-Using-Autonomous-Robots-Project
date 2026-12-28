"""Mixed-integer linear programming model, solved with Gurobi."""

from dataclasses import dataclass

import gurobipy as gp
from gurobipy import GRB

from robot_delivery.problem import Problem
from robot_delivery.solution import Route, Solution


@dataclass(frozen=True)
class ModelResult:
    """The best solution found and what Gurobi knows about its quality."""

    solution: Solution
    proven_optimal: bool
    lower_bound: float
    runtime: float  # seconds


class MathematicalModel:
    """Vehicle routing model with time windows, robot capacity and battery limits."""

    def __init__(self, problem: Problem):
        """Create the variables, objective and constraints."""
        self.problem = problem
        self.nodes = range(len(problem.locations))
        self.arcs = [(i, j) for i in self.nodes for j in self.nodes if self._can_follow(i, j)]
        self.model = gp.Model(problem.name)
        self._add_variables()
        self._set_objective()
        self._add_routing_constraints()
        self._add_time_constraints()
        self._add_load_constraints()
        self._add_battery_constraints()

    def solve(
        self, time_limit: float = 300, start: Solution | None = None, verbose: bool = False
    ) -> ModelResult:
        """Solve the model, optionally starting from a known solution."""
        self.model.Params.OutputFlag = int(verbose)
        self.model.Params.TimeLimit = time_limit
        self.model.Params.MIPGap = 0
        self.model.Params.MIPGapAbs = 1e-4
        self.model.Params.Seed = 0
        if start is not None:
            self._set_start(start)
        self.model.optimize()
        if self.model.SolCount == 0:
            raise RuntimeError(f"Gurobi found no solution (status {self.model.Status}).")
        return ModelResult(
            solution=Solution(self.problem, self._read_routes()),
            proven_optimal=self.model.Status == GRB.OPTIMAL,
            lower_bound=self.model.ObjBound,
            runtime=self.model.Runtime,
        )

    def _can_follow(self, i: int, j: int) -> bool:
        """Return False for trips from i to j that can never be part of a feasible route."""
        a, b = self.problem.locations[i], self.problem.locations[j]
        on_time = a.earliest + a.service_time + self.problem.travel_time(i, j) <= b.latest
        return i != j and on_time and a.demand + b.demand <= self.problem.robot.capacity

    def _add_variables(self) -> None:
        """Add the trips and the time, load and battery level at each location."""
        locations, robot = self.problem.locations, self.problem.robot
        self.x = self.model.addVars(self.arcs, vtype=GRB.BINARY, name="x")
        self.start = self.model.addVars(
            self.nodes,
            lb=[c.earliest for c in locations],
            ub=[c.latest for c in locations],
            name="start",
        )
        self.load = self.model.addVars(
            self.nodes, lb=[c.demand for c in locations], ub=robot.capacity, name="load"
        )
        self.battery = self.model.addVars(self.nodes, ub=robot.battery, name="battery")

    def _set_objective(self) -> None:
        """Minimise the total distance plus the fixed cost of the robots."""
        distance = gp.quicksum(self.problem.distance[i][j] * self.x[i, j] for i, j in self.arcs)
        self.model.setObjective(distance + self.problem.robot.cost * self.x.sum(0, "*"))

    def _add_routing_constraints(self) -> None:
        """Visit every customer once and use enough robots to carry the total demand."""
        customers = self.problem.customers
        self.model.addConstrs((self.x.sum(i, "*") == 1 for i in customers), name="leave")
        self.model.addConstrs((self.x.sum("*", j) == 1 for j in customers), name="arrive")
        self.model.addConstr(self.x.sum(0, "*") >= self.problem.min_robots, name="min_robots")

    def _add_time_constraints(self) -> None:
        """Allow time for service and driving, and return before the depot closes."""
        for i, j in self.arcs:
            a, b = self.problem.locations[i], self.problem.locations[j]
            duration = a.service_time + self.problem.travel_time(i, j)
            if j == 0:
                self.model.addConstr(self.start[i] + duration * self.x[i, 0] <= b.latest)
            else:
                big_m = max(0, a.latest + duration - b.earliest)
                self.model.addConstr(
                    self.start[j] >= self.start[i] + duration - big_m * (1 - self.x[i, j])
                )

    def _add_load_constraints(self) -> None:
        """Reduce the load by the demand of each customer that is served."""
        capacity = self.problem.robot.capacity
        for i, j in self.arcs:
            if j != 0:
                demand = self.problem.locations[i].demand
                self.model.addConstr(
                    self.load[j] <= self.load[i] - demand + capacity * (1 - self.x[i, j])
                )

    def _add_battery_constraints(self) -> None:
        """Reduce the battery level with each trip and keep enough charge to return."""
        capacity = self.problem.robot.battery
        for i, j in self.arcs:
            energy = self.problem.energy(i, j)
            if j == 0:
                self.model.addConstr(self.battery[i] >= energy * self.x[i, 0])
            else:
                big_m = capacity + energy
                self.model.addConstr(
                    self.battery[j] <= self.battery[i] - energy + big_m * (1 - self.x[i, j])
                )

    def _set_start(self, solution: Solution) -> None:
        """Give Gurobi the trips of a known solution as a starting point."""
        used = set()
        for route in solution.routes:
            stops = (0, *route, 0)
            used.update(zip(stops, stops[1:], strict=False))
        for arc in self.arcs:
            self.x[arc].Start = int(arc in used)

    def _read_routes(self) -> tuple[Route, ...]:
        """Follow the chosen trips from the depot to build the routes."""
        chosen = [arc for arc in self.arcs if self.x[arc].X > 0.5]
        next_stop = {i: j for i, j in chosen if i != 0}
        routes = []
        for i, first in chosen:
            if i == 0:
                route = [first]
                while next_stop[route[-1]] != 0:
                    route.append(next_stop[route[-1]])
                routes.append(tuple(route))
        return tuple(routes)
