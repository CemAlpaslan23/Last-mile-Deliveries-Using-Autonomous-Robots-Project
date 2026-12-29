"""Mixed-integer linear programming model, solved with Gurobi."""

import math
from dataclasses import dataclass

import gurobipy as gp
from gurobipy import GRB

from robot_delivery.problem import Problem
from robot_delivery.solution import TOLERANCE, Route, Solution


@dataclass(frozen=True)
class SolverSettings:
    """Gurobi parameters. The default of -1 lets Gurobi decide."""

    time_limit: float = 300  # seconds
    mip_gap: float = 0  # stop at this relative gap
    mip_gap_abs: float = 1e-4  # stop at this absolute gap
    mip_focus: int = 0  # 1: find good solutions, 2: prove optimality, 3: raise the bound
    cuts: int = -1  # 0 (none) to 3 (very aggressive)
    presolve: int = -1  # 0 (off) to 2 (aggressive)
    symmetry: int = -1  # 0 (off) to 2 (aggressive)
    heuristics: float = 0.05  # share of the time spent on searching for solutions
    integrality_focus: int = 1  # 1: do not exploit rounding tolerances in big-M constraints
    threads: int = 0  # 0: use all processors
    seed: int = 0

    def apply(self, model: gp.Model) -> None:
        """Set the parameters on a Gurobi model."""
        model.Params.TimeLimit = self.time_limit
        model.Params.MIPGap = self.mip_gap
        model.Params.MIPGapAbs = self.mip_gap_abs
        model.Params.MIPFocus = self.mip_focus
        model.Params.Cuts = self.cuts
        model.Params.Presolve = self.presolve
        model.Params.Symmetry = self.symmetry
        model.Params.Heuristics = self.heuristics
        model.Params.IntegralityFocus = self.integrality_focus
        model.Params.Threads = self.threads
        model.Params.Seed = self.seed


# Good solutions matter most on large problems, where optimality is rarely proven.
LARGE_PROBLEM = SolverSettings(mip_focus=1, heuristics=0.3)


@dataclass(frozen=True)
class ModelResult:
    """The best solution found and what Gurobi knows about its quality."""

    solution: Solution
    proven_optimal: bool
    lower_bound: float
    runtime: float  # seconds

    @property
    def gap(self) -> float:
        """Return how far the solution can be from the optimum, as a share of its cost."""
        return max(0.0, 1 - self.lower_bound / self.solution.cost)


class MathematicalModel:
    """Vehicle routing model with time windows, robot capacity and battery limits."""

    def __init__(self, problem: Problem, big_m: float | None = None):
        """Build the model. A value for big_m replaces the tight constants, for comparison."""
        self.problem = problem
        self.big_m = big_m
        self.nodes = range(len(problem.locations))
        self.has_battery_limit = math.isfinite(problem.robot.battery)
        self._tighten_bounds()
        self.arcs = [(i, j) for i in self.nodes for j in self.nodes if self._can_follow(i, j)]
        self.model = gp.Model(problem.name)
        self.model.Params.OutputFlag = 0
        self._add_variables()
        self._set_objective()
        self._add_routing_constraints()
        self._add_time_constraints()
        self._add_load_constraints()
        if self.has_battery_limit:
            self._add_battery_constraints()

    def solve(
        self,
        settings: SolverSettings | None = None,
        start: Solution | None = None,
        verbose: bool = False,
    ) -> ModelResult:
        """Solve the model, optionally starting from a known solution."""
        self.model.Params.OutputFlag = int(verbose)
        (settings or SolverSettings()).apply(self.model)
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

    def relaxation_bound(self) -> float:
        """Return the lower bound without integer rules, before Gurobi improves the model."""
        self.model.update()
        relaxation = self.model.relax()
        relaxation.Params.OutputFlag = 0
        relaxation.Params.Presolve = 0
        relaxation.optimize()
        return relaxation.ObjVal

    def _big_m(self, tight: float) -> float:
        """Return the tight constant of one constraint, or the fixed value if one was given."""
        return max(0, tight) if self.big_m is None else self.big_m

    def _tighten_bounds(self) -> None:
        """Find the smallest possible range for the time, load and battery at each location."""
        problem, robot, depot = self.problem, self.problem.robot, self.problem.locations[0]
        opening = depot.earliest + depot.service_time
        self.earliest, self.latest = [depot.earliest], [depot.latest]
        for i in problem.customers:
            place = problem.locations[i]
            self.earliest.append(max(place.earliest, opening + problem.travel_time(0, i)))
            last_start = depot.latest - place.service_time - problem.travel_time(i, 0)
            self.latest.append(min(place.latest, last_start))
        # A robot needs enough charge to return, and has used some to get to the customer.
        self.min_battery = [problem.energy(i, 0) for i in self.nodes]
        self.max_battery = [robot.battery - problem.energy(0, i) for i in self.nodes]
        self.min_battery[0] = robot.battery  # Constraint 11: robots leave with a full battery

    def _can_follow(self, i: int, j: int) -> bool:
        """Return False for trips from i to j that can never be part of a feasible route."""
        if i == j:
            return False
        if i == 0 or j == 0:
            return True
        a, b = self.problem.locations[i], self.problem.locations[j]
        arrival = self.earliest[i] + a.service_time + self.problem.travel_time(i, j)
        charge = self.max_battery[i] - self.problem.energy(i, j)
        return (
            arrival <= self.latest[j] + TOLERANCE
            and a.demand + b.demand <= self.problem.robot.capacity + TOLERANCE
            and charge >= self.min_battery[j] - TOLERANCE
        )

    def _add_variables(self) -> None:
        """Add the trips and the time, load and battery at each location."""
        demand = [place.demand for place in self.problem.locations]
        add = self.model.addVars
        # Constraint 13: x is binary
        self.x = add(self.arcs, vtype=GRB.BINARY, name="x")
        # Constraints 5 and 14: service starts within the (tightened) time window
        self.start = add(self.nodes, lb=self.earliest, ub=self.latest, name="start")
        # Constraints 7, 8 and 15: the load covers the demand and fits in the robot
        self.load = add(self.nodes, lb=demand, ub=self.problem.robot.capacity, name="load")
        if self.has_battery_limit:
            # Constraints 11, 12 and 16: start full and keep enough charge to return
            self.battery = add(self.nodes, lb=self.min_battery, ub=self.max_battery, name="battery")

    def _set_objective(self) -> None:
        """Minimise the total distance plus the fixed cost of the robots."""
        # Objective (1)
        distance = gp.quicksum(self.problem.distance[i][j] * self.x[i, j] for i, j in self.arcs)
        self.model.setObjective(distance + self.problem.robot.cost * self.x.sum(0, "*"))

    def _add_routing_constraints(self) -> None:
        """Visit every customer once and use enough robots for the total demand."""
        customers = self.problem.customers
        # Constraint 2: leave every customer once
        self.model.addConstrs((self.x.sum(i, "*") == 1 for i in customers), name="leave")
        # Constraint 3: arrive at every customer once
        self.model.addConstrs((self.x.sum("*", j) == 1 for j in customers), name="arrive")
        # Constraint 9: minimum number of robots, raised from 1 to what the demand needs
        self.model.addConstr(self.x.sum(0, "*") >= self.problem.min_robots, name="min_robots")
        # Fleet size: no more robots than there are
        if self.problem.max_robots is not None:
            self.model.addConstr(self.x.sum(0, "*") <= self.problem.max_robots, name="max_robots")

    def _add_time_constraints(self) -> None:
        """Start service at j only after serving i and driving to j."""
        for i, j in self.arcs:
            if j != 0:
                duration = self.problem.locations[i].service_time + self.problem.travel_time(i, j)
                big_m = self._big_m(self.latest[i] + duration - self.earliest[j])
                # Constraint 4: service times along a route, with a tight big-M
                self.model.addConstr(
                    self.start[j] >= self.start[i] + duration - big_m * (1 - self.x[i, j])
                )

    def _add_load_constraints(self) -> None:
        """Reduce the load by the demand of each customer that is served."""
        capacity = self.problem.robot.capacity
        for i, j in self.arcs:
            if j != 0:
                demand = self.problem.locations[i].demand
                # The load after serving i can be 0, so no value below the capacity is valid.
                big_m = self._big_m(capacity)
                # Constraint 6: load along a route, with a tight big-M
                self.model.addConstr(
                    self.load[j] <= self.load[i] - demand + big_m * (1 - self.x[i, j])
                )

    def _add_battery_constraints(self) -> None:
        """Reduce the battery level by the energy used on each trip."""
        for i, j in self.arcs:
            if j != 0:
                energy = self.problem.energy(i, j)
                big_m = self._big_m(self.max_battery[j] - self.min_battery[i] + energy)
                # Constraint 10: battery level along a route, with a tight big-M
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
