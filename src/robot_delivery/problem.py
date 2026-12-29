"""Classes that describe a delivery problem."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property


@dataclass(frozen=True)
class Location:
    """The depot or a customer. Times are in minutes."""

    id: int
    x: float
    y: float
    demand: float
    earliest: float
    latest: float
    service_time: float


@dataclass(frozen=True)
class Robot:
    """The features shared by all robots."""

    capacity: float
    speed: float  # distance per minute
    cost: float = 0  # fixed cost of using one robot
    battery: float = math.inf
    consumption: float = 0  # battery used per unit of distance


@dataclass(frozen=True)
class Problem:
    """A depot (location 0), its customers and the robots that serve them."""

    name: str
    locations: tuple[Location, ...]
    robot: Robot
    distance_function: Callable[[Location, Location], float]
    max_robots: int | None = None  # None: no limit

    @property
    def customers(self) -> range:
        """Return the indices of all customers."""
        return range(1, len(self.locations))

    @cached_property
    def distance(self) -> list[list[float]]:
        """Return the distances between all pairs of locations."""
        return [[self.distance_function(a, b) for b in self.locations] for a in self.locations]

    def travel_time(self, i: int, j: int) -> float:
        """Return the minutes needed to drive from location i to location j."""
        return self.distance[i][j] / self.robot.speed

    def energy(self, i: int, j: int) -> float:
        """Return the battery charge used to drive from location i to location j."""
        return self.distance[i][j] * self.robot.consumption

    @property
    def min_robots(self) -> int:
        """Return the smallest number of robots that can carry the total demand."""
        # The small margin keeps rounding errors in the sum from adding a robot.
        total = sum(c.demand for c in self.locations)
        return math.ceil(total / self.robot.capacity - 1e-6)


def haversine(a: Location, b: Location) -> float:
    """Return the distance in km between two points given by latitude (x) and longitude (y)."""
    lat_a, lat_b = math.radians(a.x), math.radians(b.x)
    half_lat = (lat_b - lat_a) / 2
    half_lon = math.radians(b.y - a.y) / 2
    h = math.sin(half_lat) ** 2 + math.cos(lat_a) * math.cos(lat_b) * math.sin(half_lon) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def euclidean(a: Location, b: Location) -> float:
    """Return the straight-line distance between two points."""
    return math.hypot(a.x - b.x, a.y - b.y)
