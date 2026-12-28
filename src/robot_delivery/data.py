"""Load the campus data and the benchmark instances."""

import csv
from pathlib import Path

from robot_delivery.problem import Location, Problem, Robot, euclidean, haversine

DATA = Path("data")

# Based on the Starship delivery robot. A full battery (1260 Wh) lasts for 2.4 km.
CAMPUS_ROBOT = Robot(capacity=10, speed=6 / 60, cost=2752, battery=1260, consumption=1260 / 2.4)

# There are no charging stations, so one charge must cover the whole route. The farthest customer
# needs 117.05 to get there and back. 120 is the smallest round value that can reach everyone.
BENCHMARK_ROBOT = Robot(capacity=200, speed=1, cost=2752, battery=120, consumption=1)


def load_campus(path: Path = DATA / "campus.csv") -> Problem:
    """Load the depot and 15 customers on the Sabanci University campus."""
    with path.open(newline="") as file:
        rows = [list(row.values()) for row in csv.DictReader(file)]
    locations = tuple(Location(int(row[0]), *map(float, row[1:])) for row in rows)
    return Problem("campus", locations, CAMPUS_ROBOT, haversine)


def load_benchmark(path: Path) -> Problem:
    """Load a benchmark instance with one depot and 100 customers."""
    lines = [line.split() for line in path.read_text().splitlines()[1:] if line.strip()]
    locations = tuple(Location(i, *map(float, row[2:])) for i, row in enumerate(lines))
    return Problem(path.stem, locations, BENCHMARK_ROBOT, euclidean)


def benchmark_files(folder: Path = DATA / "benchmark") -> list[Path]:
    """Return all benchmark files in alphabetical order."""
    return sorted(folder.glob("*.txt"))
