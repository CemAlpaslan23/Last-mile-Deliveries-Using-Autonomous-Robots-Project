"""Load the campus data and the benchmark instances."""

import csv
from pathlib import Path

from robot_delivery.problem import Location, Problem, Robot, euclidean, haversine

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

# Based on the Starship delivery robot. A full battery (1260 Wh) lasts for 2.4 km.
CAMPUS_ROBOT = Robot(capacity=10, speed=6 / 60, cost=2752, battery=1260, consumption=1260 / 2.4)
CAMPUS_ROBOTS = 5

# There are no charging stations, so one charge must cover the whole route. The farthest customer
# needs 117.05 to get there and back. 120 is the smallest round value that can reach everyone.
# Instances of type 2 have a long working day, so their robots have a larger battery and capacity.
SMALL_ROBOT = Robot(capacity=200, speed=1, cost=2752, battery=120, consumption=1)
C2_ROBOT = Robot(capacity=700, speed=1, cost=2752, battery=150, consumption=1)
R2_ROBOT = Robot(capacity=1000, speed=1, cost=2752, battery=150, consumption=1)

# Robot type and number of robots per instance. The savings heuristic needs this many robots,
# so a feasible plan exists for every instance.
BENCHMARK_FLEETS = {
    "c101_21": (SMALL_ROBOT, 15),
    "c109_21": (SMALL_ROBOT, 14),
    "c201_21": (C2_ROBOT, 6),
    "c208_21": (C2_ROBOT, 6),
    "r101_21": (SMALL_ROBOT, 28),
    "r112_21": (SMALL_ROBOT, 11),
    "r201_21": (R2_ROBOT, 17),
    "r211_21": (R2_ROBOT, 8),
    "rc101_21": (SMALL_ROBOT, 25),
    "rc108_21": (SMALL_ROBOT, 13),
}


def load_campus(path: Path = DATA / "campus.csv") -> Problem:
    """Load the depot and 15 customers on the Sabanci University campus."""
    with path.open(newline="") as file:
        rows = [list(row.values()) for row in csv.DictReader(file)]
    locations = tuple(Location(int(row[0]), *map(float, row[1:])) for row in rows)
    return Problem("campus", locations, CAMPUS_ROBOT, haversine, CAMPUS_ROBOTS)


def load_benchmark(path: Path) -> Problem:
    """Load a benchmark instance with one depot and 100 customers."""
    lines = [line.split() for line in path.read_text().splitlines()[1:] if line.strip()]
    locations = tuple(Location(i, *map(float, row[2:])) for i, row in enumerate(lines))
    robot, max_robots = BENCHMARK_FLEETS[path.stem]
    return Problem(path.stem, locations, robot, euclidean, max_robots)


def benchmark_files(folder: Path = DATA / "benchmark") -> list[Path]:
    """Return all benchmark files in alphabetical order."""
    return sorted(folder.glob("*.txt"))
