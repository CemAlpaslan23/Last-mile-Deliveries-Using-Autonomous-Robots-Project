# Last-Mile Deliveries Using Autonomous Robots

This project plans routes for small delivery robots on the Sabancı University campus. Each robot has a limited load and battery, and every customer has a time window. The goal is to use as few robots as possible and then to drive the shortest distance.

The problem is solved in two ways:

- **Mathematical model:** a mixed-integer linear programme, solved with Gurobi
- **Savings heuristic:** the Clarke-Wright method with checks for capacity, battery and time windows, followed by 2-opt improvement

The formulas and steps are explained in [Model and heuristic (PDF)](docs/methods.pdf).

## Results

### Campus: 15 customers

| Method | Robots | Distance (km) | Objective |
|---|---|---|---|
| Savings heuristic | 5 | 4.247 | 13,764.247 |
| Savings heuristic + 2-opt | 5 | 4.225 | 13,764.225 |
| Mathematical model | 5 | 4.225 | 13,764.225 |

The objective is the distance plus a fixed cost of 2,752 per robot. The model proves that its solution is optimal, in about 1.5 seconds on my computer. On this problem, the heuristic with 2-opt finds an equally good solution.

![Routes on the campus map](results/campus_routes.png)

The battery is not the limiting factor here. The longest route is 1.22 km and a full battery lasts for 2.4 km. The load is: the total demand is 41 and a robot carries 10, so at least 5 robots are needed.

### Benchmark: 100 customers

The heuristic was also tested on 10 larger instances. They have no battery limit, because their charging stations are not part of this project.

| Instance | Robots | Savings | Savings + 2-opt | Change |
|---|---|---|---|---|
| c101_21 | 14 | 1,164.61 | 1,164.61 | 0.0% |
| c109_21 | 12 | 1,092.78 | 1,076.11 | -1.5% |
| c201_21 | 11 | 1,059.81 | 1,059.81 | 0.0% |
| c208_21 | 10 | 1,034.93 | 974.06 | -5.9% |
| r101_21 | 28 | 1,848.77 | 1,848.77 | 0.0% |
| r112_21 | 11 | 1,026.25 | 1,013.09 | -1.3% |
| r201_21 | 17 | 1,400.27 | 1,398.78 | -0.1% |
| r211_21 | 8 | 924.80 | 909.21 | -1.7% |
| rc101_21 | 25 | 2,140.09 | 2,139.96 | 0.0% |
| rc108_21 | 11 | 1,170.10 | 1,151.36 | -1.6% |

2-opt changes little here because it only reorders customers within a route, and time windows rule out many of those changes.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). This command installs the locked dependencies, solves everything and writes `results/`:

```bash
uv run python -m robot_delivery
```

Other commands:

```bash
uv run pytest                              # tests
uv run --group docs python docs/build.py   # rebuild the PDF
```

The campus model is small enough for the free limited licence that comes with the `gurobipy` package, so no separate Gurobi licence is needed.

## Code structure

```
data/                    campus data and benchmark instances
docs/                    PDF and its Typst source
results/                 route map and summary.json
src/robot_delivery/
  problem.py             Location, Robot and Problem classes
  solution.py            Solution class and the feasibility rules
  savings.py             SavingsHeuristic class and 2-opt
  milp.py                MathematicalModel class
  data.py                loads the data
  plots.py               route map
  __main__.py            command line
tests/
```

The tests compare the model with an exhaustive search on small random problems. All solutions, from both methods, go through the same feasibility check.

## What changed from the first version

This started as an ENS 491/492 graduation project at Sabancı University (2023), done in a group of five. This repository contains my later rework of the code. The first version was three separate scripts. I fixed these problems:

- The heuristic compared kilometres with the battery capacity in watt-hours, so the campus battery limit had no effect. It also ignored service times. It needed 6 robots, and the corrected version needs 5.
- All 10 benchmark results contained routes that broke time window or battery limits, and 20 to 60 of the 100 customers were too far away to reach and return on one charge. Those results are replaced.
- 2-opt did not check whether a shorter route was still feasible.
- The model added driving times in hours to time windows in minutes. It also did not check the battery or the closing time on the way back to the depot.
- After two hours, the old model still had an optimality gap of 80%. Tighter constraints and a lower bound on the number of robots now allow a proof of optimality.

## Limitations

- Distances are straight lines. Real campus paths are longer.
- Speed and battery use are constant and do not depend on slopes, load or weather.
- Each robot makes one trip and does not recharge.
- For the benchmark there is no optimal solution to compare with, so the quality of the heuristic is only confirmed on the campus problem.

## License

The code is available under the [MIT License](LICENSE). The benchmark data has its own licence, described in [data/README.md](data/README.md).
