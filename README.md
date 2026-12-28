# Last-Mile Deliveries Using Autonomous Robots

This project plans routes for small delivery robots on the Sabancı University campus. Each robot has a limited load and battery, and every customer has a time window. The goal is to use as few robots as possible and then to drive the shortest distance.

The problem is solved in two ways:

- **Mathematical model:** a mixed-integer linear programme, solved with Gurobi
- **Savings heuristic:** the Clarke-Wright method with checks for capacity, battery and time windows, followed by 2-opt improvement

Two documents explain the details:

- [Mathematical model (PDF)](docs/mathematical_model.pdf): formulas, tight big-M constants, Gurobi settings and results
- [Savings heuristic (PDF)](docs/savings_heuristic.pdf): steps, feasibility checks, 2-opt and results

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

Both methods were also tested on 10 larger instances. The model started from the heuristic solution and had 5 minutes per instance. The gap shows how much shorter the best possible plan could still be, at most.

| Instance | Heuristic: robots | Heuristic: distance | Model: robots | Model: distance | Lower bound | Gap |
|---|---|---|---|---|---|---|
| c101_21 | 14 | 1,164.6 | 12 | 1,037.9 | 1,037.9 | optimal |
| c109_21 | 12 | 1,076.1 | 11 | 921.2 | 717.4 | 22.1% |
| c201_21 | 11 | 1,059.8 | 10 | 937.1 | 852.8 | 9.0% |
| c208_21 | 10 | 974.1 | 10 | 932.6 | 722.1 | 22.6% |
| r101_21 | 28 | 1,848.8 | 19 | 1,533.8 | 1,533.8 | optimal |
| r112_21 | 11 | 1,013.1 | 10 | 955.2 | 719.5 | 24.7% |
| r201_21 | 17 | 1,398.8 | 9 | 1,115.0 | 1,098.1 | 1.5% |
| r211_21 | 8 | 909.2 | 8 | 874.7 | 745.0 | 14.8% |
| rc101_21 | 25 | 2,140.0 | 15 | 1,584.0 | 1,503.8 | 5.1% |
| rc108_21 | 11 | 1,151.4 | 11 | 1,127.1 | 749.5 | 33.5% |

![Heuristic, model and lower bound on the benchmark](results/benchmark.png)

- The heuristic plans are 14% longer than the model's on average. The difference is largest when time windows are short compared with the working day (up to 35%) and small for most instances with wide ones.
- The model proves optimality for two instances in about 0.1 seconds. For instances with wide time windows, large gaps remain after 5 minutes.
- The robots have a capacity of 200 and no battery limit, because the charging stations of the original data are not part of this project. The number of robots is not limited, and every customer can be reached in time, so all instances are feasible.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). This command installs the locked dependencies, solves the campus problem and runs the heuristic on the benchmark:

```bash
uv run python -m robot_delivery
```

Other commands:

```bash
uv run python -m robot_delivery --large-model   # model on the benchmark, about 15 minutes
uv run pytest                                   # tests
uv run --group docs python docs/build.py        # rebuild the PDFs
```

The campus model is small enough for the free limited licence that comes with the `gurobipy` package, so no separate Gurobi licence is needed. The option `--large-model` needs a full licence, which is free for academic use. Its results depend on the speed of the computer, because of the time limit.

## Code structure

```
data/                    campus data and benchmark instances
docs/                    PDFs and their Typst sources
results/                 charts and results as JSON
src/robot_delivery/
  problem.py             Location, Robot and Problem classes
  solution.py            Solution class and the feasibility rules
  savings.py             SavingsHeuristic class and 2-opt
  milp.py                MathematicalModel class and Gurobi settings
  benchmark.py           runs both methods on the benchmark
  data.py                loads the data
  plots.py               charts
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
- After two hours, the old model still had an optimality gap of 80%. A lower bound on the number of robots now allows a proof of optimality within seconds. Every big-M constraint also has its own tight constant now, where the old model used 10,000,000,000 for all time constraints.

## Limitations

- Distances are straight lines. Real campus paths are longer.
- Speed and battery use are constant and do not depend on slopes, load or weather.
- Each robot makes one trip and does not recharge.
- For 8 of the 10 benchmark instances, the best possible plan is not known.
- The heuristic is weak when time windows are short.

## License

The code is available under the [MIT License](LICENSE). The benchmark data has its own licence, described in [data/README.md](data/README.md).
