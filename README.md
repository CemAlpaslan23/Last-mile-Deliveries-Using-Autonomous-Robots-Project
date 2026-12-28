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

Both methods were also tested on 10 larger instances, with the same model, constraints and objective as on the campus. The model started from the heuristic solution and had 5 minutes per instance. The gap shows by how much the objective could still be improved, at most.

| Instance | Heuristic: robots | Heuristic: distance | Model: robots | Model: distance | Model: objective | Lower bound | Gap |
|---|---|---|---|---|---|---|---|
| c101_21 | 15 | 1,274.2 | 12 | 1,164.3 | 34,188 | 34,188 | optimal |
| c109_21 | 14 | 1,181.3 | 12 | 1,091.8 | 34,116 | 28,262 | 17.2% |
| c201_21 | 12 | 1,210.5 | 11 | 1,104.7 | 31,377 | 28,499 | 9.2% |
| c208_21 | 11 | 1,145.3 | 11 | 1,111.5 | 31,384 | 28,293 | 9.8% |
| r101_21 | 28 | 1,848.8 | 16 | 1,649.8 | 45,682 | 45,682 | optimal |
| r112_21 | 11 | 1,029.8 | 10 | 950.7 | 28,471 | 22,734 | 20.1% |
| r201_21 | 17 | 1,398.8 | 11 | 1,186.6 | 31,459 | 23,098 | 26.6% |
| r211_21 | 12 | 1,043.1 | 9 | 904.8 | 25,673 | 22,761 | 11.3% |
| rc101_21 | 25 | 2,135.5 | 16 | 1,719.7 | 45,752 | 32,376 | 29.2% |
| rc108_21 | 13 | 1,353.8 | 13 | 1,333.7 | 37,110 | 25,534 | 31.2% |

![Heuristic, model and lower bound on the benchmark](results/benchmark.png)

- The heuristic needs 158 robots in total and the model 121. The heuristic plans are also 11% longer on average. The difference is largest when time windows are short compared with the working day.
- The model proves optimality for two instances within 5 seconds. For the others, gaps of 9% to 31% remain after 5 minutes.
- Robots have a capacity of 200 and one battery charge for a distance of 120. There are no charging stations. I chose 120 because the farthest customer needs 117.05 to get there and back, so every customer can be served and all instances are feasible.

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
- The code of the model added driving times in hours to time windows in minutes. It also left out the battery check for the way back to the depot, which is part of the model in the project report.
- After two hours, the old model still had an optimality gap of 80%. A lower bound on the number of robots now allows a proof of optimality within seconds. Every big-M constraint also has its own tight constant now, where the old code used 10,000,000,000 for all time constraints.

The mathematical model itself is the one from the project. The added solver improvements are listed in the PDF, together with one new rule: robots must return before the depot closes.

## Limitations

- Distances are straight lines. Real campus paths are longer.
- Speed and battery use are constant and do not depend on slopes, load or weather.
- Each robot makes one trip and does not recharge.
- The battery range of the benchmark robots is an assumption and not part of the original data.
- For 8 of the 10 benchmark instances, the best possible plan is not known.
- The heuristic is weak when time windows are short.

## License

The code is available under the [MIT License](LICENSE). The benchmark data has its own licence, described in [data/README.md](data/README.md).
