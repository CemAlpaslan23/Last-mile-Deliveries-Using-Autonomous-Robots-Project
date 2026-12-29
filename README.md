# Last-Mile Deliveries Using Autonomous Robots

This project plans routes for small delivery robots on the Sabancı University campus. There are 5 robots for 15 customers. Each robot has a limited load and battery, and every customer has a time window. The goal is to use as few robots as possible and then to drive the shortest distance.

The problem is solved in two ways:

- **Mathematical model:** a mixed-integer linear program, solved with Gurobi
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

The battery is not the limiting factor here. The longest route is 1.22 km and a full battery lasts for 2.4 km. The load is: the total demand is 41 and a robot carries 10, so all 5 robots are needed.

### Benchmark: 100 customers

Both methods were also tested on 10 larger instances, with the same model, constraints and objective as on the campus. The model started from the heuristic solution and had 30 minutes per instance. The gap shows by how much the objective could still be improved, at most.

| Instance | Robots available | Heuristic: robots | Heuristic: distance | Model: robots | Model: distance | Model: objective | Lower bound | Gap |
|---|---|---|---|---|---|---|---|---|
| c101_21 | 15 | 15 | 1,274.2 | 12 | 1,164.3 | 34,188 | 34,188 | optimal |
| c109_21 | 14 | 14 | 1,181.3 | 11 | 1,098.4 | 31,370 | 28,293 | 9.8% |
| c201_21 | 6 | 6 | 775.0 | 6 | 720.0 | 17,232 | 11,729 | 31.9% |
| c208_21 | 6 | 6 | 736.2 | 5 | 710.4 | 14,470 | 8,840 | 38.9% |
| r101_21 | 28 | 28 | 1,848.8 | 16 | 1,649.8 | 45,682 | 45,682 | optimal |
| r112_21 | 11 | 11 | 1,029.8 | 10 | 957.3 | 28,477 | 22,735 | 20.2% |
| r201_21 | 17 | 17 | 1,391.1 | 9 | 1,142.3 | 25,910 | 6,654 | 74.3% |
| r211_21 | 8 | 8 | 892.1 | 7 | 854.7 | 20,119 | 6,174 | 69.3% |
| rc101_21 | 25 | 25 | 2,135.5 | 16 | 1,718.5 | 45,751 | 34,691 | 24.2% |
| rc108_21 | 13 | 13 | 1,353.8 | 13 | 1,324.3 | 37,100 | 25,539 | 31.2% |

![Heuristic, model and lower bound on the benchmark](results/benchmark.png)

- The heuristic needs 143 robots in total and the model 105. The heuristic plans are also 10% longer on average. The difference is largest when time windows are short compared with the working day.
- The model proves optimality for two instances within 10 seconds. For the others, gaps of 10% to 74% remain after 30 minutes. The gaps are largest for r201 and r211: one robot can carry a large load there, so the lower bound assumes far fewer robots than the time windows allow.
- I chose the robots for each instance, because the original vehicles depend on charging stations, which this project does not have:

| Instances | Capacity | Battery range |
|---|---|---|
| c101, c109, r101, r112, rc101, rc108 | 200 | 120 |
| c201, c208 | 700 | 150 |
| r201, r211 | 1,000 | 150 |

The farthest customer needs 117.05 to get there and back, so every customer can be served. The instances with a long working day have larger robots. The number of robots available is the number that the heuristic needs, so every instance has a feasible plan. These values are set by hand in `src/robot_delivery/data.py`.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). This command installs the locked dependencies, solves the campus problem and runs the heuristic on the benchmark:

```bash
uv run python -m robot_delivery
```

Other commands:

```bash
uv run python -m robot_delivery --large-model   # model on the benchmark, about 1.5 hours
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

The mathematical model itself is the one from the project. The added solver improvements are listed in the PDF, together with two new rules: robots must return before the depot closes, and the number of robots is limited. The PDF also corrects one detail: constraint 12 holds for the customers only, not for the depot.

## Limitations

- Distances are straight lines. Real campus paths are longer.
- Speed and battery use are constant and do not depend on slopes, load or weather.
- Each robot makes one trip and does not recharge.
- The number, capacity and battery range of the benchmark robots are assumptions and not part of the instance files used here.
- For 8 of the 10 benchmark instances, the best possible plan is not known.
- The heuristic is weak when time windows are short.

## License

The code is available under the [MIT License](LICENSE). The benchmark data has its own licence, described in [data/README.md](data/README.md).
