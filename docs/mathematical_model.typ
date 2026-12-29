#import "style.typ": report
#show: report.with("Mathematical Model", "Routing delivery robots with time windows and battery limits")
#set math.equation(numbering: "(1)")
#show ref: it => link(
  it.element.location(),
  numbering("(1)", ..counter(math.equation).at(it.element.location())),
)
#show figure: set block(above: 1.4em, below: 1.4em)

= Problem

A depot sends out identical robots to serve customers with known demands. Each customer is visited exactly once, by one robot, within a time window. Every robot starts at the depot with a full battery, makes one tour and returns before the depot closes. The aim is to use as few robots as possible and, with that number, to drive the shortest total distance.

This is a vehicle routing problem with time windows (VRPTW) and a battery limit. Robots do not recharge during a tour.

= Notation

#table(
  columns: (auto, 1fr),
  table.header([*Symbol*], [*Meaning*]),
  [$V$, $V_0$], [Customers, and customers together with the depot 0],
  [$d_(i j)$, $t_(i j)$], [Distance and driving time from $i$ to $j$],
  [$q_i$, $s_i$], [Demand and service time at $i$. At the depot, $q_0 = 0$ and $s_0$ is the loading time],
  [$e_i$, $l_i$], [Earliest and latest start of service at $i$],
  [$C$, $Q$], [Load capacity and battery capacity of a robot],
  [$h$], [Battery use per unit of distance],
  [$F$], [Fixed cost of using a robot],
  [$K$], [Number of available robots],
)

*Decision variables.* $x_(i j)$ is 1 if a robot drives from $i$ to $j$, otherwise 0. For each location, $b_i$ is the time at which service starts, $u_i$ the load on arrival and $y_i$ the battery level.

= Mathematical model

This is the model of the graduation project, which was done in a group of five. The numbers are the same as in the project report. One small correction was made: @home holds for the customers only. Written for the depot as well, it would limit the first trips of all robots together to one battery.

$ min quad sum_(i,j in V_0) d_(i j) x_(i j) + F sum_(i in V_0) x_(0 i) $ <obj>

subject to

$ sum_(j in V_0) x_(i j) = 1 quad & forall i in V $ <leave>
$ sum_(i in V_0) x_(i j) = 1 quad & forall j in V $ <enter>
$ b_i + s_i + t_(i j) - M (1 - x_(i j)) <= b_j quad & forall i in V_0, j in V $ <time>
$ e_j <= b_j <= l_j quad & forall j in V_0 $ <window>
$ 0 <= u_j <= u_i - q_i x_(i j) + C (1 - x_(i j)) quad & forall i in V_0, j in V, i != j $ <load>
$ 0 <= u_0 <= C quad & $ <loadzero>
$ q_j <= u_j <= C quad & forall j in V_0 $ <loadb>
$ sum_(j in V) x_(0 j) >= 1 quad & $ <robots>
$ 0 <= y_j <= y_i - h d_(i j) x_(i j) + Q (1 - x_(i j)) quad & forall i in V_0, j in V, i != j $ <battery>
$ y_0 = Q quad & $ <full>
$ y_i >= sum_(j in V_0, j != i) h d_(i j) x_(i j) quad & forall i in V $ <home>
$ x_(i j) in {0, 1} quad & forall i, j in V_0 $ <d1>
$ b_i >= 0 quad & forall i in V_0 $ <d2>
$ u_i >= 0 quad & forall i in V_0 $ <d3>
$ y_i >= 0 quad & forall i in V_0 $ <d4>

- @obj: total distance plus the fixed cost of the robots. $F$ is much larger than the distances that can be saved, so fewer robots comes first.
- @leave and @enter: every customer is visited exactly once.
- @time and @window: service at $j$ starts after the service at $i$ and the drive, and within the time window. An early robot waits.
- @load to @loadb: the load decreases by the demand of each customer and always covers the next one.
- @robots: at least one robot leaves the depot.
- @battery to @home: robots start with a full battery, the level drops with the distance, and the charge must cover the next trip, including the trip back to the depot. The first trip of each robot is covered by @battery and @full.
- @d1 to @d4: ranges of the variables.

There are no charging stations, so one charge has to cover the whole route.

= Stronger constraints for the solver

The code solves this model with the same objective and variables. The constraints are written in a stronger form that helps the solver. Two rules are new: the fleet size below, and that a robot must be back when the depot closes, $b_i + s_i + t_(i 0) <= l_0$. The report did not include the return rule. It does not change the campus result, and it has no effect on the benchmark, where the time windows already guarantee it.

*Number of robots.* The robots must carry the total demand, so @robots can be replaced by

$ sum_(j in V) x_(0 j) >= ceil(sum_(i in V) q_i \/ C) $

Every feasible plan satisfies this. On the campus it raises the lower limit from 1 to 5 robots, which is what allows a quick proof of optimality.

*Fleet size.* The number of robots is limited to the $K$ robots that exist, with $K = 5$ on the campus:

$ sum_(j in V) x_(0 j) <= K $

*Tight ranges.* A robot cannot reach $i$ before it has been loaded and has driven there, and it must be able to return:

$ e'_i = max(e_i, e_0 + s_0 + t_(0 i)), quad l'_i = min(l_i, l_0 - s_i - t_(i 0)), quad h d_(i 0) <= y_i <= Q - h d_(0 i) quad forall i in V $

*Tight big-M constants.* @time, @load and @battery must only apply when the trip $(i, j)$ is used. The constant $M$ switches a constraint off when $x_(i j) = 0$. A single very large value works, but it is weak: the solver starts with a relaxed model in which $x_(i j)$ may be a fraction, and with a huge $M$ even a tiny change in $x_(i j)$ makes the constraint meaningless. Huge values also cause rounding problems. So each constraint gets its own smallest valid value:

$ M^"time"_(i j) &= max(0, l'_i + s_i + t_(i j) - e'_j) \
  M^"load"_(i j) &= C \
  M^"battery"_(i j) &= max(0, (Q - h d_(0 j)) - y^"min"_i + h d_(i j)) $

Here $y^"min"_i$ is the lowest possible battery level at $i$: $h d_(i 0)$ for a customer, and $Q$ for the depot because of @full.

For the load, the value in @load is already the smallest one: the load after serving $i$ can be 0 while the load at $j$ is $C$.

*Impossible trips.* Trips that can never be on time, exceed the capacity or need too much battery get no variable at all.

*Effect.* The table at the end shows the lower bound of the relaxed model with tight constants and with $M = 10,000$ everywhere. The difference is below 0.5%, because the fixed cost of the robots makes up most of the objective. In earlier tests with the distance as the only objective, tight constants raised the bound by up to 11%. The solution time hardly changed in either case, because Gurobi tightens loose constants itself before it starts (presolve). The tight values make the model safer and less dependent on that step.

= Gurobi settings

#table(
  columns: (auto, auto, auto, 1fr),
  table.header([*Parameter*], [*Campus*], [*Benchmark*], [*Purpose*]),
  [`MIPFocus`], [0], [1], [0: balanced. 1: look for good solutions first],
  [`Heuristics`], [0.05], [0.3], [Share of the time spent on searching for solutions],
  [`IntegralityFocus`], [1], [1], [Stops the solver from using rounding tolerances to get around big-M constraints],
  [`MIPGap`, `MIPGapAbs`], [0, 0.0001], [0, 0.0001], [Stop only when the solution is optimal up to 0.0001],
  [`Cuts`, `Presolve`, `Symmetry`], [-1], [-1], [Left to Gurobi. Stronger values can be set],
  [`TimeLimit`], [300 s], [1800 s], [Limit per problem],
)

I compared several settings before the fleet size was limited, when all benchmark robots had a capacity of 200 and a battery of 120. On the campus problem, the default focus proved optimality in about 2 seconds, while `MIPFocus = 1` needed more than 15. On four hard benchmark instances with 40 seconds each, `MIPFocus = 1` with `Heuristics = 0.3` gave the smallest average gap. The average was 19.8%, compared with 21.3% for the default settings. Most of the difference comes from one instance, where the plan needed one robot less. `MIPFocus = 2` with more aggressive cuts and presolve (value 2) gave 23.5%.

= Results

*Campus, 15 customers.* The total demand is 41 and a robot carries 10, so all 5 robots are needed. The model finds a plan with 5 robots and 4.225 km and proves that it is optimal.

#figure(image("../results/campus_routes.png", width: 85%), caption: [Campus routes of the savings heuristic before 2-opt, and of the model. D is the depot.])

*Benchmark, 100 customers.* The model, the constraints and the objective are the same as for the campus, with $F = 2752$. The robots have a speed of 1 and $h = 1$, so $Q$ is also the longest possible route. I chose the other values for each group of instances:

#table(
  columns: (1fr, auto, auto),
  align: (left, right, right),
  table.header([*Instances*], [*Capacity $C$*], [*Battery $Q$*]),
  [c101, c109, r101, r112, rc101, rc108], [200], [120],
  [c201, c208], [700], [150],
  [r201, r211], [1000], [150],
)

The farthest customer needs 117.05 to get there and back. With the 65.48 used in the original project, 20 to 60 of the 100 customers could not be served at all. The number of available robots $K$ is the number that the savings heuristic needs, so every instance has a feasible plan.

Each run starts from the solution of the savings heuristic and stops after 30 minutes. The gap shows by how much the objective could still be improved, at most.

#let runs = json("../results/benchmark_model.json").instances
#let whole(value) = str(calc.round(value))
#let number(value) = {
  let text = str(calc.round(value, digits: 1))
  if "." in text { text } else { text + ".0" }
}
#figure(
  text(size: 9pt, hyphenate: false, table(
    columns: 10,
    align: (left, right, right, right, right, right, right, right, right, right),
    table.header([*Instance*], [*$K$*], [*Robots*], [*Distance*], [*Objective*], [*Bound*], [*Gap*], [*Time (s)*], [*Relaxed\ tight*], [*Relaxed\ loose*]),
    ..runs.map(r => (
      r.instance, str(r.max_robots), str(r.model_robots), number(r.model_distance), whole(r.model_cost), whole(r.lower_bound),
      number(r.gap * 100) + "%", number(r.seconds), whole(r.relaxation_tight_big_m), whole(r.relaxation_loose_big_m),
    )).flatten(),
  )),
  caption: [Mathematical model on the benchmark. $K$ is the number of available robots. The last two columns are the bounds of the relaxed model with tight and loose big-M constants.],
)

The model proves optimality for c101 in 2 seconds and for r101 in 7 seconds. Their time windows are short, so few trips are possible. For the other instances, gaps of 10% to 74% remain after 30 minutes. A large part of these gaps comes from the number of robots: the lower bound mostly reflects the robots needed for the total demand, while time windows and batteries often require more. This is clearest for r201 and r211, where 2 robots could carry everything, but the best plans found use 9 and 7. A gap therefore does not mean that the plan is bad by that amount.

= Reference

- M. Schneider, A. Stenger and D. Goeke (2014). The Electric Vehicle-Routing Problem with Time Windows and Recharging Stations. _Transportation Science_, 48(4), 500–520.
