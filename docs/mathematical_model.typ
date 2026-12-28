#import "style.typ": report
#show: report.with("Mathematical Model", "Routing delivery robots with time windows and battery limits")
#set math.equation(numbering: "(1)")
#show figure: set block(above: 1.4em, below: 1.4em)

= Problem

A depot sends out identical robots to serve customers with known demands. Each customer is visited exactly once, by one robot, within a time window. Every robot starts at the depot with a full battery, makes one tour and returns before the depot closes. The aim is to use as few robots as possible and, with that number, to drive the shortest total distance.

This is a vehicle routing problem with time windows (VRPTW) and a battery limit. Robots do not recharge during a tour.

= Notation

#table(
  columns: (auto, 1fr),
  table.header([*Symbol*], [*Meaning*]),
  [$N$, $N_0$], [Customers, and customers together with the depot 0],
  [$A$], [Possible trips $(i, j)$ with $i != j$. Trips that can never be on time or that exceed the capacity are left out],
  [$d_(i j)$, $t_(i j)$], [Distance and driving time from $i$ to $j$],
  [$q_i$, $s_i$], [Demand and service time at $i$. At the depot, $q_0 = 0$ and $s_0$ is the loading time],
  [$e_i$, $l_i$], [Earliest and latest start of service at $i$],
  [$C$, $Q$], [Load capacity and battery capacity of a robot],
  [$h$], [Battery use per unit of distance],
  [$F$], [Fixed cost of using a robot],
)

*Decision variables.* $x_(i j)$ is 1 if a robot drives from $i$ to $j$, otherwise 0. For each location, $b_i$ is the time at which service starts, $u_i$ the load on arrival and $y_i$ the battery level.

= Mathematical model

$ min quad sum_((i,j) in A) d_(i j) x_(i j) + F sum_(j in N) x_(0 j) $ <obj>

subject to

$ sum_(j) x_(i j) = 1, quad sum_(j) x_(j i) = 1 quad & forall i in N $ <visit>
$ sum_(j in N) x_(0 j) >= ceil(sum_(i in N) q_i \/ C) quad & $ <robots>
$ b_j >= b_i + s_i + t_(i j) - M^"time"_(i j) (1 - x_(i j)) quad & forall (i, j) in A, j != 0 $ <time>
$ u_j <= u_i - q_i + M^"load"_(i j) (1 - x_(i j)) quad & forall (i, j) in A, j != 0 $ <load>
$ y_j <= y_i - h d_(i j) + M^"bat"_(i j) (1 - x_(i j)) quad & forall (i, j) in A, j != 0 $ <battery>
$ e'_i <= b_i <= l'_i, quad q_i <= u_i <= C, quad h d_(i 0) <= y_i <= Q - h d_(0 i) quad & forall i in N $ <bounds>
$ x_(i j) in {0, 1} quad & forall (i, j) in A $ <domain>

- @obj adds the distance and the fixed cost. In the campus problem $F$ is much larger than any distance, so fewer robots always comes first.
- @visit: every customer is entered once and left once.
- @robots: there must be enough robots to carry the total demand. This is true for every feasible plan, but stating it gives the solver a much better lower bound.
- @time: service at $j$ starts after the service at $i$ and the drive. An early robot waits.
- @load and @battery: load and battery level go down along the route. The battery constraints are left out when the battery is not limited.
- @bounds: the ranges explained in the next section. They also make sure that a robot can return to the depot in time and with enough charge.

= Tight big-M constants

@time, @load and @battery must only apply when the trip $(i, j)$ is used. The constant $M$ switches a constraint off when $x_(i j) = 0$. One very large value for all of them would work, but it is weak: the solver starts with a relaxed model in which $x_(i j)$ may be a fraction, and with a huge $M$ even a tiny change in $x_(i j)$ makes the constraint meaningless. Huge values also cause rounding problems. So each constraint gets its own smallest valid value, in two steps.

*Step 1: tighten the ranges.* A robot cannot reach $i$ before it has been loaded and has driven there, and it must be able to return before the depot closes:

$ e'_i = max(e_i, e_0 + s_0 + t_(0 i)), quad l'_i = min(l_i, l_0 - s_i - t_(i 0)) $

In the same way, the battery level at $i$ is at most $Q - h d_(0 i)$ and at least $h d_(i 0)$.

*Step 2: calculate each constant from these ranges.*

$ M^"time"_(i j) &= max(0, l'_i + s_i + t_(i j) - e'_j) \
  M^"load"_(i j) &= C \
  M^"bat"_(i j) &= max(0, (Q - h d_(0 j)) - h d_(i 0) + h d_(i j)) $

For the load, no smaller value is valid: the load after serving $i$ can be 0 while the load at $j$ is $C$.

The same ranges show which trips are impossible, for example because $e'_i + s_i + t_(i j) > l'_j$. These trips are not in $A$, so they need no variable at all.

*Effect.* The table at the end shows the lower bound of the relaxed model with tight constants and with $M = 10,000$ everywhere. Tight constants raise it by up to 2%, and by 11% for rc101. The solution time hardly changed in my tests, because Gurobi tightens loose constants itself before it starts (presolve). The tight values make the model safer and less dependent on that step.

= Gurobi settings

#table(
  columns: (auto, auto, auto, 1fr),
  table.header([*Parameter*], [*Campus*], [*Benchmark*], [*Purpose*]),
  [`MIPFocus`], [0], [1], [0: balanced. 1: look for good solutions first],
  [`Heuristics`], [0.05], [0.3], [Share of the time spent on searching for solutions],
  [`IntegralityFocus`], [1], [1], [Stops the solver from using rounding tolerances to get around big-M constraints],
  [`MIPGap`, `MIPGapAbs`], [0, 0.0001], [0, 0.0001], [Stop only when the solution is optimal up to 0.0001],
  [`Cuts`, `Presolve`, `Symmetry`], [-1], [-1], [Left to Gurobi. Stronger values can be set],
  [`TimeLimit`], [300 s], [300 s], [Limit per problem],
)

I compared several settings. On the campus problem, the default focus proved optimality in about 2 seconds, while `MIPFocus = 1` needed more than 15. On four hard benchmark instances with 40 seconds each, `MIPFocus = 1` with `Heuristics = 0.3` gave the smallest average gap. The differences were small there: the average gap was less than 1 percentage point below that of the default settings. More aggressive cuts and presolve (value 2) gave a larger average gap.

= Results

*Campus, 15 customers.* The total demand is 41 and a robot carries 10, so at least 5 robots are needed. The model finds a plan with 5 robots and 4.225 km and proves that it is optimal.

#figure(image("../results/campus_routes.png", width: 100%), caption: [Campus routes of the savings heuristic before 2-opt, and of the model. D is the depot.])

*Benchmark, 100 customers.* The objective is the distance only. Each run starts from the solution of the savings heuristic and stops after 5 minutes. The gap shows how much shorter the best possible plan could still be, at most.

#let runs = json("../results/benchmark_model.json").instances
#let number(value) = {
  let text = str(calc.round(value, digits: 1))
  if "." in text { text } else { text + ".0" }
}
#figure(
  table(
    columns: 8,
    align: (left, right, right, right, right, right, right, right),
    table.header([*Instance*], [*Robots*], [*Distance*], [*Lower bound*], [*Gap*], [*Time (s)*], [*Relaxed, tight $M$*], [*Relaxed, loose $M$*]),
    ..runs.map(r => (
      r.instance, str(r.model_robots), number(r.model_distance), number(r.lower_bound),
      number(r.gap * 100) + "%", number(r.seconds), number(r.relaxation_tight_big_m), number(r.relaxation_loose_big_m),
    )).flatten(),
  ),
  caption: [Mathematical model on the benchmark.],
)

The model proves optimality for c101 and r101 in about 0.1 seconds. Their time windows are short, so few trips are possible. With wide time windows (c109, c208, r112, rc108), many more orders are possible and gaps of 22% to 34% remain after 5 minutes. A large gap does not mean that the plan is bad by that amount: the lower bound may also be far too low.

The benchmark has no battery limit, because its charging stations are not part of this project. The number of robots is not limited either, and every customer can be served by a robot alone, so all instances are feasible. The robots have a capacity of 200.

= Reference

- M. Schneider, A. Stenger and D. Goeke (2014). The Electric Vehicle-Routing Problem with Time Windows and Recharging Stations. _Transportation Science_, 48(4), 500–520.
