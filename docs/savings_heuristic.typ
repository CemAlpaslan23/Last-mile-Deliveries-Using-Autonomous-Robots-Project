#import "style.typ": report
#show: report.with("Savings Heuristic", "Clarke-Wright savings with capacity, battery and time window checks")
#set math.equation(numbering: "(1)")
#show figure: set block(above: 1.4em, below: 1.4em)

= Idea

Each robot starts at the depot, serves some customers and returns. The heuristic of Clarke and Wright starts with the simplest plan, one robot per customer, and then joins tours to save distance. It runs in a fraction of a second, even with 100 customers.

If one tour ends in customer $i$ and another starts in customer $j$, joining them replaces the trips $i -> 0$ and $0 -> j$ by the trip $i -> j$. This saves the distance

$ S_(i j) = d_(i 0) + d_(0 j) - d_(i j) $

where 0 is the depot and $d_(i j)$ the distance from $i$ to $j$.

= Steps

+ Create the tour $0 -> i -> 0$ for every customer $i$. Stop with an error if a customer cannot be served even alone.
+ Calculate $S_(i j)$ for all pairs and sort them, largest saving first.
+ Go through the pairs. Join two tours if $i$ is the last customer of one and $j$ is the first customer of another, and the joined tour is feasible.
+ Stop with an error if the plan needs more robots than there are.
+ Improve every tour with 2-opt.

Tours are never turned around when they are joined, because the direction matters for time windows.

This is the parallel version of the method: all tours exist from the start and any two of them can be joined if the result is feasible. The project report describes the sequential version, which builds one tour at a time and starts a new one when no customer can be added.

= Feasibility check

The original method only looks at the capacity. Here, a joined tour $0 -> i_1 -> dots -> i_k -> 0$ has to pass three checks:

- *Capacity:* $q_(i_1) + dots + q_(i_k) <= C$, where $q_i$ is the demand and $C$ the capacity of a robot.
- *Battery:* the energy for the whole tour, including the way back, is at most the battery capacity $Q$.
- *Time windows:* the tour is followed stop by stop. The robot arrives at $j$ at time $a_j = b_i + s_i + t_(i j)$, where $s_i$ is the service time and $t_(i j)$ the driving time. If it is early, it waits: $b_j = max(a_j, e_j)$. The tour is refused if $a_j > l_j$ at any customer or at the depot, where $e_j$ and $l_j$ are the limits of the time window.

*Example.* On the campus, customers 9 and 11 are close to each other. Customer 9 only accepts deliveries until minute 90 and customer 11 only from minute 60. The heuristic checks the full timetable for the order 9, 11 and accepts it, because both fit.

= 2-opt

2-opt reverses a part of a tour, for example $1 -> 2 -> 3 -> 4$ becomes $1 -> 3 -> 2 -> 4$. This removes crossings. A change is kept only if the tour gets shorter _and_ still passes the feasibility check. The search stops when no reversal helps. Customers never move to another tour, so the number of robots stays the same.

= Results

*Campus, 15 customers.* There are 5 robots. The heuristic uses all of them and drives 4.247 km. 2-opt shortens this to 4.225 km, which the mathematical model proves to be optimal.

*Benchmark, 100 customers.* The robots have a capacity of 200 and a battery for a distance of 120. For c201 and c208 the values are 700 and 150, for r201 and r211 they are 1000 and 150. The number of available robots is set to what the heuristic needs. The model columns show the best plan that the mathematical model found in 30 minutes, starting from the heuristic solution. Both methods use the same objective, the distance plus 2,752 per robot.

#let runs = json("../results/benchmark_model.json").instances
#let savings = json("../results/summary.json").benchmark
#let number(value) = {
  let text = str(calc.round(value, digits: 1))
  if "." in text { text } else { text + ".0" }
}
#figure(
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    table.header([*Instance*], [*Robots*], [*Savings*], [*+ 2-opt*], [*Model robots*], [*Model*], [*Extra distance*]),
    ..runs.map(r => (
      r.instance, str(r.heuristic_robots), number(savings.at(r.instance).distance_savings), number(r.heuristic_distance),
      str(r.model_robots), number(r.model_distance), number((r.heuristic_distance / r.model_distance - 1) * 100) + "%",
    )).flatten(),
  ),
  caption: [Robots and distances of the heuristic and the model on the benchmark.],
)

#figure(image("../results/benchmark.png", width: 43%), caption: [Heuristic, model and lower bound for each instance.])

The heuristic plans use 143 robots in total and the plans of the model 105. Their distance is 10% longer on average. The difference is largest when time windows are short compared with the working day: 28 robots and not 16 for r101, 25 and not 16 for rc101, 17 and not 9 for r201. The heuristic joins tours by distance only and never undoes a join. An early join can therefore block better combinations, and with short time windows few alternatives are left. For c201 and rc108, both methods use the same number of robots, and the heuristic plans are 8% and 2% longer.

The strength of the heuristic is speed. It is useful for a quick plan or as a starting point for the model.

= References

- G. Clarke and J. W. Wright (1964). Scheduling of Vehicles from a Central Depot to a Number of Delivery Points. _Operations Research_, 12(4), 568–581.
- G. A. Croes (1958). A Method for Solving Traveling-Salesman Problems. _Operations Research_, 6(6), 791–812.
