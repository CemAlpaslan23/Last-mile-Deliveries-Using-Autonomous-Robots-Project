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
+ Improve every tour with 2-opt.

Tours are never turned around when they are joined, because the direction matters for time windows.

= Feasibility check

The original method only looks at the capacity. Here, a joined tour $0 -> i_1 -> dots -> i_k -> 0$ has to pass three checks:

- *Capacity:* $q_(i_1) + dots + q_(i_k) <= C$, where $q_i$ is the demand and $C$ the capacity of a robot.
- *Battery:* the energy for the whole tour, including the way back, is at most the battery capacity $Q$.
- *Time windows:* the tour is followed stop by stop. The robot arrives at $j$ at time $a_j = b_i + s_i + t_(i j)$, where $s_i$ is the service time and $t_(i j)$ the driving time. If it is early, it waits: $b_j = max(a_j, e_j)$. The tour is refused if $a_j > l_j$ at any customer or at the depot, where $e_j$ and $l_j$ are the limits of the time window.

*Example.* On the campus, customers 9 and 11 are close to each other. Customer 9 only accepts deliveries until minute 90 and customer 11 only from minute 60. The heuristic checks the full timetable for the order 9, 11 and accepts it, because both fit.

= 2-opt

2-opt reverses a part of a tour, for example $1 -> 2 -> 3 -> 4$ becomes $1 -> 3 -> 2 -> 4$. This removes crossings. A change is kept only if the tour gets shorter _and_ still passes the feasibility check. The search stops when no reversal helps. Customers never move to another tour, so the number of robots stays the same.

= Results

*Campus, 15 customers.* The heuristic needs 5 robots and 4.247 km. 2-opt shortens this to 4.225 km, which the mathematical model proves to be optimal.

*Benchmark, 100 customers.* The model column shows the best distance that the mathematical model found in 5 minutes, starting from the heuristic solution.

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
    table.header([*Instance*], [*Robots*], [*Savings*], [*+ 2-opt*], [*Model robots*], [*Model*], [*Longer than model*]),
    ..runs.map(r => (
      r.instance, str(r.heuristic_robots), number(savings.at(r.instance).distance_savings), number(r.heuristic_distance),
      str(r.model_robots), number(r.model_distance), number((r.heuristic_distance / r.model_distance - 1) * 100) + "%",
    )).flatten(),
  ),
  caption: [Distances of the heuristic and the model on the benchmark.],
)

#figure(image("../results/benchmark.png", width: 72%), caption: [Heuristic, model and lower bound for each instance.])

On average, the heuristic plans are 14% longer than the plans of the model. The difference is largest when time windows are short compared with the working day (r101, r201 and rc101: 21% to 35%), and there the heuristic also uses many more robots. It joins tours by distance only and never undoes a join. An early join can therefore block better combinations, and with short time windows few alternatives are left. For the instances with wide time windows, c208, r112, r211 and rc108, the difference is 2% to 6%.

The strength of the heuristic is speed. It is useful for a quick plan or as a starting point for the model.

= References

- G. Clarke and J. W. Wright (1964). Scheduling of Vehicles from a Central Depot to a Number of Delivery Points. _Operations Research_, 12(4), 568–581.
- G. A. Croes (1958). A Method for Solving Traveling-Salesman Problems. _Operations Research_, 6(6), 791–812.
