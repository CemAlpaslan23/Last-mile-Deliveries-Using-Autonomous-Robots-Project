#import "style.typ": report
#show: report.with("Model and Heuristic", "Routing autonomous delivery robots with time windows and battery limits")
#set math.equation(numbering: "(1)")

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
$ b_j >= b_i + s_i + t_(i j) - M_(i j) (1 - x_(i j)) quad & forall (i, j) in A, j != 0 $ <time>
$ b_i + (s_i + t_(i 0)) x_(i 0) <= l_0 quad & forall i in N $ <return>
$ e_i <= b_i <= l_i quad & forall i in N_0 $ <window>
$ u_j <= u_i - q_i + C (1 - x_(i j)) quad & forall (i, j) in A, j != 0 $ <load>
$ q_i <= u_i <= C quad & forall i in N_0 $ <loadb>
$ y_j <= y_i - h d_(i j) + (Q + h d_(i j)) (1 - x_(i j)) quad & forall (i, j) in A, j != 0 $ <battery>
$ y_i >= h d_(i 0) x_(i 0) quad & forall i in N $ <home>
$ 0 <= y_i <= Q, quad x_(i j) in {0, 1} quad & forall i in N_0, (i, j) in A $ <domain>

- @obj adds the distance and the fixed cost. $F$ is much larger than any distance, so fewer robots always comes first.
- @visit: every customer is entered once and left once.
- @robots: there must be enough robots to carry the total demand. This is always true for a feasible plan, but stating it helps the solver to prove optimality.
- @time to @window: service starts within the time window and after the previous service and the drive. An early robot waits. @return covers the way back.
- @load and @loadb: the load decreases by the demand of each customer and always covers the next one.
- @battery and @home: the battery level drops with the distance and must be enough to return to the depot.

The constant $M_(i j) = max(0, l_i + s_i + t_(i j) - e_j)$ is the smallest value that switches @time off when the trip is not used. Small constants and leaving out impossible trips make the model much easier to solve.

= Savings heuristic

The heuristic of Clarke and Wright starts with one tour per customer. Joining the tour that ends in $i$ with the tour that starts in $j$ saves the distance

$ S_(i j) = d_(i 0) + d_(0 j) - d_(i j) $

+ Create the tour $0 -> i -> 0$ for every customer.
+ Sort all pairs $(i, j)$ by $S_(i j)$, largest first.
+ For each pair, join the two tours if $i$ is the last customer of one and $j$ the first customer of another, and the joined tour is feasible.

A tour is feasible if it respects the capacity, the battery (including the way back) and all time windows. The time check goes through the whole joined tour, with driving, waiting and service times.

*2-opt.* Each tour is then improved by reversing a part of it. A change is kept only if the tour gets shorter and stays feasible.

The heuristic is fast, but it never undoes a join, so it does not guarantee the best solution.

= Campus example

The example has 15 customers on the Sabancı University campus. The total demand is 41 and a robot carries 10, so at least 5 robots are needed.

#table(
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  table.header([*Method*], [*Robots*], [*Distance (km)*], [*Objective*]),
  [Savings heuristic], [5], [4.247], [13,764.247],
  [Savings heuristic + 2-opt], [5], [4.225], [13,764.225],
  [Mathematical model (proven optimal)], [5], [4.225], [13,764.225],
)

#figure(image("../results/campus_routes.png", width: 100%), caption: [Routes of the heuristic before 2-opt, and of the model. D is the depot.])

= References

- G. Clarke and J. W. Wright (1964). Scheduling of Vehicles from a Central Depot to a Number of Delivery Points. _Operations Research_, 12(4), 568–581.
- M. Schneider, A. Stenger and D. Goeke (2014). The Electric Vehicle-Routing Problem with Time Windows and Recharging Stations. _Transportation Science_, 48(4), 500–520.
