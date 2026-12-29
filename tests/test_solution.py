from dataclasses import replace

import pytest
from helpers import make_problem

from robot_delivery.problem import Location, haversine
from robot_delivery.solution import Solution, find_violation


def test_route_without_problems_is_feasible():
    """Check that arriving early is allowed, because the robot can wait."""
    problem = make_problem(Location(1, 10, 0, 5, 50, 60, 5))
    assert find_violation(problem, (1,)) is None


def test_capacity_is_checked():
    """Check two customers whose demand does not fit in one robot."""
    problem = make_problem(Location(1, 1, 0, 6, 0, 99, 0), Location(2, 2, 0, 6, 0, 99, 0))
    assert find_violation(problem, (1, 2)) == "capacity"


def test_battery_includes_the_way_back():
    """Check a customer that can be reached, but not returned from, on one charge."""
    problem = make_problem(Location(1, 31, 0, 1, 0, 99, 0))
    assert find_violation(problem, (1,)) == "battery"


def test_service_time_can_make_the_next_customer_late():
    """Check that time spent at one customer counts for the next one."""
    late = make_problem(Location(1, 5, 0, 1, 0, 99, 20), Location(2, 10, 0, 1, 0, 15, 0))
    assert find_violation(late, (1, 2)) == "time window"
    assert find_violation(late, (2, 1)) is None


def test_robot_must_return_before_the_depot_closes():
    """Check the time window of the depot."""
    problem = make_problem(Location(1, 10, 0, 1, 0, 99, 0), closing=15)
    assert find_violation(problem, (1,)) == "time window"


def test_check_finds_missing_and_repeated_customers():
    """Check that every customer has to be visited exactly once."""
    problem = make_problem(Location(1, 1, 0, 1, 0, 99, 0), Location(2, 2, 0, 1, 0, 99, 0))
    Solution(problem, ((1, 2),)).check()
    for routes in (((1,),), ((1, 2), (1,))):
        with pytest.raises(ValueError, match="exactly once"):
            Solution(problem, routes).check()


def test_check_finds_too_many_robots():
    """Check a plan with more routes than robots."""
    customers = Location(1, 1, 0, 1, 0, 99, 0), Location(2, 2, 0, 1, 0, 99, 0)
    problem = replace(make_problem(*customers), max_robots=1)
    Solution(problem, ((1, 2),)).check()
    with pytest.raises(ValueError, match="only 1"):
        Solution(problem, ((1,), (2,))).check()


def test_cost_adds_distance_and_robots():
    """Check the objective value of two separate routes."""
    problem = make_problem(Location(1, 3, 4, 1, 0, 99, 0), Location(2, 0, 2, 1, 0, 99, 0))
    assert Solution(problem, ((1,), (2,))).cost == pytest.approx(10 + 4 + 2 * 100)


def test_haversine_distance():
    """Check that one degree of latitude is about 111.19 km."""
    a, b = Location(0, 40, 29, 0, 0, 0, 0), Location(1, 41, 29, 0, 0, 0, 0)
    assert haversine(a, b) == pytest.approx(111.19, abs=0.01)
