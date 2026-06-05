"""
nearest_neighbor.py - Nearest Neighbour greedy heuristic for TSP.

Implements single-start, multistart, and time-limited variants.
"""

import time
import sys


def rezolva_tsp_nn(
    n: int,
    matrice: list[list[int]],
    start: int = 0,
) -> tuple[list[int], int]:
    """Solves TSP using the Nearest Neighbour greedy heuristic from a single start.

    At each step, moves to the closest unvisited city. O(N^2) time complexity.

    Args:
        n: Number of cities.
        matrice: NxN distance matrix.
        start: Index of the starting city.

    Returns:
        Tuple (route, total_cost) where route is a list of city indices.
    """
    vizitat = [False] * n
    traseu = [start]
    vizitat[start] = True
    oras_curent = start
    cost_total = 0

    for _ in range(n - 1):
        dist_min = sys.maxsize
        cel_mai_aproape = -1
        for j in range(n):
            if not vizitat[j] and matrice[oras_curent][j] < dist_min:
                dist_min = matrice[oras_curent][j]
                cel_mai_aproape = j

        cost_total += dist_min
        traseu.append(cel_mai_aproape)
        vizitat[cel_mai_aproape] = True
        oras_curent = cel_mai_aproape

    cost_total += matrice[oras_curent][start]
    return traseu, cost_total


def rezolva_tsp_nn_multistart(
    n: int,
    matrice: list[list[int]],
) -> tuple[list[int], int, list[int]]:
    """Runs NN heuristic from every city as starting point, returns the best.

    Args:
        n: Number of cities.
        matrice: NxN distance matrix.

    Returns:
        Tuple (best_route, best_cost, all_costs) where all_costs contains
        the cost for each starting city.
    """
    best_traseu: list[int] = []
    best_cost = sys.maxsize
    toate_costurile: list[int] = []

    for start in range(n):
        traseu, cost = rezolva_tsp_nn(n, matrice, start=start)
        toate_costurile.append(cost)
        if cost < best_cost:
            best_cost = cost
            best_traseu = traseu

    return best_traseu, best_cost, toate_costurile


def rezolva_tsp_nn_timp(
    n: int,
    matrice: list[list[int]],
    timp_max: float = 60.0,
) -> tuple[list[int], int, int]:
    """Runs multistart NN for up to timp_max seconds.

    Iterates through starting cities repeatedly until time expires.

    Args:
        n: Number of cities.
        matrice: NxN distance matrix.
        timp_max: Time limit in seconds.

    Returns:
        Tuple (best_route, best_cost, runs_completed).
    """
    best_traseu: list[int] = []
    best_cost = sys.maxsize
    runs = 0
    start_time = time.perf_counter()
    start_city = 0

    while time.perf_counter() - start_time < timp_max:
        traseu, cost = rezolva_tsp_nn(n, matrice, start=start_city % n)
        runs += 1
        if cost < best_cost:
            best_cost = cost
            best_traseu = traseu
        start_city += 1

    return best_traseu, best_cost, runs
