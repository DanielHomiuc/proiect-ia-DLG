"""
hill_climbing.py - TSP solver using Hill Climbing (simpleai library).

Uses the SearchProblem interface from simpleai with 2-opt neighborhood.
Hill climbing maximizes the value() function, so we return negative cost.
"""

import random
from simpleai.search.local import hill_climbing, hill_climbing_random_restarts
from simpleai.search import SearchProblem


class TSPHillClimbing(SearchProblem):
    """TSP problem formulation for hill climbing via simpleai.

    State representation: tuple of city indices (immutable, hashable).
    Neighborhood: all 2-opt swaps of the current tour.
    Value function: negative tour cost (simpleai maximizes).

    Args:
        n: Number of cities.
        matrice: NxN distance matrix.
    """

    def __init__(self, n: int, matrice: list[list[int]]):
        self.n = n
        self.matrice = matrice
        estado_inicial = tuple(random.sample(range(n), n))
        super().__init__(initial_state=estado_inicial)

    def actions(self, state: tuple) -> list[tuple[int, int]]:
        """Returns all 2-opt swap pairs as (i, j) with i < j.

        Args:
            state: Current tour as a tuple of city indices.

        Returns:
            List of (i, j) pairs representing segment reversal endpoints.
        """
        return [(i, j) for i in range(self.n) for j in range(i + 1, self.n)]

    def result(self, state: tuple, action: tuple) -> tuple:
        """Applies a 2-opt move: reverses the segment between positions i and j.

        Args:
            state: Current tour tuple.
            action: Tuple (i, j) defining the segment to reverse.

        Returns:
            New tour tuple after applying the 2-opt swap.
        """
        i, j = action
        lst = list(state)
        lst[i:j + 1] = lst[i:j + 1][::-1]
        return tuple(lst)

    def value(self, state: tuple) -> float:
        """Returns the negative tour cost (simpleai maximizes value).

        Args:
            state: Tour as a tuple of city indices.

        Returns:
            Negative of the total tour cost.
        """
        cost = sum(
            self.matrice[state[i]][state[(i + 1) % self.n]]
            for i in range(self.n)
        )
        return -cost

    def generate_random_state(self) -> tuple:
        """Generates a random permutation of cities for random restarts.

        Returns:
            A random tour as a tuple.
        """
        return tuple(random.sample(range(self.n), self.n))


def rezolva_tsp_hc(
    n: int,
    matrice: list[list[int]],
    reporniri: int = 20,
) -> tuple[list[int], int]:
    """Solves TSP using hill climbing with random restarts.

    Args:
        n: Number of cities.
        matrice: NxN distance matrix.
        reporniri: Number of random restarts.

    Returns:
        Tuple (best_route, best_cost).
    """
    problema = TSPHillClimbing(n, matrice)
    result = hill_climbing_random_restarts(
        problema,
        restarts_limit=reporniri,
        iterations_limit=500,
    )
    traseu = list(result.state)
    cost = -problema.value(result.state)
    return traseu, int(cost)
