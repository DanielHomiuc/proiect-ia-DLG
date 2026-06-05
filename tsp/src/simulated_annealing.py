"""
simulated_annealing.py - TSP solver using Simulated Annealing.

Two implementations:
    - Pure Python SA (SimulatedAnnealing class) for full parameter control
    - simanneal library wrapper (rezolva_tsp_simanneal) for comparison

Cooling schedule: geometric (T *= alpha each step).
Neighborhood: 2-opt segment reversal.
"""

import math
import random
import time

from simanneal import Annealer


# ── Pure Python SA ────────────────────────────────────────────────────────────

class SimulatedAnnealing:
    """Pure Python simulated annealing for TSP.

    Uses geometric cooling and 2-opt neighborhood.
    Tracks cost history and temperature history for visualization.

    Args:
        matrice: NxN distance matrix.
        T_max: Initial (maximum) temperature.
        T_min: Final (minimum) temperature.
        alpha: Cooling rate (geometric: T *= alpha each iteration).
        iterations_per_temp: Number of neighbor evaluations per temperature step.
    """

    def __init__(
        self,
        matrice: list[list[float]],
        T_max: float = 5000.0,
        T_min: float = 0.1,
        alpha: float = 0.995,
        iterations_per_temp: int = 100,
    ):
        self.matrice = matrice
        self.n = len(matrice)
        self.T_max = T_max
        self.T_min = T_min
        self.alpha = alpha
        self.iterations_per_temp = iterations_per_temp

        self.cost_history: list[float] = []
        self.best_history: list[float] = []
        self.temp_history: list[float] = []

    def _tour_cost(self, tour: list[int]) -> float:
        return sum(
            self.matrice[tour[i]][tour[(i + 1) % self.n]]
            for i in range(self.n)
        )

    def _nn_tour(self) -> list[int]:
        """Builds an initial tour using the nearest neighbour heuristic."""
        visited = [False] * self.n
        tour = [0]
        visited[0] = True
        for _ in range(self.n - 1):
            last = tour[-1]
            nearest = min(
                (self.matrice[last][j], j)
                for j in range(self.n) if not visited[j]
            )[1]
            tour.append(nearest)
            visited[nearest] = True
        return tour

    def _two_opt_neighbor(self, tour: list[int]) -> list[int]:
        """Returns a neighbor by reversing a random segment (2-opt move)."""
        i, j = sorted(random.sample(range(self.n), 2))
        neighbor = tour[:]
        neighbor[i:j + 1] = neighbor[i:j + 1][::-1]
        return neighbor

    def solve(self, start_with_nn: bool = True) -> tuple[list[int], float]:
        """Runs the SA algorithm and returns the best tour found.

        Args:
            start_with_nn: If True, initializes with NN tour; otherwise random.

        Returns:
            Tuple (best_tour, best_cost).
        """
        current = self._nn_tour() if start_with_nn else random.sample(range(self.n), self.n)
        current_cost = self._tour_cost(current)
        best = current[:]
        best_cost = current_cost

        T = self.T_max
        self.cost_history.clear()
        self.best_history.clear()
        self.temp_history.clear()

        while T > self.T_min:
            for _ in range(self.iterations_per_temp):
                neighbor = self._two_opt_neighbor(current)
                neighbor_cost = self._tour_cost(neighbor)
                delta = neighbor_cost - current_cost

                if delta < 0 or random.random() < math.exp(-delta / T):
                    current = neighbor
                    current_cost = neighbor_cost

                if current_cost < best_cost:
                    best = current[:]
                    best_cost = current_cost

            self.cost_history.append(current_cost)
            self.best_history.append(best_cost)
            self.temp_history.append(T)
            T *= self.alpha

        return best, best_cost


# ── simanneal library wrapper ─────────────────────────────────────────────────

class _TSPAnnealer(Annealer):
    """simanneal Annealer subclass for TSP. Internal use only."""

    def __init__(self, state: list[int], matrice: list[list[float]]):
        self.matrice = matrice
        self.n = len(matrice)
        super().__init__(state)

    def move(self) -> None:
        """2-opt swap: reverses a random segment of the current tour."""
        i, j = sorted(random.sample(range(self.n), 2))
        self.state[i:j + 1] = self.state[i:j + 1][::-1]

    def energy(self) -> float:
        """Total tour cost (simanneal minimizes energy)."""
        return sum(
            self.matrice[self.state[i]][self.state[(i + 1) % self.n]]
            for i in range(self.n)
        )


def rezolva_tsp_simanneal(
    n: int,
    matrice: list[list[int]],
    T_max: float = 10000.0,
    T_min: float = 1.0,
    steps: int = 50000,
) -> tuple[list[int], float, float]:
    """Solves TSP using the simanneal library.

    Starts from a nearest-neighbour tour for better initial quality.

    Args:
        n: Number of cities.
        matrice: NxN distance matrix.
        T_max: Starting temperature.
        T_min: Ending temperature.
        steps: Total number of SA steps.

    Returns:
        Tuple (best_tour, best_cost, elapsed_seconds).
    """
    # Build NN initial tour
    visited = [False] * n
    tour = [0]
    visited[0] = True
    for _ in range(n - 1):
        last = tour[-1]
        nearest = min((matrice[last][j], j) for j in range(n) if not visited[j])[1]
        tour.append(nearest)
        visited[nearest] = True

    solver = _TSPAnnealer(tour[:], matrice)
    solver.Tmax = T_max
    solver.Tmin = T_min
    solver.steps = steps
    solver.updates = 0  # silent

    t0 = time.perf_counter()
    best_tour, best_cost = solver.anneal()
    elapsed = time.perf_counter() - t0

    return best_tour, best_cost, elapsed
