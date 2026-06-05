"""
performance.py - Benchmarking experiment for all TSP algorithms.

Runs BKT, NN, HC, SA, GA on random instances of increasing size.
Generates runtime comparison plots (linear + log scale).
"""

import time
import random

from io_utils import genereaza_matrice_aleatorie
from backtracking import rezolva_tsp_backtracking
from nearest_neighbor import rezolva_tsp_nn_multistart
from hill_climbing import rezolva_tsp_hc
from simulated_annealing import SimulatedAnnealing
from genetic_algorithm import rezolva_tsp_ga
from visualization import plot_performance_comparison


N_BT = [5, 7, 8, 10, 12]
N_HEURISTIC = [5, 7, 8, 10, 12, 15, 20, 30, 50]
SEED = 42


def _timp_bt(n: int, matrice: list) -> float:
    _, _, _, t = rezolva_tsp_backtracking(n, matrice, mod='toate')
    return t


def _timp_nn(n: int, matrice: list) -> float:
    t0 = time.perf_counter()
    rezolva_tsp_nn_multistart(n, matrice)
    return time.perf_counter() - t0


def _timp_hc(n: int, matrice: list) -> float:
    t0 = time.perf_counter()
    rezolva_tsp_hc(n, matrice, reporniri=10)
    return time.perf_counter() - t0


def _timp_sa(n: int, matrice: list) -> float:
    sa = SimulatedAnnealing(matrice, T_max=3000, T_min=0.1,
                            alpha=0.995, iterations_per_temp=50)
    t0 = time.perf_counter()
    sa.solve()
    return time.perf_counter() - t0


def _timp_ga(n: int, matrice: list) -> float:
    _, _, t, _ = rezolva_tsp_ga(
        n, matrice,
        pop_size=80, n_generatii=200,
        rata_mutatie=40, verbose=False,
    )
    return t


def ruleaza_experiment() -> None:
    """Runs the full benchmarking experiment and generates the comparison plot."""
    print("=== TSP Performance Benchmark ===\n")

    times_bt: list[float] = []
    for n in N_BT:
        matrice = genereaza_matrice_aleatorie(n, seed=SEED)
        t = _timp_bt(n, matrice)
        times_bt.append(t)
        print(f"BKT  N={n:2d}  {t:.4f}s")

    times_nn, times_hc, times_sa, times_ga = [], [], [], []
    for n in N_HEURISTIC:
        matrice = genereaza_matrice_aleatorie(n, seed=SEED)

        t = _timp_nn(n, matrice)
        times_nn.append(t)
        print(f"NN   N={n:2d}  {t:.4f}s")

        t = _timp_hc(n, matrice)
        times_hc.append(t)
        print(f"HC   N={n:2d}  {t:.4f}s")

        t = _timp_sa(n, matrice)
        times_sa.append(t)
        print(f"SA   N={n:2d}  {t:.4f}s")

        t = _timp_ga(n, matrice)
        times_ga.append(t)
        print(f"GA   N={n:2d}  {t:.4f}s")
        print()

    plot_performance_comparison(
        N_BT, times_bt,
        N_HEURISTIC, times_nn, times_hc, times_sa, times_ga,
    )
    print("\nBenchmark complete. See outputs/ for plots.")


if __name__ == '__main__':
    ruleaza_experiment()
