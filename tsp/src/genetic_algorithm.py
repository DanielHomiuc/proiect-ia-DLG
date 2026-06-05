"""
genetic_algorithm.py - TSP solver using Genetic Algorithm (PyGAD).

Uses Order Crossover (OX) and swap mutation to maintain valid permutations.
PyGAD maximizes fitness, so we return negative distance as fitness value.
"""

import random
import time

import numpy as np
import pygad


# Module-level distance matrix reference set before each GA run
_DIST_MATRIX: list[list[float]] = []
_N_CITIES: int = 0


def _tour_cost(tour: list[int]) -> float:
    n = len(tour)
    return sum(_DIST_MATRIX[int(tour[i])][int(tour[(i + 1) % n])] for i in range(n))


def _fitness_func(ga_instance, solution, solution_idx) -> float:
    return -_tour_cost(solution)


def _ox_crossover(parents, offspring_size, ga_instance) -> np.ndarray:
    """Order Crossover (OX): always produces valid permutations."""
    offspring = []
    idx = 0
    while len(offspring) < offspring_size[0]:
        p1 = parents[idx % parents.shape[0]].astype(int).tolist()
        p2 = parents[(idx + 1) % parents.shape[0]].astype(int).tolist()
        n = len(p1)
        cx1, cx2 = sorted(random.sample(range(n), 2))

        child = [-1] * n
        child[cx1:cx2 + 1] = p1[cx1:cx2 + 1]
        present = set(child[cx1:cx2 + 1])
        remaining = [g for g in p2 if g not in present]
        free = [i for i in range(n) if child[i] == -1]
        for pos, gene in zip(free, remaining):
            child[pos] = gene

        offspring.append(child)
        idx += 1
    return np.array(offspring, dtype=int)


def _swap_mutation(offspring, ga_instance) -> np.ndarray:
    """Swap mutation: swaps two random genes. Preserves permutation validity."""
    rate = ga_instance.mutation_percent_genes / 100.0
    for i in range(offspring.shape[0]):
        if random.random() < rate:
            n = offspring.shape[1]
            i1, i2 = random.sample(range(n), 2)
            offspring[i][i1], offspring[i][i2] = offspring[i][i2], offspring[i][i1]
    return offspring


def rezolva_tsp_ga(
    n: int,
    matrice: list[list[float]],
    pop_size: int = 100,
    n_generatii: int = 500,
    rata_mutatie: int = 50,
    tip_selectie: str = 'tournament',
    k_tournament: int = 3,
    keep_elitism: int = 2,
    verbose: bool = True,
) -> tuple[list[int], float, float, object]:
    """Solves TSP using a Genetic Algorithm with PyGAD.

    Args:
        n: Number of cities.
        matrice: NxN distance matrix.
        pop_size: Population size.
        n_generatii: Number of generations.
        rata_mutatie: Mutation probability in percent (0-100).
        tip_selectie: Parent selection type ('tournament', 'rws', 'rank', 'sus').
        k_tournament: Tournament size (used when tip_selectie='tournament').
        keep_elitism: Number of elite individuals preserved each generation.
        verbose: If True, prints best solution info after run.

    Returns:
        Tuple (best_tour, best_cost, elapsed_seconds, ga_instance).
    """
    global _DIST_MATRIX, _N_CITIES
    _DIST_MATRIX = matrice
    _N_CITIES = n

    initial_pop = np.array(
        [random.sample(range(n), n) for _ in range(pop_size)], dtype=int
    )

    ga = pygad.GA(
        num_generations=n_generatii,
        num_parents_mating=max(2, pop_size // 2),
        fitness_func=_fitness_func,
        initial_population=initial_pop,
        crossover_type=_ox_crossover,
        mutation_type=_swap_mutation,
        mutation_percent_genes=rata_mutatie,
        parent_selection_type=tip_selectie,
        K_tournament=k_tournament,
        keep_elitism=keep_elitism,
        keep_parents=0,
        suppress_warnings=True,
    )

    t0 = time.perf_counter()
    ga.run()
    elapsed = time.perf_counter() - t0

    solution, fitness, _ = ga.best_solution()
    best_tour = [int(c) for c in solution]
    best_cost = -fitness

    if verbose:
        print(f"GA | pop={pop_size} gen={n_generatii} mut={rata_mutatie}%"
              f" sel={tip_selectie}")
        print(f"   Best cost: {best_cost:.2f} | Time: {elapsed:.2f}s")

    return best_tour, best_cost, elapsed, ga
