"""
backtracking.py - TSP solver using recursive backtracking with branch-and-bound.

Supports 4 stop modes:
    prima      - stop after the first complete solution found
    toate      - explore all solutions, return the global optimum
    timp       - stop after timp_max seconds, return best found
    y_solutii  - stop after y_max complete solutions, return best found
"""

import sys
import time


def rezolva_tsp_backtracking(
    n: int,
    matrice: list[list[int]],
    mod: str = 'toate',
    timp_max: float = 30.0,
    y_max: int = 10,
) -> tuple[list[int], int, int, float]:
    """Solves TSP using recursive backtracking with branch-and-bound pruning.

    Args:
        n: Number of cities.
        matrice: NxN distance matrix.
        mod: Stop mode - one of 'prima', 'toate', 'timp', 'y_solutii'.
        timp_max: Time limit in seconds (used when mod='timp').
        y_max: Max number of complete solutions (used when mod='y_solutii').

    Returns:
        Tuple (optimal_route, min_cost, solutions_found, elapsed_seconds).
    """
    _state = {
        'cost_minim': sys.maxsize,
        'traseu_optim': [],
        'nr_solutii': 0,
        'oprire': False,
        'timp_start': time.perf_counter(),
    }

    def _backtrack(oras_curent: int, vizitat: list[bool],
                   traseu: list[int], cost: int) -> None:
        if _state['oprire']:
            return

        if len(traseu) == n:
            cost_total = cost + matrice[oras_curent][traseu[0]]
            _state['nr_solutii'] += 1

            if cost_total < _state['cost_minim']:
                _state['cost_minim'] = cost_total
                _state['traseu_optim'] = traseu[:]

            if mod == 'prima':
                _state['oprire'] = True
            elif mod == 'y_solutii' and _state['nr_solutii'] >= y_max:
                _state['oprire'] = True
            return

        for urmator in range(n):
            if _state['oprire']:
                return
            if vizitat[urmator]:
                continue

            if mod == 'timp':
                elapsed = time.perf_counter() - _state['timp_start']
                if elapsed >= timp_max:
                    _state['oprire'] = True
                    return

            cost_nou = cost + matrice[oras_curent][urmator]

            # Branch-and-bound pruning (skip for 'timp' to allow any solution)
            if mod in ('toate', 'prima', 'y_solutii'):
                if cost_nou >= _state['cost_minim']:
                    continue

            vizitat[urmator] = True
            traseu.append(urmator)
            _backtrack(urmator, vizitat, traseu, cost_nou)
            traseu.pop()
            vizitat[urmator] = False

    vizitat = [False] * n
    vizitat[0] = True
    start = time.perf_counter()
    _backtrack(0, vizitat, [0], 0)
    durata = time.perf_counter() - start

    return (
        _state['traseu_optim'],
        _state['cost_minim'],
        _state['nr_solutii'],
        durata,
    )
