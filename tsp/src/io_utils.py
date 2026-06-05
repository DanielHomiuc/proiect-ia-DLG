"""
io_utils.py - Input/output utilities for TSP problem.

Handles reading distance matrices from files and generating
random instances for benchmarking.
"""

import random
import sys


def citeste_matrice(cale_fisier: str) -> tuple[int, list[list[int]]]:
    """Reads a distance matrix from a text file.

    File format:
        First line: N (number of cities)
        Next N lines: N integers separated by spaces (distance matrix)

    Args:
        cale_fisier: Path to the input file.

    Returns:
        Tuple (n, matrix) where n is the number of cities and matrix
        is an NxN list of lists of integers.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is invalid.
    """
    with open(cale_fisier, 'r') as f:
        linii = [line.strip() for line in f if line.strip()]
    n = int(linii[0])
    matrice = [[int(x) for x in linii[i + 1].split()] for i in range(n)]
    return n, matrice


def genereaza_matrice_aleatorie(n: int, seed: int = 42) -> list[list[int]]:
    """Generates a random symmetric NxN distance matrix with values in [1, 100].

    Args:
        n: Number of cities.
        seed: Random seed for reproducibility.

    Returns:
        Symmetric NxN list of lists of integers. Diagonal is zero.
    """
    random.seed(seed)
    matrice = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = random.randint(1, 100)
            matrice[i][j] = d
            matrice[j][i] = d
    return matrice


def salveaza_matrice(n: int, matrice: list[list[int]], cale: str) -> None:
    """Saves a distance matrix to a text file.

    Args:
        n: Number of cities.
        matrice: NxN distance matrix.
        cale: Output file path.
    """
    with open(cale, 'w') as f:
        f.write(f"{n}\n")
        for rand in matrice:
            f.write(" ".join(str(x) for x in rand) + "\n")


def afiseaza_matrice(n: int, matrice: list[list[int]]) -> None:
    """Prints the distance matrix to stdout in a formatted layout.

    Args:
        n: Number of cities.
        matrice: NxN distance matrix.
    """
    print(f"Number of cities: {n}")
    print("Distance matrix:")
    for rand in matrice:
        print("  " + "  ".join(f"{val:4d}" for val in rand))
    print()
