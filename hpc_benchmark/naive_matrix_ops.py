"""
Naive Matrix Operations Implementation
This module demonstrates inefficient matrix operations with poor data locality.
"""

import time
import random
from typing import Tuple


class NaiveMatrixOperations:
    """
    Naive implementation of matrix operations with poor data locality.
    This implementation prioritizes readability over performance.
    """

    def __init__(self):
        """Initialize the naive matrix operations class."""
        self.operation_count = 0

    def create_matrix(self, rows: int, cols: int) -> list[list[float]]:
        """
        Create a matrix with random values using nested lists.

        Args:
            rows (int): Number of rows in the matrix
            cols (int): Number of columns in the matrix

        Returns:
            list[list[float]]: Matrix represented as nested lists
        """
        return [[random.random() for _ in range(cols)] for _ in range(rows)]

    def matrix_multiply_naive(
        self, A: list[list[float]], B: list[list[float]]
    ) -> list[list[float]]:
        """
        Naive matrix multiplication with poor cache locality.
        Uses the standard i-j-k loop order which causes cache misses.

        Args:
            A (list[list[float]]): First matrix (m x n)
            B (list[list[float]]): Second matrix (n x p)

        Returns:
            list[list[float]]: Result matrix (m x p)
        """
        rows_A, cols_A = len(A), len(A[0])
        rows_B, cols_B = len(B), len(B[0])

        if cols_A != rows_B:
            raise ValueError("Matrix dimensions incompatible for multiplication")

        # Initialize result matrix
        C = [[0.0 for _ in range(cols_B)] for _ in range(rows_A)]

        # Naive i-j-k loop order - poor cache locality
        for i in range(rows_A):
            for j in range(cols_B):
                for k in range(cols_A):
                    C[i][j] += A[i][k] * B[k][j]  # B[k][j] causes cache misses
                    self.operation_count += 1

        return C

    def transpose_naive(self, matrix: list[list[float]]) -> list[list[float]]:
        """
        Naive matrix transpose with poor spatial locality.

        Args:
            matrix (list[list[float]]): Input matrix

        Returns:
            list[list[float]]: Transposed matrix
        """
        rows, cols = len(matrix), len(matrix[0])

        transposed = [[0.0 for _ in range(rows)] for _ in range(cols)]
        # Poor spatial locality - accessing matrix in column-major order
        for i in range(rows):
            for j in range(cols):
                transposed[j][i] = matrix[i][j]

        return transposed

    def sum_matrix_elements(self, matrix: list[list[float]]) -> float:
        """
        Sum all elements in matrix with poor cache utilization.

        Args:
            matrix (list[list[float]]): Input matrix

        Returns:
            float: Sum of all matrix elements
        """
        rows, cols = len(matrix), len(matrix[0])

        total = 0.0
        # Inefficient traversal pattern
        for j in range(cols):
            for i in range(rows):
                total += matrix[i][j]  # Poor spatial locality

        return total


def benchmark_naive_operations(size: int) -> Tuple[float, float, float]:
    """
    Benchmark naive matrix operations and return timing results.

    Args:
        size (int): Size of square matrices to test

    Returns:
        Tuple[float, float, float]: Times for multiplication, transpose, and sum operations
    """
    naive = NaiveMatrixOperations()

    # Create test matrices
    A = naive.create_matrix(size, size)
    B = naive.create_matrix(size, size)

    # Benchmark matrix multiplication
    start_time = time.perf_counter()
    naive.matrix_multiply_naive(A, B)
    mult_time = time.perf_counter() - start_time

    # Benchmark transpose
    start_time = time.perf_counter()
    naive.transpose_naive(A)
    transpose_time = time.perf_counter() - start_time

    # Benchmark sum
    start_time = time.perf_counter()
    naive.sum_matrix_elements(A)
    sum_time = time.perf_counter() - start_time

    return mult_time, transpose_time, sum_time


if __name__ == "__main__":
    # Test the naive implementation
    print("Testing Naive Matrix Operations")
    print("=" * 40)

    test_size = 200
    mult_time, transpose_time, sum_time = benchmark_naive_operations(test_size)

    print(f"Matrix size: {test_size}x{test_size}")
    print(f"Multiplication time: {mult_time:.4f} seconds")
    print(f"Transpose time: {transpose_time:.4f} seconds")
    print(f"Sum time: {sum_time:.4f} seconds")
