"""
Optimized Matrix Operations Implementation
This module demonstrates efficient matrix operations with improved data locality.
"""

import numpy as np
import time
from dataclasses import dataclass
from typing import Tuple


@dataclass
class PerformanceMetrics:
    """Class to store performance metrics for comparison."""

    cache_misses: int = 0
    memory_accesses: int = 0
    execution_time: float = 0.0


class OptimizedMatrixOperations:
    """
    Optimized implementation of matrix operations with improved data locality.
    Implements cache-friendly algorithms based on HPC optimization techniques.
    """

    def __init__(self, block_size: int = 64):
        """
        Initialize optimized matrix operations with configurable block size.

        Args:
            block_size (int): Block size for cache blocking optimization
        """
        self.block_size = block_size
        self.operation_count = 0
        self.metrics = PerformanceMetrics()

    def create_matrix_numpy(self, rows: int, cols: int) -> np.ndarray:
        """
        Create matrix using NumPy for better memory layout.

        Args:
            rows (int): Number of rows
            cols (int): Number of columns

        Returns:
            np.ndarray: Matrix with contiguous memory layout
        """
        return np.random.random((rows, cols)).astype(np.float64, order="C")

    def matrix_multiply_blocked(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        Blocked matrix multiplication for improved cache locality.
        Uses cache blocking (tiling) to reduce cache misses.

        Args:
            A (np.ndarray): First matrix (m x n)
            B (np.ndarray): Second matrix (n x p)

        Returns:
            np.ndarray: Result matrix (m x p)
        """
        m, n = A.shape
        n2, p = B.shape

        if n != n2:
            raise ValueError("Matrix dimensions incompatible for multiplication")

        # Initialize result matrix with zeros
        C = np.zeros((m, p), dtype=np.float64, order="C")

        # Blocked matrix multiplication
        for i0 in range(0, m, self.block_size):
            for j0 in range(0, p, self.block_size):
                for k0 in range(0, n, self.block_size):
                    # Define block boundaries
                    i_end = min(i0 + self.block_size, m)
                    j_end = min(j0 + self.block_size, p)
                    k_end = min(k0 + self.block_size, n)

                    # Multiply blocks with i-k-j order for better cache usage
                    for i in range(i0, i_end):
                        for k in range(k0, k_end):
                            A_ik = A[i, k]  # Load once and reuse
                            for j in range(j0, j_end):
                                C[i, j] += A_ik * B[k, j]
                                self.operation_count += 1

        return C

    def matrix_multiply_ikj_order(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        Matrix multiplication using i-k-j loop order for better cache locality.
        This ordering improves spatial locality by accessing B in row-major order.

        Args:
            A (np.ndarray): First matrix
            B (np.ndarray): Second matrix

        Returns:
            np.ndarray: Result matrix
        """
        m, n = A.shape
        n2, p = B.shape

        if n != n2:
            raise ValueError("Matrix dimensions incompatible")

        C = np.zeros((m, p), dtype=np.float64)

        # i-k-j loop order for better cache locality
        for i in range(m):
            for k in range(n):
                A_ik = A[i, k]  # Load A[i,k] once
                for j in range(p):
                    C[i, j] += A_ik * B[k, j]  # Better spatial locality

        return C

    def transpose_blocked(self, matrix: np.ndarray) -> np.ndarray:
        """
        Cache-friendly matrix transpose using blocking.

        Args:
            matrix (np.ndarray): Input matrix

        Returns:
            np.ndarray: Transposed matrix
        """
        rows, cols = matrix.shape

        transposed = np.zeros((cols, rows), dtype=matrix.dtype, order="C")
        # Blocked transpose for better cache locality
        for i0 in range(0, rows, self.block_size):
            for j0 in range(0, cols, self.block_size):
                i_end = min(i0 + self.block_size, rows)
                j_end = min(j0 + self.block_size, cols)

                # Transpose block
                for i in range(i0, i_end):
                    for j in range(j0, j_end):
                        transposed[j, i] = matrix[i, j]

        return transposed

    def sum_matrix_elements_optimized(self, matrix: np.ndarray) -> float:
        """
        Optimized matrix sum with better cache utilization.

        Args:
            matrix (np.ndarray): Input matrix

        Returns:
            float: Sum of all elements
        """
        # Use NumPy's optimized sum for better cache utilization
        # and vectorized operations
        return np.sum(matrix)

    def sum_matrix_elements_blocked(self, matrix: np.ndarray) -> float:
        """
        Block-wise matrix sum for educational demonstration.

        Args:
            matrix (np.ndarray): Input matrix

        Returns:
            float: Sum of all elements
        """
        rows, cols = matrix.shape

        total = 0.0
        # Process matrix in blocks for better cache locality
        for i0 in range(0, rows, self.block_size):
            for j0 in range(0, cols, self.block_size):
                i_end = min(i0 + self.block_size, rows)
                j_end = min(j0 + self.block_size, cols)

                # Sum block elements
                for i in range(i0, i_end):
                    for j in range(j0, j_end):
                        total += matrix[i, j]

        return total

    def prefetch_data(self, matrix: np.ndarray, row: int, col: int) -> None:
        """
        Simulate data prefetching for demonstration.
        In real implementations, this would use hardware prefetch instructions.

        Args:
            matrix (np.ndarray): Matrix to prefetch from
            row (int): Starting row
            col (int): Starting column
        """
        # This is a conceptual implementation
        # In practice, we would use compiler intrinsics or hardware prefetch
        if row + 1 < matrix.shape[0] and col + 1 < matrix.shape[1]:
            _ = matrix[row + 1, col + 1]  # Trigger cache line load


def benchmark_optimized_operations(
    size: int, block_size: int = 64
) -> Tuple[float, float, float, float]:
    """
    Benchmark optimized matrix operations.

    Args:
        size (int): Size of square matrices
        block_size (int): Block size for optimization

    Returns:
        Tuple[float, float, float, float]: Times for blocked multiplication,
                                          ikj multiplication, transpose, and sum
    """
    optimized = OptimizedMatrixOperations(block_size)

    # Create test matrices with NumPy for better memory layout
    A = optimized.create_matrix_numpy(size, size)
    B = optimized.create_matrix_numpy(size, size)

    # Benchmark blocked matrix multiplication
    start_time = time.perf_counter()
    optimized.matrix_multiply_blocked(A, B)
    blocked_mult_time = time.perf_counter() - start_time

    # Benchmark i-k-j ordered multiplication
    start_time = time.perf_counter()
    optimized.matrix_multiply_ikj_order(A, B)
    ikj_mult_time = time.perf_counter() - start_time

    # Benchmark blocked transpose
    start_time = time.perf_counter()
    optimized.transpose_blocked(A)
    transpose_time = time.perf_counter() - start_time

    # Benchmark optimized sum
    start_time = time.perf_counter()
    optimized.sum_matrix_elements_optimized(A)
    sum_time = time.perf_counter() - start_time

    return blocked_mult_time, ikj_mult_time, transpose_time, sum_time


if __name__ == "__main__":
    # Test the optimized implementation
    print("Testing Optimized Matrix Operations")
    print("=" * 40)

    test_size = 200
    block_size = 64

    blocked_time, ikj_time, transpose_time, sum_time = benchmark_optimized_operations(
        test_size, block_size
    )

    print(f"Matrix size: {test_size}x{test_size}")
    print(f"Block size: {block_size}")
    print(f"Blocked multiplication time: {blocked_time:.4f} seconds")
    print(f"I-K-J multiplication time: {ikj_time:.4f} seconds")
    print(f"Blocked transpose time: {transpose_time:.4f} seconds")
    print(f"Optimized sum time: {sum_time:.4f} seconds")
