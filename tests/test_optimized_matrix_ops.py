import unittest
import numpy as np
from hpc_benchmark.optimized_matrix_ops import OptimizedMatrixOperations


class TestOptimizedMatrixOperations(unittest.TestCase):
    def setUp(self):
        self.ops = OptimizedMatrixOperations(block_size=2)  # small block for tests

    def test_create_matrix_numpy(self):
        rows, cols = 5, 7
        matrix = self.ops.create_matrix_numpy(rows, cols)
        self.assertEqual(matrix.shape, (rows, cols))
        self.assertEqual(matrix.dtype, np.float64)
        # Check C-contiguous layout
        self.assertTrue(matrix.flags["C_CONTIGUOUS"])

    def test_matrix_multiply_blocked_small(self):
        A = np.array([[1.0, 2.0], [3.0, 4.0]])
        B = np.array([[5.0, 6.0], [7.0, 8.0]])
        expected = np.dot(A, B)
        C = self.ops.matrix_multiply_blocked(A, B)
        np.testing.assert_allclose(C, expected, rtol=1e-12)

    def test_matrix_multiply_ikj_order_small(self):
        A = np.array([[1.0, 2.0], [3.0, 4.0]])
        B = np.array([[5.0, 6.0], [7.0, 8.0]])
        expected = np.dot(A, B)
        C = self.ops.matrix_multiply_ikj_order(A, B)
        np.testing.assert_allclose(C, expected, rtol=1e-12)

    def test_matrix_multiply_dimension_mismatch(self):
        A = np.ones((2, 3))
        B = np.ones((2, 2))
        with self.assertRaises(ValueError):
            self.ops.matrix_multiply_blocked(A, B)
        with self.assertRaises(ValueError):
            self.ops.matrix_multiply_ikj_order(A, B)

    def test_transpose_blocked(self):
        matrix = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        expected = matrix.T
        transposed = self.ops.transpose_blocked(matrix)
        np.testing.assert_allclose(transposed, expected, rtol=1e-12)

    def test_sum_matrix_elements_optimized(self):
        matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
        expected_sum = np.sum(matrix)
        result_sum = self.ops.sum_matrix_elements_optimized(matrix)
        self.assertAlmostEqual(result_sum, expected_sum)

    def test_sum_matrix_elements_blocked(self):
        matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
        expected_sum = np.sum(matrix)
        result_sum = self.ops.sum_matrix_elements_blocked(matrix)
        self.assertAlmostEqual(result_sum, expected_sum)


if __name__ == "__main__":
    unittest.main()
