import unittest
from hpc_benchmark.naive_matrix_ops import NaiveMatrixOperations


class TestNaiveMatrixOperations(unittest.TestCase):
    def setUp(self):
        self.ops = NaiveMatrixOperations()

    def test_create_matrix_dimensions_and_type(self):
        rows, cols = 5, 7
        matrix = self.ops.create_matrix(rows, cols)
        self.assertEqual(len(matrix), rows)
        self.assertTrue(all(len(row) == cols for row in matrix))
        self.assertTrue(all(isinstance(val, float) for row in matrix for val in row))

    def test_matrix_multiply_naive_small(self):
        A = [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
        B = [
            [5.0, 6.0],
            [7.0, 8.0],
        ]
        expected = [
            [1 * 5 + 2 * 7, 1 * 6 + 2 * 8],
            [3 * 5 + 4 * 7, 3 * 6 + 4 * 8],
        ]
        C = self.ops.matrix_multiply_naive(A, B)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(C[i][j], expected[i][j])

    def test_matrix_multiply_naive_dimension_mismatch(self):
        A = [[1.0, 2.0, 3.0]]
        B = [[1.0, 2.0]]
        with self.assertRaises(ValueError):
            self.ops.matrix_multiply_naive(A, B)

    def test_transpose_naive(self):
        matrix = [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
        expected = [
            [1.0, 4.0],
            [2.0, 5.0],
            [3.0, 6.0],
        ]
        transposed = self.ops.transpose_naive(matrix)
        self.assertEqual(len(transposed), len(expected))
        self.assertEqual(len(transposed[0]), len(expected[0]))
        for i in range(len(expected)):
            for j in range(len(expected[0])):
                self.assertEqual(transposed[i][j], expected[i][j])

    def test_sum_matrix_elements(self):
        matrix = [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
        total = self.ops.sum_matrix_elements(matrix)
        self.assertAlmostEqual(total, 1.0 + 2.0 + 3.0 + 4.0)


if __name__ == "__main__":
    unittest.main()
