import unittest
from dreamco_gpu_compute.backend import matrix_multiply


class MatrixTests(unittest.TestCase):
    def test_matrix_product(self):
        self.assertEqual(
            matrix_multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]]),
            [[19.0, 22.0], [43.0, 50.0]],
        )

    def test_invalid_shapes_and_nonfinite_values(self):
        cases = (
            ([[1, 2]], [[1, 2]]),
            ([[1, 2], [3]], [[1], [2]]),
            ([[float("inf")]], [[1]]),
            ([], [[1]]),
        )
        for left, right in cases:
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                matrix_multiply(left, right)


if __name__ == "__main__":
    unittest.main()
