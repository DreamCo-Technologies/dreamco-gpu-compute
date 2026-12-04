import unittest
from dreamco_gpu_compute.backend import matrix_multiply
class MatrixTests(unittest.TestCase):
    def test_matrix_product(self):
        self.assertEqual(matrix_multiply([[1,2],[3,4]],[[5,6],[7,8]]),[[19.0,22.0],[43.0,50.0]])
    def test_incompatible_shapes(self):
        with self.assertRaises(ValueError): matrix_multiply([[1,2]],[[1,2]])
if __name__=="__main__": unittest.main()
