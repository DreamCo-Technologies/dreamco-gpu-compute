import unittest
from dreamco_gpu_compute.backend import select_backend,vector_add
class BackendTests(unittest.TestCase):
 def test_cpu_default(self):self.assertEqual(select_backend(True),"cpu")
 def test_gpu_opt_in(self):self.assertEqual(select_backend(True,True),"cuda")
 def test_add(self):self.assertEqual(vector_add([1,2],[3,4]),[4.0,6.0])
 def test_mismatch(self):
  with self.assertRaises(ValueError):vector_add([1],[1,2])
if __name__=="__main__":unittest.main()
