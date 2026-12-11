import unittest
from dreamco_gpu_compute.backend import (
    discover_backend_libraries,
    select_backend,
    select_from_probe,
    vector_add,
)


class BackendTests(unittest.TestCase):
    def test_cpu_default_and_gpu_opt_in(self):
        self.assertEqual(select_backend(True), "cpu")
        self.assertEqual(select_backend(True, True), "cuda")
        self.assertEqual(select_backend(False, True), "cpu")

    def test_probe_library_presence_does_not_verify_device(self):
        probes = discover_backend_libraries()
        self.assertTrue(any(probe.name == "cpu" and probe.device_verified for probe in probes))
        for probe in probes:
            if probe.name != "cpu":
                self.assertFalse(probe.device_verified)
                self.assertEqual(select_from_probe(probe, allow_gpu=True), "cpu")

    def test_add_and_invalid_inputs(self):
        self.assertEqual(vector_add([1, 2], [3, 4]), [4.0, 6.0])
        for left, right in (([1], [1, 2]), ([True], [1]), ([float("nan")], [1])):
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                vector_add(left, right)


if __name__ == "__main__":
    unittest.main()
