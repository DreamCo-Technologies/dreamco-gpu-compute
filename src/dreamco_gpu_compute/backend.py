"""Bounded CPU primitives and read-only accelerator library discovery."""
from __future__ import annotations
import ctypes.util
import math
from dataclasses import dataclass
from typing import Iterable

MAX_ELEMENTS = 1_000_000


@dataclass(frozen=True)
class BackendProbe:
    name: str
    library_available: bool
    device_verified: bool
    verification_level: str


def discover_backend_libraries() -> tuple[BackendProbe, ...]:
    """Detect shared-library presence only; this does not verify a physical GPU."""
    return (
        BackendProbe("cpu", True, True, "built_in_cpu_runtime"),
        BackendProbe("cuda", ctypes.util.find_library("cuda") is not None, False, "library_presence_only"),
        BackendProbe("metal", ctypes.util.find_library("Metal") is not None, False, "library_presence_only"),
        BackendProbe("opencl", ctypes.util.find_library("OpenCL") is not None, False, "library_presence_only"),
    )


def select_backend(cuda_available: bool, allow_gpu: bool = False) -> str:
    """CUDA is opt-in; callers must supply independently verified device availability."""
    if not isinstance(cuda_available, bool) or not isinstance(allow_gpu, bool):
        raise ValueError("backend selection flags must be booleans")
    return "cuda" if cuda_available and allow_gpu else "cpu"


def select_from_probe(probe: BackendProbe, allow_gpu: bool = False) -> str:
    if not isinstance(probe, BackendProbe) or not isinstance(allow_gpu, bool):
        raise ValueError("a backend probe and boolean opt-in are required")
    if allow_gpu and probe.library_available and probe.device_verified and probe.name != "cpu":
        return probe.name
    return "cpu"


def _finite_values(values: Iterable[float], label: str) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be an iterable of finite numbers")
    data = list(values)
    if len(data) > MAX_ELEMENTS:
        raise ValueError(f"{label} exceeds the element limit")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in data):
        raise ValueError(f"{label} must contain numeric values, not booleans")
    result = [float(value) for value in data]
    if any(not math.isfinite(value) for value in result):
        raise ValueError(f"{label} must contain only finite values")
    return result


def vector_add(left, right):
    a = _finite_values(left, "left vector")
    b = _finite_values(right, "right vector")
    if len(a) != len(b):
        raise ValueError("vectors must have equal length")
    result = [x + y for x, y in zip(a, b)]
    if any(not math.isfinite(value) for value in result):
        raise ValueError("vector addition overflowed")
    return result


def matrix_multiply(left, right):
    a = [_finite_values(row, "left matrix row") for row in left]
    b = [_finite_values(row, "right matrix row") for row in right]
    if not a or not b or not a[0] or not b[0]:
        raise ValueError("matrices must be non-empty")
    if any(len(row) != len(a[0]) for row in a) or any(len(row) != len(b[0]) for row in b):
        raise ValueError("matrices must be rectangular")
    if len(a[0]) != len(b):
        raise ValueError("matrix dimensions are incompatible")
    rows, inner, columns = len(a), len(b), len(b[0])
    if rows * inner > MAX_ELEMENTS or inner * columns > MAX_ELEMENTS or rows * columns > MAX_ELEMENTS:
        raise ValueError("matrix dimensions exceed the element limit")
    result = []
    for row in a:
        output_row = []
        for column in zip(*b):
            value = math.fsum(x * y for x, y in zip(row, column))
            if not math.isfinite(value):
                raise ValueError("matrix multiplication overflowed")
            output_row.append(value)
        result.append(output_row)
    return result
