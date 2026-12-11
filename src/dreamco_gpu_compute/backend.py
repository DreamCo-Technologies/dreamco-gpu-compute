def select_backend(cuda_available: bool, allow_gpu: bool = False) -> str:
    """GPU is opt-in; CPU is the deterministic fallback."""
    return "cuda" if cuda_available and allow_gpu else "cpu"

def vector_add(left, right):
    if len(left) != len(right): raise ValueError("vectors must have equal length")
    return [float(a) + float(b) for a, b in zip(left, right)]

def matrix_multiply(left, right):
    if not left or not right or any(len(row) != len(left[0]) for row in left):
        raise ValueError("left matrix must be non-empty and rectangular")
    if any(len(row) != len(right[0]) for row in right) or len(left[0]) != len(right):
        raise ValueError("matrix dimensions are incompatible")
    columns = list(zip(*right))
    return [[sum(float(a)*float(b) for a,b in zip(row,col)) for col in columns] for row in left]
