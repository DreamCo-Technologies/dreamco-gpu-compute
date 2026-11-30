def select_backend(cuda_available: bool, allow_gpu: bool = False) -> str:
    return "cuda" if cuda_available and allow_gpu else "cpu"
def vector_add(left, right):
    if len(left) != len(right): raise ValueError("vectors must have equal length")
    return [float(a)+float(b) for a,b in zip(left,right)]
