# Operations

Compute backend selection with deterministic CPU fallback.

Buddy discovers this repository through dreamco-repo.json and a reviewed adapter. CI is validation-only. No credentials are required for local tests. GPU or production integrations must remain disabled until explicitly configured, reviewed, and benchmarked.

Local tests: PYTHONPATH=src python -m unittest discover -s tests -v

Release only after CI passes, contracts are reviewed, and the central registry pins the approved commit SHA.


## Buddy capability manifest

`.dreamco/capability.json` declares the opt-in backend policy and CPU fallback operations. CUDA/GPU execution is not implemented by the current source and remains unavailable until a separately tested backend and central adapter exist.
