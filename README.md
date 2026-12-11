# dreamco-gpu-compute

CUDA, Metal, OpenCL, WebGPU, GPU computing, and parallel processing for the DreamCo engineering network.

## Working vertical slice

This package accepts an explicit inventory of compute devices and produces a conservative, reviewable execution plan. It selects only available, verified local devices with sufficient memory and required training capability. It never probes privileged devices, downloads models, launches jobs, or provisions paid cloud resources.

Cloud fallback is blocked pending separate provider, data-residency, and spending approval. Every plan requires human approval and records `execution_started: false`.

## Development

```bash
python -m pip install --no-deps --no-build-isolation .
python -m unittest discover -s tests -v
```


## Read-only backend discovery and bounded CPU operations

The backend probe checks whether common CUDA, Metal, and OpenCL shared libraries are discoverable, but explicitly reports those checks as library-presence-only; it does not load drivers, initialize devices, or claim that a GPU is usable. GPU selection remains opt-in and requires independently verified device evidence. CPU vector addition and matrix multiplication validate finite numeric inputs, shape compatibility, and element-count bounds.
