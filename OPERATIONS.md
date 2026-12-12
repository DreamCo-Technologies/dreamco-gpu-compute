# Operations

## Purpose
Conservative local compute planning, read-only accelerator-library discovery, and bounded CPU vector/matrix primitives.

## Local validation
Requires Python 3.11 or newer:

```bash
python -m pip install --no-deps --no-build-isolation .
python -m compileall -q src
python -m unittest discover -s tests -v
```

## Runtime and safety boundaries
- This repository is a specialist library, not the central Buddy orchestrator.
- Buddy discovery reads `.dreamco/capability.json`; it must not execute repository code during discovery.
- Accelerator shared-library presence is not proof that a physical device is present or usable.
- GPU selection requires explicit opt-in and an independently verified device probe; the current repository does not implement GPU kernels.
- CPU vector and matrix operations are bounded and reject malformed, non-finite, oversized, or overflowing inputs.
- No network access, model downloads, training, cloud provisioning, or production writes are enabled.
- CI is validation-only.

## Release checklist
1. Exact-head Python CI and Buddy intake checks pass.
2. Domain owner reviews numerical and resource-safety assumptions.
3. Accelerator backend implementation and device validation are separately reviewed before any GPU capability is advertised as executable.
4. The central Dreamcobots registry pins the approved immutable commit SHA.

## Buddy capability manifest
`.dreamco/capability.json` describes current bounded CPU operations and library-presence probes. It does not claim a GPU kernel, device verification, model training, or production readiness.
