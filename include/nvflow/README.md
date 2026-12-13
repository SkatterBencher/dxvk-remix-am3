# NVIDIA Flow 2 headers

Public headers of NVIDIA Flow 2, used by `src/dxvk/rtx_render/rtx_flow.cpp` (AquaMark3 RTX: Flow smoke driven by the
game's particles). Only the headers are needed to build; `nvflow_rtx.dll` and `nvflowext_rtx.dll` are loaded at run time
from the RTX Remix runtime.

- `nvflow/`, `nvflowext/`: from NVIDIA's PhysX repository (`flow/include`), BSD 3-Clause, see `LICENSE.md`.
- `nvflow/nanovdb/PNanoVDB.h`: from OpenVDB / NanoVDB (Apache 2.0), as included with Flow.
