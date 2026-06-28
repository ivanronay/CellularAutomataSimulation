# GPU-Accelerated Cellular Automata Simulation

A high-performance implementation of **Conway's Game of Life** utilizing **OpenCL** for massively parallel GPU computation and **OpenGL** for real-time zero-copy rendering via the `cl_khr_gl_sharing` interoperability extension.

## Features

- **Zero-copy GPU rendering** — simulation data is written directly into an OpenGL texture from OpenCL, eliminating CPU↔GPU data transfers entirely
- **Shared memory tiling** — the update kernel uses `__local` memory tp drastically reduce global memory bandwidth usage
- **Toroidal boundary conditions** — the grid wraps around on all edges
- **Ping-pong buffer strategy** — double-buffered `cl::Buffer` objects avoid read/write race conditions
- **Benchmark suite** — measures kernel execution times across multiple grid sizes and work-group configurations using OpenCL hardware profiling events

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                          Host (CPU)                         │
│  GLFW window + OpenGL context → bootstrap shared OpenCL env │
└───────────────────────┬─────────────────────────────────────┘
                        │
         ┌──────────────▼──────────────┐
         │       OpenCL (GPU)          │
         │                             │
         │  Buffer A ──► update ──► Buffer B   (ping-pong)
         │                             │
         │  Buffer B ──► render ──────►│
         │                        cl::ImageGL   (shared VRAM)
         └──────────────────────────┬──┘
                                    │ zero-copy
         ┌──────────────────────────▼──┐
         │       OpenGL (GPU)          │
         │  GL Texture → quad shader → display
         └─────────────────────────────┘
```


## Project Structure

```
CellularAutomataSimulation/
├── CMakeLists.txt              # Build configuration (CMake + vcpkg)
├── include/
│   ├── clutils.hpp             # randomGrid(), loadKernelSource() helpers
│   └── clglutils.hpp           # OpenCL+OpenGL shared context initialization
├── kernels/
│   └── main.cl                 # OpenCL kernels: game_of_life_update, render_texture
├── src/
│   ├── main.cpp                # Interactive simulation (OpenGL window)
│   └── benchmark.cpp           # Headless benchmark across grid sizes & WG configs
├── scripts/
│   ├── plot_results.py         # Python script to generate performance plots
│   └── benchmark_results.csv   # Output from the benchmark executable
└── docs/
    ├── report.md               # Technical design & performance analysis
    └── plots/                  # Generated plots (created by plot_results.py)
```

---

## Dependencies

| Dependency | Purpose |
|---|---|
| **OpenCL** (≥ 2.1) | GPU compute; `cl_khr_gl_sharing` extension required |
| **OpenGL** (≥ 3.3) | Rendering |
| **GLFW3** | Window creation & WGL context management |
| **GLAD** | OpenGL function pointer loader |
| **CMake** (≥ 3.20) | Build system |
| **vcpkg** | Dependency management (GLFW, GLAD) |
| **Python 3 + matplotlib** | Benchmark visualization (optional) |


---

## Build & Run

### 1. Configure with CMake (vcpkg toolchain)

```bash
cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE="<path_to_vcpkg>/scripts/buildsystems/vcpkg.cmake"
cmake --build build --config Release
```

### 2. Run the interactive simulation

```bash
./build/Release/CellularAutomataMain.exe
```

Opens a **2000×1500 px** window running Game of Life in real-time. The initial grid is randomly populated.

### 3. Run the benchmark

```bash
./build/Release/CellularAutomataBenchmark.exe
```

Tests all combinations of:
- **Grid sizes:** 100×100, 200×150, 512×512, 1024×1024, 2048×2048, 4096×4096
- **Work-group sizes:** 8×8, 16×16, 32×32

Results are saved to `scripts/benchmark_results.csv`.

### 4. Generate performance plots

```bash
cd scripts
python plot_results.py
```

Plots are saved to `docs/plots/`:
- `scaling_comparison.png` — Interop vs Non-Interop time across grid sizes
- `wg_comparison.png` — Update kernel time vs work-group size (1024×1024 grid)
- `time_breakdown.png` — Stacked update + render kernel time vs CPU readback overhead

