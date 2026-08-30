# GPU-Accelerated Cellular Automata Simulation

A high-performance implementation of [Conway's Game of Life](https://en.wikipedia.org/wiki/Conway%27s_Game_of_Life) utilizing **OpenCL** for massively parallel GPU computation and **OpenGL** for real-time rendering via the `cl_khr_gl_sharing` interoperability extension.

<img width="960" height="494" alt="CA1" src="https://github.com/user-attachments/assets/1b834ff7-0306-40ef-a35f-514e17dd7d3d" />


## Features

- **Zero-copy GPU rendering** - simulation data is written directly into an OpenGL texture from OpenCL, eliminating CPU-GPU data transfers entirely
- **Shared memory tiling** - the update kernel uses `__local` memory tp reduce global memory bandwidth usage
- **Toroidal (periodic) boundary conditions** - the grid wraps around on all edges
- **Ping-pong buffer strategy** - double-buffered `cl::Buffer` objects avoid read/write race conditions
- **Benchmark suite** - measures kernel execution times across multiple grid sizes and work-group configurations using OpenCL hardware profiling events

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                          Host (CPU)                         │
│  GLFW window + OpenGL context → bootstrap shared OpenCL env │
└───────────────────────┬─────────────────────────────────────┘
                        │
         ┌──────────────▼───────────────────────────────────────────┐
         │       OpenCL (GPU)                                       │
         │                                                          │
         │  Buffer A ──► update ──► Buffer B   (ping-pong)          |
         │                                                          │
         │  Buffer B ──► render ──────► cl::ImageGL   (shared VRAM) |
         │                                                          |
         └──────────────────────────┬───────────────────────────────┘
                                    │ 
         ┌──────────────────────────▼───────────┐
         │       OpenGL (GPU)                   │
         │  GL Texture → quad shader → display  |
         └──────────────────────────────────────┘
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

## Building with CMake

```bash
cmake -G "Visual Studio 17 2022" -DCMAKE_TOOLCHAIN_FILE="<path_to_vcpkg>/scripts/buildsystems/vcpkg.cmake"
cmake --build build --config Release
```

## Technical Documentation: GPU-Accelerated Game of Life

### Architecture Overview

The simulation runs Conway's Game of Life entirely on the GPU, using **OpenCL** for computation and **OpenGL** for display, connected via the `cl_khr_gl_sharing` interoperability extension.

The pipeline per frame consists of four stages:

- **Host (CPU):** Initializes a GLFW window and OpenGL context, then bootstraps an OpenCL context linked to the same WGL context via platform-specific properties (`CL_GL_CONTEXT_KHR`, `CL_WGL_HDC_KHR`).
- **Compute (OpenCL):** The update kernel reads the current cell state from one buffer and writes the next generation into a second buffer. The buffers alternate each frame.
- **Render:** A dedicated render kernel transfers data into a `cl::ImageGL` object an OpenCL alias for an OpenGL texture in VRAM.
- **Display (OpenGL):** A fullscreen quad samples the shared texture; the fragment shader maps the single-channel value to a grayscale color.

---

### Design and Optimization Decisions

#### Zero-Copy Interoperability

Standard GPU rendering workflows require transferring data from GPU memory to CPU RAM (`enqueueReadBuffer`) and then re-uploading it to OpenGL (`glTexSubImage2D`) every frame. At large grid sizes this becomes a bottleneck.

By using `cl_khr_gl_sharing`, the OpenCL render kernel writes directly into VRAM. Ownership is transferred explicitly each frame via `enqueueAcquireGLObjects` / `enqueueReleaseGLObjects`, after which OpenGL can immediately sample the texture.

#### Local Memory Tiling

The Game of Life update is memory-bound: each cell requires 9 reads (itself and all 8 neighbors), causing redundant global memory traffic in a naive implementation.

The update kernel loads each work-group's tile into `__local` memory before computing. The local buffer is sized `(local_size + 2) × (local_size + 2)` to include a one-cell **halo border** on each side. Threads cooperatively fill this border from global memory using periodic boundary condition, then synchronize with a `barrier`. All subsequent neighbor reads come from local memory, eliminating repeated global memory fetches.

#### Compute / Render Kernel Separation

While this could have been implemented in one kernel, it was easier to reuse the already existing kernel and keep it nice and modular by completing it with a "render kernel".

#### Ping-Pong Buffers

Two equally-sized `READ_WRITE` device buffers (`A` and `B`) alternate roles each generation. The update kernel reads from `A` and writes the next state into `B`. The render kernel then reads from `B` as well, writing the result directly into the shared OpenGL texture. Only after both kernels have completed (enforced by the `queue.finish()`) are the buffer handles swapped on the host (`std::swap(A, B)`). This pattern eliminates read-after-write hazards with no additional synchronization overhead.

---

### Performance Characteristics

#### Work-Group Size

Tested sizes: **8×8**, **16×16**, **32×32**.

- 8×8 underperforms due to the high halo overhead ratio and poor SM utilization.
- 16×16 and 32×32 perform comparably, with 16×16 being the usual optimum.
- At 32×32, the local buffer is 1156 bytes per work-group, and a platouing performance.

#### Interop vs. Non-Interop Scaling

As grid size increases, the gap between interop and non-interop approaches grows quickly. The interop frame cost grows linearly with pixel count. The non-interop cost includes a CPU readback that is bottlenecked by PCIe bandwidth. At 4096×4096 (~16 million cells), the CPU readback becomes the dominant term.

---

### Benchmark Tool

The benchmark executable runs headless and measures kernel execution times using **OpenCL hardware event profiling** (`CL_QUEUE_PROFILING_ENABLE`).

Each configuration is preceded by one warmup pass and then averaged over 10 iterations. The non-interop cost is simulated by timing `enqueueReadBuffer` in place of the interop render path.

**Tested configurations:**
- Grid sizes: 100×100, 200×150, 512×512, 1024×1024, 2048×2048, 4096×4096
- Work-group sizes: 8×8, 16×16, 32×32

Results are saved to `scripts/benchmark_results.csv` with the following columns: `Width`, `Height`, `WG_Size`, `Update_ms`, `Render_ms`, `ReadBuffer_ms`, `Total_Interop_ms`, `Total_NonInterop_ms`.

Running `scripts/plot_results.py` produces three charts in `docs/plots/`: a scaling comparison (interop vs non-interop), a work-group size comparison, and a time breakdown per frame.

### Benchmark Plots

![Scaling Comparison](scripts/docs/plots/scaling_comparison.png)
*Scaling Comparison (Interop vs Non-Interop): This graph illustrates how the execution time scales with the grid size, comparing the memory copy (Non-Interop) approach against the zero-copy (Interop) approach.*

![Work-group Size Comparison](scripts/docs/plots/wg_comparison.png)
*Work-group Size Comparison: This plot demonstrates the impact of different work-group sizes (8x8, 16x16, 32x32) on performance and execution time.*

![Time Breakdown](scripts/docs/plots/time_breakdown.png)
*Time Breakdown per Frame: This chart provides a detailed breakdown of the kernel execution time components (update and render) across various grid resolutions.*
