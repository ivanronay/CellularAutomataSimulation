# Technical Documentation: GPU-Accelerated Game of Life

## 1. Architecture Overview

The goal of this project is to implement a high-performance simulation of Conway's Game of Life utilizing the GPU for both massive parallel computation and zero-copy rendering. To achieve this, the architecture relies on **OpenGL and OpenCL Interoperability (`cl_khr_gl_sharing`)**.

### Pipeline:
1. **Host (CPU):** Initializes standard GLFW window and OpenGL context, then bootstraps OpenCL using the WGL context properties to create a shared environment.
2. **Compute (OpenCL):** The main simulation runs entirely in VRAM. Ping-pong buffers (`cl::Buffer`) are used to read the current state and write the next state avoiding race conditions.
3. **Render (Interop):** Instead of downloading the computed binary state to CPU RAM (via `enqueueReadBuffer`) and re-uploading it to OpenGL (via `glTexSubImage2D`), a dedicated OpenCL render kernel writes the simulation data directly into a shared OpenCL Image (`cl::ImageGL`) mapped to an OpenGL Texture.
4. **Display (OpenGL):** The OpenGL fragment shader simply samples this texture and displays it on a screen-aligned quad.

---

## 2. Design and Optimization Decisions

### Zero-Copy Interoperability
**Rationale:** Standard GPU workflows suffer from severe bottlenecks due to PCI-e bus transfers. By utilizing `cl_khr_gl_sharing`, the `cl::ImageGL` object acts as an alias to the OpenGL texture in VRAM. 
- **Acquire/Release Semantic:** OpenCL briefly takes ownership of the texture via `enqueueAcquireGLObjects`, executes a write-only kernel, and returns ownership via `enqueueReleaseGLObjects`.
- **Result:** CPU overhead is essentially eliminated, saving milliseconds per frame and drastically increasing theoretical FPS.

### Local Memory Tiling (Shared Memory)
**Rationale:** The Game of Life algorithm is heavily memory-bound. Each cell requires 9 memory reads (itself + 8 neighbors). Without optimization, this leads to immense redundant global memory accesses.
- We utilize `__local` memory to load a tile of the grid.
- **Halo Region (Padding):** The local memory buffer is sized `(local_size + 2) x (local_size + 2)` to accommodate the neighbors on the edges of the work-group tile.
- Threads cooperatively load data into the local buffer (including edge/corner padding that handles the toroidal wrapping rule).
- Once the `barrier(CLK_LOCAL_MEM_FENCE)` is reached, the actual neighborhood computation happens entirely within fast, on-chip local memory.

### Compute vs Render Kernel Separation
**Rationale:** The game logic requires updating an arbitrary grid structure (e.g. 200x150, but computationally padded to multiples of the local work-group size like 224x160).
- The `game_of_life_update` kernel operates on raw binary arrays (`uchar`) to minimize memory footprint.
- The `render_texture` kernel maps the 1D binary array to a 2D float RGBA image format expected by OpenGL. Separating these concerns keeps the compute kernel mathematically pure and simplifies padding logic.

---

## 3. Performance Analysis

The performance of the implementation was profiled utilizing OpenCL Hardware Event Profiling (`CL_QUEUE_PROFILING_ENABLE`) to bypass CPU timer inaccuracies.

### Work-Group Size Comparison
*(Reference: `docs/plots/wg_comparison.png`)*

Testing multiple work-group sizes (8x8, 16x16, 32x32) revealed:
- **8x8** often underutilizes GPU streaming multiprocessors (SMs) because the proportion of "halo" cells loaded versus computed cells is inefficient (too much redundant edge loading).
- **16x16 and 32x32** show much better performance, effectively hiding memory latency. 16x16 is typically the sweet spot for maximizing occupancy on modern architectures without exhausting local memory limits.

### Interop vs Non-Interop Scaling
*(Reference: `docs/plots/scaling_comparison.png` & `time_breakdown.png`)*

As the grid size increases (from 100x100 up to 4096x4096):
- The **Interop** approach scales extremely well. The time taken is strictly `Compute + Render`, both executing entirely on the GPU.
- The **Non-Interop** approach (simulated via `enqueueReadBuffer`) exhibits an exponential spike in execution time. At 4K resolution (approx. 16 Million cells), the PCI-e transfer dominates the frame time.
- The breakdown confirms that while compute time increases linearly with grid area, the CPU readback overhead acts as a massive bottleneck, proving the absolute necessity of OpenGL/OpenCL sharing for real-time visualization applications.

