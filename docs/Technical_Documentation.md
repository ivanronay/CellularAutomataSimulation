# Technical Documentation: GPU-Accelerated Game of Life

## 1. Architecture Overview

The simulation runs Conway's Game of Life entirely on the GPU, using **OpenCL** for computation and **OpenGL** for display, connected via the `cl_khr_gl_sharing` interoperability extension.

The pipeline per frame consists of four stages:

1. **Host (CPU):** Initializes a GLFW window and OpenGL context, then bootstraps an OpenCL context linked to the same WGL context via platform-specific properties (`CL_GL_CONTEXT_KHR`, `CL_WGL_HDC_KHR`).
2. **Compute (OpenCL):** The update kernel reads the current cell state from one buffer and writes the next generation into a second buffer (ping-pong strategy). The buffers alternate each frame.
3. **Render (Interop):** A dedicated render kernel writes the computed cell state directly into a `cl::ImageGL` object — an OpenCL alias for an OpenGL texture residing in VRAM. No data crosses the PCIe bus.
4. **Display (OpenGL):** A fullscreen quad samples the shared texture; the fragment shader maps the single-channel value to a grayscale color.

---

## 2. Design and Optimization Decisions

### Zero-Copy Interoperability

Standard GPU rendering workflows require transferring data from GPU memory to CPU RAM (`enqueueReadBuffer`) and then re-uploading it to OpenGL (`glTexSubImage2D`) every frame. At large grid sizes this PCIe round-trip becomes the dominant bottleneck.

By using `cl_khr_gl_sharing`, the OpenCL render kernel writes directly into VRAM already owned by OpenGL. Ownership is transferred explicitly each frame via `enqueueAcquireGLObjects` / `enqueueReleaseGLObjects`, after which OpenGL can immediately sample the texture — with zero CPU involvement and zero data transfer.

### Local Memory Tiling (Shared Memory)

The Game of Life update is memory-bound: each cell requires 9 reads (itself and all 8 neighbors), causing massive redundant global memory traffic in a naive implementation.

The update kernel loads each work-group's tile into `__local` (on-chip) memory before computing. The local buffer is sized `(local_size + 2) × (local_size + 2)` to include a one-cell **halo border** on each side. Threads cooperatively fill this border from global memory — including the toroidal wraparound edges and corners — then synchronize with a `barrier`. All subsequent neighbor reads come from fast local memory, eliminating repeated global memory fetches.

### Compute / Render Kernel Separation

The update kernel operates on raw `uchar` ping-pong buffers to minimize memory footprint and keep the arithmetic simple. A separate render kernel handles the format conversion from binary cell state to the float RGBA layout expected by OpenGL. This avoids mixing simulation logic with rendering concerns and allows each kernel to be tuned independently.

### Ping-Pong Buffers

Two equally-sized `READ_WRITE` device buffers (`A` and `B`) alternate roles each generation. The update kernel reads from `A` and writes the next state into `B`. The render kernel then reads from `B` as well, writing the result directly into the shared OpenGL texture. Only after both kernels have completed — enforced by the `queue.finish()` that is already required for the GL interop release — are the buffer handles swapped on the host (`std::swap(A, B)`). This pattern eliminates read-after-write hazards with no additional synchronization overhead.

---

## 3. Performance Characteristics

### Work-Group Size

Tested sizes: **8×8**, **16×16**, **32×32**.

- 8×8 significantly underperforms due to the high halo overhead ratio and poor streaming multiprocessor utilization.
- 16×16 and 32×32 perform comparably, with 16×16 often being the practical optimum: it maximizes SM occupancy without exhausting local memory limits. At 32×32, the local buffer is 1156 bytes per work-group — still well within hardware limits, but occupancy gains plateau.

### Interop vs. Non-Interop Scaling

As grid size increases, the gap between interop and non-interop approaches widens dramatically. The interop frame cost grows linearly with pixel count (pure compute). The non-interop cost includes a CPU readback that is bottlenecked by PCIe bandwidth — a shared, fixed resource. At 4096×4096 (~16 million cells), the CPU readback becomes the dominant term and the frame time is several times higher than the interop case.

---

## 4. Benchmark Tool

The benchmark executable runs headless and measures kernel execution times using **OpenCL hardware event profiling** (`CL_QUEUE_PROFILING_ENABLE`), which reads GPU-internal timestamps directly — unaffected by CPU scheduling jitter.

Each configuration is preceded by one warmup pass and then averaged over 10 iterations. The non-interop cost is simulated by timing `enqueueReadBuffer` in place of the interop render path.

**Tested configurations:**
- Grid sizes: 100×100, 200×150, 512×512, 1024×1024, 2048×2048, 4096×4096
- Work-group sizes: 8×8, 16×16, 32×32

Results are saved to `scripts/benchmark_results.csv` with the following columns: `Width`, `Height`, `WG_Size`, `Update_ms`, `Render_ms`, `ReadBuffer_ms`, `Total_Interop_ms`, `Total_NonInterop_ms`.

Running `scripts/plot_results.py` produces three charts in `docs/plots/`: a scaling comparison (interop vs non-interop), a work-group size comparison, and a time breakdown per frame.
