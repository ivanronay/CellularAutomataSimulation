#define __CL_ENABLE_EXCEPTIONS
#include <CL/opencl.hpp>
#include <iostream>
#include <fstream>
#include "../include/clutils.hpp"

inline double getMs(const cl::Event& e) {
    return (e.getProfilingInfo<CL_PROFILING_COMMAND_END>() - e.getProfilingInfo<CL_PROFILING_COMMAND_START>()) / 1e6;
}


int main() {
    try {
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        if (platforms.empty()) throw std::runtime_error("No OpenCL platforms found");
        
        std::vector<cl::Device> devices;
        platforms.front().getDevices(CL_DEVICE_TYPE_GPU, &devices);
        if (devices.empty()) throw std::runtime_error("No GPU found");
        
        cl::Device device = devices.front();
        cl::Context context(device);
        cl::CommandQueue queue(context, device, CL_QUEUE_PROFILING_ENABLE);
        
        std::cout << "Benchmarking on: " << device.getInfo<CL_DEVICE_NAME>() << "\n";

        cl::Program program(context, loadKernelSource(PROJECT_ROOT "/kernels/main.cl"));
        try {
            program.build({device});
        } catch (const cl::Error&) {
            std::cerr << "Build error:\n" << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device) << "\n";
            return 1;
        }
        
        cl::Kernel update(program, "game_of_life_update");
        cl::Kernel render(program, "render_texture");

        std::vector<std::pair<int, int>> sizes = {
            {100, 100}, {200, 150}, {512, 512}, {1024, 1024}, {2048, 2048}, {4096, 4096}
        };
        
        std::vector<int> wg_sizes = {8, 16, 32};
        
        std::ofstream out(PROJECT_ROOT "/scripts/benchmark_results.csv");
        if (!out.is_open()) throw std::runtime_error("Cannot create output file");
        out << "Width,Height,WG_Size,Update_ms,Render_ms,ReadBuffer_ms,Total_Interop_ms,Total_NonInterop_ms\n";

        for (auto [W, H] : sizes) {
            size_t size = W * H * sizeof(unsigned char);
            auto grid = randomGrid(W, H);
            
            for (int wg : wg_sizes) {
                std::cout << "Testing " << W << "x" << H << " WG: " << wg << "x" << wg << "...\n";
                
                cl::Buffer A(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, size, grid.data());
                cl::Buffer B(context, CL_MEM_READ_WRITE, size);
                cl::Image2D dummy_tex(context, CL_MEM_WRITE_ONLY, cl::ImageFormat(CL_R, CL_FLOAT), W, H);
                
                size_t scratchSize = (wg + 2) * (wg + 2) * sizeof(unsigned char);
                cl::NDRange global(((W + wg - 1) / wg) * wg, ((H + wg - 1) / wg) * wg);
                cl::NDRange local(wg, wg);
                cl::NDRange renderGlobal(W, H);
                
                double t_update = 0, t_render = 0, t_read = 0;
                const int ITERS = 10;
                
                // Set fixed arguments
                update.setArg(2, cl::Local(scratchSize));
                update.setArg(3, W);
                update.setArg(4, H);
                render.setArg(1, dummy_tex);
                render.setArg(2, W);
                render.setArg(3, H);
                
                // Warmup
                update.setArg(0, A); update.setArg(1, B);
                render.setArg(0, B);
                queue.enqueueNDRangeKernel(update, cl::NullRange, global, local);
                queue.enqueueNDRangeKernel(render, cl::NullRange, renderGlobal);
                queue.finish();
                
                for (int i = 0; i < ITERS; ++i) {
                    cl::Event ev_update, ev_render, ev_read;
                    
                    update.setArg(0, A); update.setArg(1, B);
                    queue.enqueueNDRangeKernel(update, cl::NullRange, global, local, nullptr, &ev_update);
                    
                    render.setArg(0, B);
                    queue.enqueueNDRangeKernel(render, cl::NullRange, renderGlobal, cl::NullRange, nullptr, &ev_render);
                    
                    queue.enqueueReadBuffer(B, CL_TRUE, 0, size, grid.data(), nullptr, &ev_read);
                    
                    t_update += getMs(ev_update);
                    t_render += getMs(ev_render);
                    t_read   += getMs(ev_read);
                    
                    std::swap(A, B);
                }
                
                out << W << "," << H << "," << wg << "," 
                    << (t_update/ITERS) << "," << (t_render/ITERS) << "," << (t_read/ITERS) << "," 
                    << (t_update+t_render)/ITERS << "," << (t_update+t_read)/ITERS << "\n";
            }
        }
        std::cout << "Saved to scripts/benchmark_results.csv\n";
    } catch (const cl::Error& e) {
        std::cerr << "OpenCL Error: " << e.what() << " (" << e.err() << ")\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        std::cin.get();
        return 1;
    }
    std::cout << "\nPress Enter to exit...";
    std::cin.get();
    return 0;
}
