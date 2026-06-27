#define __CL_ENABLE_EXCEPTIONS

#define GLFW_EXPOSE_NATIVE_WIN32
#define GLFW_EXPOSE_NATIVE_WGL
#include <fstream>
#include <CL/opencl.hpp>
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

struct OpenCLEnv {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::CommandQueue queue;
};

OpenCLEnv initOpenCLShared() {
    OpenCLEnv env;

    // Getplatforms
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    if (platforms.empty()) throw std::runtime_error("No OpenCL platforms found");
    env.platform = platforms.front();

    // Get devices
    std::vector<cl::Device> devices;
    env.platform.getDevices(CL_DEVICE_TYPE_GPU, &devices);
    if (devices.empty()) throw std::runtime_error("No GPU found");
    env.device = devices.front();

    HGLRC glContext = wglGetCurrentContext();
    HDC   glDC = wglGetCurrentDC();

    cl_context_properties props[] = {
            CL_GL_CONTEXT_KHR,   reinterpret_cast<cl_context_properties>(glContext),
            CL_WGL_HDC_KHR,      reinterpret_cast<cl_context_properties>(glDC),
            CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(env.platform()),
            0
    };

    if (!glContext || !glDC) {
        throw std::runtime_error("No current WGL context");
    }

    // Context and Queue
    env.context = cl::Context(env.device, props);
    env.queue = cl::CommandQueue(env.context, env.device);

    std::cout << "OpenCL Initialized:" << std::endl
        << "  Platform: " << env.platform.getInfo<CL_PLATFORM_NAME>() << std::endl
        << "  Device:   " << env.device.getInfo<CL_DEVICE_NAME>() << std::endl;

    return env;
}

inline std::string loadKernelSource(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Cannot open kernel file: " + path);
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

void buildProgram(cl::Program& program, const std::string& source, const OpenCLEnv& env) {
    program = cl::Program(env.context, source);
    try {
        program.build({ env.device });
    } catch (const cl::Error&) {
        std::cerr << "Error building: " << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(env.device) << std::endl;
        throw;
    }
}

std::vector<unsigned char> randomGrid(int w, int h) {
    std::vector<unsigned char> g(w * h, 0);
    std::mt19937 rng(1337);
    std::bernoulli_distribution d(0.2);
    for (auto& c : g) c = d(rng) ? 255 : 0;
    return g;
}

std::vector<unsigned char> verticalStripesGrid(int w, int h, int val) {
    std::vector<unsigned char> g(w * h, 0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            g[y * w + x] = (x % val == 0) ? 255 : 0;
        }
    }
    return g;
}
std::vector<unsigned char> checkersGrid(int w, int h, int val) {
    std::vector<unsigned char> g(w * h, 0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            g[y * w + x] = ((x + y) % val == 0) ? 255 : 0;
        }
    }
    return g;
}