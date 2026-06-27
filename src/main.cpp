#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <vector>
#include <random>
#include "clutils.hpp"

std::vector<unsigned char> randomGrid(int w, int h) {
    std::vector<unsigned char> g(w * h, 0);
    std::mt19937 rng(1337);
    std::bernoulli_distribution d(0.2);
    for (auto& c : g) c = d(rng) ? 255 : 0;
    return g;
}

int main() {
    const int W = 800, H = 800;
	size_t size = W * H * sizeof(unsigned char);

    glfwInit();
    GLFWwindow* win = glfwCreateWindow(W, H, "Game of Life", nullptr, nullptr);
    glfwMakeContextCurrent(win);

    OpenCLEnv env = initOpenCL();
    cl::Program program;
    buildProgram(program, loadKernelSource("../kernels/main.cl"), env);

    auto grid = randomGrid(W, H);
    cl::Buffer A(env.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, size, grid.data());
    cl::Buffer B(env.context, CL_MEM_READ_WRITE, size);
    cl::KernelFunctor<cl::Buffer, cl::Buffer, const int, const int> kernel(program, "game_of_life_update");

    std::vector<unsigned char> frame(W * H);

    while (!glfwWindowShouldClose(win)) {
        kernel(cl::EnqueueArgs(env.queue,cl::NDRange(W,H)),A, B, W, H);
        env.queue.enqueueReadBuffer(B, CL_TRUE, 0, size, frame.data());
        std::swap(A, B);
        /*glDrawPixels(W, H, GL_LUMINANCE, GL_UNSIGNED_BYTE, frame.data());
        glfwSwapBuffers(win);
        glfwPollEvents();*/
    }

    glfwTerminate();
    return 0;
}