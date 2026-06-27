#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <vector>
#include <random>
#include "clutils.hpp"

std::vector<uchar> randomGrid(int w, int h) {
    std::vector<uchar> g(w * h, 0);
    std::mt19937 rng(1337);
    std::bernoulli_distribution d(0.2);
    for (auto& c : g) c = d(rng) ? 255 : 0;
    return g;
}

int main() {
    const int W = 800, H = 800;

    glfwInit();
    GLFWwindow* win = glfwCreateWindow(W, H, "Game of Life", nullptr, nullptr);
    glfwMakeContextCurrent(win);

    OpenCLEnv env = initOpenCL();
    cl::Program program;
    buildProgram(program, loadKernelSource("../kernels/main.cl"), env);

    auto grid = randomGrid(W, H);
    cl::Buffer A(env.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, W * H, grid.data());
    cl::Buffer B(env.context, CL_MEM_READ_WRITE, W * H);
    cl::Kernel kernel(program, "game_of_life_update");

    std::vector<uchar> frame(W * H);
    bool useA = true;

    while (!glfwWindowShouldClose(win)) {
        runProgram(kernel, useA ? A : B, useA ? B : A, W, H, env);
        useA = !useA;
        env.queue.enqueueReadBuffer(useA ? A : B, CL_TRUE, 0, W * H, frame.data());
        glDrawPixels(W, H, GL_LUMINANCE, GL_UNSIGNED_BYTE, frame.data());
        glfwSwapBuffers(win);
        glfwPollEvents();
    }

    glfwTerminate();
    return 0;
}