#include <iostream>
#include <vector>
#include <random>
#include <opencv2/highgui.hpp>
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
    OpenCLEnv env = initOpenCL();
    cl::Program program;
    buildProgram(program, loadKernelSource("../kernels/main.cl"), env);

    auto grid = randomGrid(W, H);
    cl::Buffer A(env.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, W * H, grid.data());
    cl::Buffer B(env.context, CL_MEM_READ_WRITE, W * H);
    cl::Kernel kernel(program, "game_of_life_update");

    cv::Mat frame(H, W, CV_8UC1);
    bool paused = false;

    while (true) {
        if (!paused) {
            // logic
        }
        cv::imshow("Game of Life", frame);
        int key = cv::waitKey(1) & 0xFF;
        if (key == 27 || key == 'q') break;
        if (key == ' ') paused = !paused;
        if (key == 'r') { grid = randomGrid(W, H); env.queue.enqueueWriteBuffer(useA ? A : B, CL_TRUE, 0, W * H, grid.data()); }
    }
    return 0;
}