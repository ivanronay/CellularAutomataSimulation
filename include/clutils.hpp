#pragma once
#define __CL_ENABLE_EXCEPTIONS
#include <CL/opencl.hpp>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <random>

inline std::string loadKernelSource(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Cannot open kernel file: " + path);
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

inline std::vector<unsigned char> randomGrid(int w, int h) {
    std::vector<unsigned char> g(w * h, 0);
    std::mt19937 rng(1337);
    std::bernoulli_distribution d(0.2);
    for (auto& c : g) c = d(rng) ? 255 : 0;
    return g;
}
