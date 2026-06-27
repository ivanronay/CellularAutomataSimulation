cmake_minimum_required(VERSION 3.20)

project(CellularAutomata LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCL REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)
find_package(OpenGL REQUIRED)

add_executable(CellularAutomataMain
  include/clglutils.hpp
  src/main.cpp
  kernels/main.cl
)

target_include_directories(CellularAutomataMain PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(CellularAutomataMain PRIVATE
  OpenCL::OpenCL
  glfw
  glad::glad
  OpenGL::GL
)