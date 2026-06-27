#include <iostream>
#include <vector>
#include <random>
#include <thread>
#include <chrono>
#include "clglutils.hpp"

std::vector<unsigned char> randomGrid(int w, int h) {
    std::vector<unsigned char> g(w * h, 0);
    std::mt19937 rng(1337);
    std::bernoulli_distribution d(0.2);
    for (auto& c : g) c = d(rng) ? 255 : 0;
    return g;
}

std::vector<unsigned char> verticalStripesGrid(int w, int h, int val) {
    std::vector<unsigned char> g(w * h, 0);
    for(int y = 0; y < h; ++y) {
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
            g[y * w + x] = ((x+y) % val == 0) ? 255 : 0;
        }
    }
    return g;
}

const char* VS = "#version 330 core\n"
"const vec2 pos[4]=vec2[4](vec2(-1,-1),vec2(1,-1),vec2(-1,1),vec2(1,1));\n"
"const vec2 uv[4] =vec2[4](vec2(0,0),  vec2(1,0),  vec2(0,1), vec2(1,1));\n"
"out vec2 UV;\n"
"void main(){gl_Position=vec4(pos[gl_VertexID],0,1);UV=uv[gl_VertexID];}\n";

const char* FS = "#version 330 core\n"
"in vec2 UV; out vec4 col; uniform sampler2D tex;\n"
"void main(){float v=texture(tex,UV).r; col=vec4(v,v,v,1);}\n";

int main() {
    const int W = 200, H = 150;
	const int SCALE = 10;
	size_t size = W * H * sizeof(unsigned char);

    glfwInit();
    GLFWwindow* win = glfwCreateWindow(W * SCALE, H * SCALE, "Game of Life", nullptr, nullptr);
    glfwMakeContextCurrent(win);
    // Load OpenGL function pointers
    gladLoadGLLoader((GLADloadproc)glfwGetProcAddress);
    OpenCLEnv env = initOpenCLShared();

    // Build shader
    GLuint vs = glCreateShader(GL_VERTEX_SHADER);   glShaderSource(vs, 1, &VS, nullptr); glCompileShader(vs);
    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER); glShaderSource(fs, 1, &FS, nullptr); glCompileShader(fs);
    GLuint prog = glCreateProgram(); glAttachShader(prog, vs); glAttachShader(prog, fs); glLinkProgram(prog);

    // Texture (GL_RED = 1 channel, unsigned byte)
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, W, H, 0, GL_RED, GL_UNSIGNED_BYTE, nullptr);
    GLuint vao; glGenVertexArrays(1, &vao);

    cl::ImageGL sharedTex(
        env.context,
        CL_MEM_WRITE_ONLY,
        GL_TEXTURE_2D,
        0,
        tex
    );

    cl::Program program;
    buildProgram(program, loadKernelSource("../kernels/main.cl"), env);

    //auto grid = checkersGrid(W, H, 5);
    auto grid = randomGrid(W, H);
    //auto grid = checkersGrid(W, H, 11);
    //auto grid = verticalStripesGrid(W, H,11);

	size_t localSizeX = 32, localSizeY = 32;
	size_t globalSizeX = ((W + localSizeX - 1) / localSizeX) * localSizeX;
	size_t globalSizeY = ((H + localSizeY - 1) / localSizeY) * localSizeY;
	size_t scratchSize = (localSizeX + 2) * (localSizeY + 2) * sizeof(unsigned char);
	cl::NDRange global(globalSizeX, globalSizeY);
	cl::NDRange local(localSizeX, localSizeY);

    cl::Buffer A(env.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, size, grid.data());
    cl::Buffer B(env.context, CL_MEM_READ_WRITE, size);
    cl::KernelFunctor<cl::Buffer, cl::Buffer, cl::LocalSpaceArg, const int, const int> update(program, "game_of_life_update");

    cl::KernelFunctor<cl::Buffer, cl::ImageGL, int, int> render(program, "render_texture");

    std::vector<cl::Memory> glObjects = { sharedTex };

    while (!glfwWindowShouldClose(win)) {

        glFinish();
        env.queue.enqueueAcquireGLObjects(&glObjects);

        update(cl::EnqueueArgs(env.queue,cl::NullRange, global, local),A, B, cl::Local(scratchSize), W, H);
        render(cl::EnqueueArgs(env.queue, cl::NullRange, global), B, sharedTex, W, H);

        env.queue.enqueueReleaseGLObjects(&glObjects);
        env.queue.finish();

        std::swap(A, B);

        glClear(GL_COLOR_BUFFER_BIT);

        glUseProgram(prog);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);
        glUniform1i(glGetUniformLocation(prog, "tex"), 0);

        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

        glfwSwapBuffers(win);
        glfwPollEvents();

        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    glfwTerminate();
    return 0;
}