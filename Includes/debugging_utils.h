#pragma once
#include <curand_kernel.h>
#include <string>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

using str = std::string;
enum class OptimizerType {SGD, Adam, AdamW, Muon};
static constexpr float XAVIER  = 6e-0f;
static constexpr float NORM = 1.0f;
static constexpr float LEARNING_RATE = 1e-3f;
static constexpr bool SHOULDNORM = false;

template <typename T>
void printHeadGPU(const str& name, T* d_ptr, int start, int elems, int total)
{
    if (!d_ptr || total <= 0 || start < 0 || elems < 0 || start > total || elems > total - start)
    {
        std::cerr << "printHeadGPU: invalid span for " << name << "\n";
        return;
    }
    std::cout << "Printing dimensions for pointer: " << name << "\n";
    std::vector<T> CPU(elems);
    cudaError_t err = cudaMemcpy(CPU.data(), d_ptr + start, sizeof(T) * (size_t)elems, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { std::cerr << "printHeadGPU cudaMemcpy failed (" << name << "): " << cudaGetErrorString(err) << "\n"; return; }
    for(int i = 0; i < elems; ++i){std::cout << CPU[i] << "\t";}
    std::cout << "\n _______________________________ \n";
}

template <typename T>
void printHeadGPU(const str& name, const T* X, const int ch, const int rows, const int cols, const int total)
{
    if (!X || ch <= 0 || rows <= 0 || cols <= 0 || total <= 0)
    {
        std::cerr << "printHeadGPU: invalid args for " << name << "\n";
        return;
    }
    const size_t max_c = (size_t)std::min(3, ch);
    const size_t max_r = (size_t)std::min(5, rows);
    const size_t max_col = (size_t)std::min(5, cols);
    const size_t copy_count = std::min((size_t)total, (max_c * (size_t)rows * (size_t)cols));
    std::vector<T> CPU(copy_count);
    cudaError_t err = cudaMemcpy(CPU.data(), X, sizeof(T) * copy_count, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { std::cerr << "printHeadGPU cudaMemcpy failed (" << name << "): " << cudaGetErrorString(err) << "\n"; return; }

    std::cout << "Printing dimensions for node " << name << "->output \n";
    for (size_t c = 0; c < max_c; ++c)
    {
        std::cout << "Channel " << c << ":\n";
        for (size_t r = 0; r < max_r; ++r)
        {
            for (size_t col = 0; col < max_col; ++col)
            {
                size_t idx = (c * (size_t)rows * (size_t)cols) + (r * (size_t)cols) + col;
                if (idx < copy_count) std::cout << CPU[idx] << "\t";
            }
            std::cout << "\n";
        }
        std::cout << "------------------------------\n";
    }
}

template <typename T>
void printGPU(const str& name, const T* X, const int ch, const int rows, const int cols, const int total)
{
    if (!X || ch <= 0 || rows <= 0 || cols <= 0 || total <= 0)
    {
        std::cerr << "printGPU: invalid args for " << name << "\n";
        return;
    }
    std::vector<T> CPU((size_t)total);
    cudaError_t err = cudaMemcpy(CPU.data(), X, sizeof(T) * (size_t)total, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { std::cerr << "printGPU cudaMemcpy failed (" << name << "): " << cudaGetErrorString(err) << "\n"; return; }

    std::cout << "Printing dimensions for node " << name << "->output \n";
    for (size_t c = 0; c < (size_t)ch; ++c)
    {
        std::cout << "Channel " << c << ":\n";
        for (size_t r = 0; r < (size_t)rows; ++r)
        {
            for (size_t col = 0; col < (size_t)cols; ++col)
            {
                size_t idx = (c * (size_t)rows * (size_t)cols) + (r * (size_t)cols) + col;
                if (idx < (size_t)total) std::cout << CPU[idx] << "\t";
            }
            std::cout << "\n";
        }
        std::cout << "------------------------------\n";
    }
}

template <typename T>
void printClampGPU(const str& name, const T* X, const int precision, const int ch, const int rows, const int cols, const int total)
{
    if (!X || ch <= 0 || rows <= 0 || cols <= 0 || total <= 0)
    {
        std::cerr << "printClampGPU: invalid args for " << name << "\n";
        return;
    }
    std::vector<T> CPU((size_t)total);
    cudaError_t err = cudaMemcpy(CPU.data(), X, sizeof(T) * (size_t)total, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { std::cerr << "printClampGPU cudaMemcpy failed (" << name << "): " << cudaGetErrorString(err) << "\n"; return; }

    // Save current stream state so the precision change doesn't leak
    std::ios oldState(nullptr);
    oldState.copyfmt(std::cout);

    std::cout << std::fixed << std::setprecision(precision);

    std::cout << "Printing dimensions for node " << name << "->output \n";
    for (size_t c = 0; c < (size_t)ch; ++c)
    {
        std::cout << "Channel " << c << ":\n";
        for (size_t r = 0; r < (size_t)rows; ++r)
        {
            for (size_t col = 0; col < (size_t)cols; ++col)
            {
                size_t idx = (c * (size_t)rows * (size_t)cols) + (r * (size_t)cols) + col;
                if (idx < (size_t)total) std::cout << static_cast<double>(CPU[idx]) << "\t";
            }
            std::cout << "\n";
        }
        std::cout << "------------------------------\n";
    }

    std::cout.copyfmt(oldState);  // restore original formatting
}

template <typename T>
void printHeadGrad(const str& name, const T* X, const int ch, const int rows, const int cols, const int total)
{
    if (!X || ch <= 0 || rows <= 0 || cols <= 0 || total <= 0)
    {
        std::cerr << "printHeadGrad: invalid args for " << name << "\n";
        return;
    }
    const size_t max_c = (size_t)std::min(3, ch);
    const size_t max_r = (size_t)std::min(5, rows);
    const size_t max_col = (size_t)std::min(5, cols);
    const size_t copy_count = std::min((size_t)total, (max_c * (size_t)rows * (size_t)cols));
    std::vector<T> CPU(copy_count);
    cudaError_t err = cudaMemcpy(CPU.data(), X, sizeof(T) * copy_count, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { std::cerr << "printHeadGrad cudaMemcpy failed (" << name << "): " << cudaGetErrorString(err) << "\n"; return; }

    std::cout << "Printing dimensions for node " << name << "->grad \n";
    for (size_t c = 0; c < max_c; ++c)
    {
        std::cout << "Channel " << c << ":\n";
        for (size_t r = 0; r < max_r; ++r)
        {
            for (size_t col = 0; col < max_col; ++col)
            {
                size_t idx = (c * (size_t)rows * (size_t)cols) + (r * (size_t)cols) + col;
                if (idx < copy_count) std::cout << CPU[idx] << "\t";
            }
            std::cout << "\n";
        }
        std::cout << "------------------------------\n";
    }

}

inline void printMem(const str& label) 
{
    size_t free_mem = 0, total_mem = 0;
    cudaError_t err = cudaMemGetInfo(&free_mem, &total_mem);
    if (err != cudaSuccess) { printf("[%s] cudaMemGetInfo failed: %s\n", label.c_str(), cudaGetErrorString(err)); return; }
    printf("[%s] GPU free: %.2f MB\n", label.c_str(), free_mem / 1e6);
};

class Timing
{
private:
    std::chrono::time_point<std::chrono::steady_clock> beg, ending;
    str function; 

public:
    Timing(const str& reason);
    ~Timing();
    void start();
    void end();

};

void CheckError(const str& reason);
void CheckKernel(const str& reason);
void CheckCuda(cudaError_t err, const str& reason);

template <typename T>
void SafeCudaMalloc(const str& name, T* &pointer, size_t size)
{   
    if(size < 1 || size > (SIZE_MAX / sizeof(T))) 
    {
        printf("Error in SafeCudaMalloc... %s cannot be allocated size of %zu\n", name.c_str(), size);
        std::exit(1);
    }
    T* tmp = nullptr;
    cudaError_t err = cudaMalloc((void**)&tmp, size * sizeof(T));
    if (err != cudaSuccess) {
        std::cerr << "Failed to allocate " << name << " of size " << size << ": " << cudaGetErrorString(err) << std::endl;
        size_t freeMem = 0, totalMem = 0;
        if (cudaMemGetInfo(&freeMem, &totalMem) == cudaSuccess)
            std::cout << "GPU memory free: " << (freeMem>>20) << " MB of " << (totalMem>>20) << " MB\n";
        std::exit(1);
    }
    pointer = tmp;
}


