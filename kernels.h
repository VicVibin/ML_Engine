#pragma once
#include <curand_kernel.h>
#include <string>
#include <cstdint>
#include <cfloat>

static constexpr int BLOCK_SIZE = 32;
static constexpr int WARP_SIZE = 32;
static constexpr int THREADSPERBLOCK = 512;
static constexpr float PIBY2  = 1.57079632679;
static constexpr float PI  = 3.14159265359;
static constexpr bool show_allocation = false;
using str = std::string;

template <typename T>
__global__ void fillKernel(T* data, T value, unsigned long long n) 
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx  >= n) return;
    data[idx] = value;
}

template <typename T, typename V>
__global__ void fillKernel(T* data, V value, unsigned long long n) 
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx  >= n) return;
    data[idx] = static_cast<T>(value);
}

template <typename T>
void Zerograd(const str name, T* ptr, const unsigned long long total)
{
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (total+tpb-1)/tpb;
    fillKernel<<<bpg,tpb>>>(ptr, (T)0.0f, total);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) printf("Zero_grad %s error: %s\n", name.c_str(), cudaGetErrorString(err));
}

template<bool flip, bool deriv>
__global__ void patchify_kernel(const float* __restrict__ input, float* __restrict__ output, const unsigned int batch, 
const unsigned int frames, const unsigned int channels, const unsigned int height, const unsigned int width, const unsigned int p_row, 
const unsigned int p_col)
{
    using u64 = unsigned long long;
    const u64 idx = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 total = static_cast<u64>(batch) * frames * channels * height * width;
    if (idx >= total) return;

    u64 q = idx;
    const u64 w = q % width;    q /= width;
    const u64 h = q % height;   q /= height;
    const u64 c = q % channels; q /= channels;
    const u64 f = q % frames;
    const u64 b = q / frames;

    const u64 patch_rows = height / p_row;
    const u64 patch_cols = width / p_col;
    const u64 token = ((b * frames + f) * patch_rows + h / p_row) * patch_cols + w / p_col;
    const u64 out_idx = ((token * channels + c) * p_row + h % p_row) * p_col + w % p_col;
    // Defines both the patchify and unpatchify operations based on the flip and deriv template parameters
    if constexpr(!flip && !deriv)
        output[out_idx] = input[idx];
    else if constexpr(flip && !deriv)
        output[idx] = input[out_idx];
    else if constexpr(!flip && deriv)
        output[idx] += input[out_idx];
    else // flip && deriv
        output[out_idx] += input[idx];


}

__device__ double atomicAddDouble(double* __restrict__ address, double val);

__device__ inline void atomicMaxFloat(float* __restrict__  addr, float value);

__device__ inline void atomicMinFloat(float* __restrict__ addr, float value);

__device__ __forceinline__ float warpReduceSum(float val, int offset = 16);

__device__ __forceinline__ int batch_chan_offset(int flag, int B_idx, int channel_idx, int num_channels, int inner_size);

__device__ int ceil_div(const int a, const int b);

__global__ void nth_row_kernel(const float* __restrict__ X, float* __restrict__ Y, const int which_row, const int b, const int c, const int h, const int w, const bool deriv);

__global__ void permute(const float* __restrict__ X, float* __restrict__ Y, int d0, int d1, int d2, int d3, int i0, int i1, int i2, int i3, const bool accumulate = false);

__global__ void mulKernel(const float* X, const float* Y, float* Z, const unsigned long long total_size, const bool deriv = false);

__global__ void divKernel(const float* X, const float* Y, const float* X_inp, float* Z, const int condition, const unsigned long long total_size);

__global__ void HeadifyColChannel(const float* __restrict__ input, float* __restrict__ output, const int B, const int req_channels, const int row, const int col, int flag);

__global__ void RotaryPositionalEncoding(const float* __restrict__ X, float* __restrict__ Y, const unsigned int batch, 
const unsigned int channel, const unsigned int height, const unsigned int width, const unsigned int offset, const bool deriv=false, const unsigned int freq_period=0);

__global__ void PEncoding(float* __restrict__ X, const float* batched_t, const unsigned int batch, const unsigned int t_dim, const unsigned long long total_size);

__global__ void MatPEncoding(const float* __restrict__ X, float* __restrict__ output, const int B, const int row, const int col, const unsigned long long total, const int start_idx = 1);

__global__ void bcmm(const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ Z, const  int B, const int num_channels, const int m, const int n, 
                    const int p, const int backward = 0, const int X_full = 3, const int Y_full = 3, const int Z_full = 3, const float scale = 1);

__global__ void bcmmABT(const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ Z, const  int B, const int num_channels, const int m, const int n, const int p,
                    const int backward = 0, const int X_full = 3, const int Y_full = 3, const int Z_full = 3, const float scale = 1);

__global__ void bcmmATB(const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ Z, const  int B, const int num_channels, const int m, const int n, const int p,
                    const int backward = 0, const int X_full = 3, const int Y_full = 3, const int Z_full = 3, const float scale = 1);

__global__ void bcmmT(const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ Z, const  int B, const int num_channels, const int m, const int n, const int p,
                    const int backward = 0, const int X_full = 3, const int Y_full = 3, const int Z_full = 3, const float scale = 1);


__global__ void BatchMean(const float* __restrict__ data, float* __restrict__ mean, const int B, const int channels, const int row, const int col, const bool scale = true);

__global__ void LayerMean(const float* __restrict__ data, float* __restrict__ mean, const int B, const int channels, const int row, const int col, const bool scale = true);

__global__ void GroupMean(const float* __restrict__ data, float* __restrict__ mean,const int B,const int channels,const int groups, const int row, const int col, const bool scale = true);

__global__ void InstanceMean(const float* __restrict__ data, float* __restrict__ mean,const int B,const int channels,const int row,const int col, const bool scale = true);


__global__ void BatchStd(const float* __restrict__ data,const float* __restrict__ mean,float* __restrict__ std,const int B, const int channels, const int row, const int col);

__global__ void LayerStd(const float* __restrict__ data,const float* __restrict__ mean,float* __restrict__ std,const int B, const int channels, const int row, const int col);

__global__ void GroupStd(const float* __restrict__ data,const float* __restrict__ mean,float* __restrict__ std,const int B,const int channels,const int groups, const int row, const int col);

__global__ void InstanceStd(const float* __restrict__ data,const float* __restrict__ mean,float* __restrict__ std,const int B,const int channels, const int row, const int col);



__global__ void LNorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__ std,const int B,const int channels,
                      const int row,const int col,const float gamma,const float beta,const float epsilon);

__global__ void BNorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__ std,const int B,const int channels,
                      const int row, const int col,const float gamma,const float beta, const float epsilon);

__global__ void GNorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__ std,const int B,const int channels, 
                      const int groups, const int row, const int col, const float gamma, const float beta, const float epsilon); 

__global__ void INorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__ std,const int B,const int channels, 
                      const int row,const int col,const float gamma, const float beta, const float epsilon); 


                      
__global__ void LayerBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, const float* __restrict__ ggamma,const float* __restrict__ ggammanode, const float* __restrict__ variance, 
                              const float gamma, const float epsilon, const int B, const int channels, const int row, const int col, const float beta = 0.0f);

__global__ void BatchBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, const float* __restrict__ ggamma,const float* __restrict__ ggammanode, 
                              const float* __restrict__ variance, const float gamma, const float epsilon,
                              const int B, const int channels, const int row, const int col, const float beta = 0.0f);

__global__ void GroupBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, const float* __restrict__ ggamma, const float* __restrict__ ggammanode, 
                              const float* __restrict__ variance, const float gamma, const float epsilon, const int B, 
                              const int channels, const int groups, const int row, const int col, const float beta = 0.0f);

__global__ void InstanceBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, const float* __restrict__ ggamma,const float* __restrict__ ggammanode, 
                              const float* __restrict__ variance, const float gamma, const float epsilon, const int B, 
                              const int channels, const int row, const int col, const float beta = 0.0f);

__global__ void VectorMean(const float* __restrict__ data, float* __restrict__ mean, const int col, const bool scale = true);

__global__ void VectorStd(const float* __restrict__ data, const float* __restrict__ mean, float* __restrict__ std, const int col);

__global__ void VNorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__ std,
const unsigned long long total, const int col, const float gamma, const float beta, const float epsilon);

__global__ void VectorBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad,
const float* __restrict__ ggamma, const float* __restrict__ ggammanode, const float* __restrict__ variance,
const float gamma, const float epsilon, const unsigned long long total, const int col, const float beta = 0.0f);

__global__ void LayerMeanGrad(const float* __restrict__ ngrad, float* __restrict__ igrad, const int B, const int channels, const int row, const int col);

__global__ void BatchMeanGrad(const float* __restrict__ ngrad, float* __restrict__ igrad, const int B, const int channels, const int row, const int col);

__global__ void dropoutKernel(const float* __restrict__ data, float* __restrict__ mask, float* __restrict__ output, const unsigned long long size, const float p, const uint64_t seed, const int deriv =0);

__global__ void Standard_Weights(float* __restrict__ w, const unsigned long long size, const float scale, const uint64_t seed);

__global__ void PadOutput(const float* __restrict__ input, float* __restrict__ output, const int B, const int channels, 
                          const int inH, const int inW, const int outH, const int outW, const int padTop, const int padLeft);

__global__ void CV2D(const float* __restrict__ X, const float* __restrict__ K, const float* __restrict__ bias, float* __restrict__ Y, 
                     const int N, const int Cout, const int Cin, const int H, const int W, const int KH=3, const int KW=3, const int pad=0, const int stride=1);

__global__ void GV2D(const float* __restrict__ X, const float* __restrict__ dZ, float* __restrict__ dK, const int B, 
                     const int out,const int in,const int a,const int b,const int c,const int d,const int pad,const int stride);

__global__ void CV2D_GradInput(const float* __restrict__ dY,const float* __restrict__ K, float* __restrict__ dX,
                               const int B, const int out, const int inp, const int a, const int b,const int c,
                               const int d, const int outR, const int outC, const int pad,  const int stride);

__global__ void CV2D_Tiled(const float* __restrict__ X, const float* __restrict__ K, const float* __restrict__ bias, float* __restrict__ Y, 
                     const int B, const int Cout, const int Cin, const int H, const int W, const int KH, const int KW, const int pad, const int stride);

__global__ void CV2D_GradInput_Tiled(const float* __restrict__ dY, const float* __restrict__ K, float* __restrict__ dX,
                               const int B, const int out, const int inp, const int a, const int b, const int c,
                               const int d, const int outR, const int outC, const int pad, const int stride);

__global__ void GV2D_Tiled(const float* __restrict__ X, const float* __restrict__ dZ, float* __restrict__ dK, float* __restrict__ dB, const int B, 
                     const int out, const int in, const int a, const int b, const int c, const int d, const int pad, const int stride, const int split_size);

__global__ void CV2D_3x3(const float* __restrict__ X, const float* __restrict__ K, const float* __restrict__ bias, float* __restrict__ Y, 
                     const int B, const int Cout, const int Cin, const int H, const int W, const int pad);

__global__ void CV2D_GradInput_3x3(const float* __restrict__ dY, const float* __restrict__ K, float* __restrict__ dX,
                               const int B, const int out, const int inp, const int a, const int b, const int outR, const int outC, const int pad);

__global__ void GV2D_3x3(const float* __restrict__ X, const float* __restrict__ dZ, float* __restrict__ dK, float* __restrict__ dB, const int B,
                     const int out, const int in, const int a, const int b, const int pad, const int split_size);

__global__ void CVT2D(const float* __restrict__ input, const float* __restrict__ weights, const float* __restrict__ bias, 
                      float* __restrict__ output, const int B, const int out_channels,  const int inp_channels,  
                      const int inp_h, const int inp_w, const int kernel_h, const int kernel_w, const int pad, const int stride);

__global__ void GVT2D(const float* __restrict__ input,const float* __restrict__ grad_output,float* __restrict__ grad_weights,
                      const int B, const int out_channels, const int inp_channels,const int inp_h, const int inp_w,
                      const int kernel_h, const int kernel_w,const int pad, const int stride);

__global__ void CVT2D_GradInput(const float* __restrict__ grad_output, const float* __restrict__ weights, float* __restrict__ grad_input, 
                                const int B, const  int out_channels, const int inp_channels, const int inp_h, const int inp_w, 
                                const int kernel_h, const int kernel_w, const int pad, const int stride);

__global__ void CVT2D_2x2(const float* __restrict__ input, const float* __restrict__ weights, const float* __restrict__ bias, 
                      float* __restrict__ output, const int B, const int out_channels, const int inp_channels, const int inp_h, const int inp_w);

__global__ void GVT2D_2x2(const float* __restrict__ input, const float* __restrict__ grad_output, float* __restrict__ grad_weights, float* __restrict__ grad_bias,
                      const int B, const int out_channels, const int inp_channels, const int inp_h, const int inp_w, const int split_size);

__global__ void CVT2D_GradInput_2x2(const float* __restrict__ grad_output, const float* __restrict__ weights, float* __restrict__ grad_input, 
                                const int B, const int out_channels, const int inp_channels, const int inp_h, const int inp_w);

__global__ void ReLU(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size);

__global__ void deriv_ReLU(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size);

__global__ void LeakyReLU(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size);

__global__ void deriv_LeakyReLU(const float* __restrict__ X, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size);

__global__ void SiLU(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size);

__global__ void deriv_SiLU(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size);

__global__ void TaNH(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size);

__global__ void deriv_TaNH(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size);

__global__ void GeLU(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size);

__global__ void deriv_GeLU(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size);

__global__ void Sigmoid(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size);

__global__ void deriv_Sigmoid(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size);


__global__ void FusedCropConcatKernel(const float* __restrict__ X1, const float* __restrict__ X2, float* __restrict__ Y,
const int batch, const int c1, const int c2, const int a1, const int b1, const int a,  const int b, const bool broadcast2);

__global__ void FusedSplitUncropKernel( float* __restrict__ gradX1, float* __restrict__ gradX2, const float* __restrict__ gradY,
const int batch, const int c1, const int c2, const int a1, const int b1,const int a,  const int b,const bool broadcast2);

__global__ void Channel_Concat(const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ Z, const int B, const int c1, const int c2, const int row, const int col);

__global__ void Channel_Split(float* __restrict__ X, float* __restrict__ Y, const float* __restrict__ Z, const int B, const int c1, const int c2, const int row, const int col);

__global__ void Column_Concat(const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ Z, const int B, const int channel, const int row, const int c1, const int c2);

__global__ void Column_Split(float* __restrict__ X, float* __restrict__ Y, const float* __restrict__ Z, const int B, const int channel, const int row, const int c1, const int c2);

__global__ void Vector_Concat(const float* __restrict__ X, float* __restrict__ Y, const int B, const int channel,
                             const int row, const int a_col, const int total_col, const int col_offset);

__global__ void Vector_Split(const float* __restrict__ dB, float* __restrict__ dA, const int B, const int channel,
                       const int row, const int a_col, const int total_col, const int col_offset);

__global__ void Row_Concat(const float* __restrict__ X, float* __restrict__ Y, const int B, const int channel,
                           const int a_row, const int col, const int total_row, const int row_offset);

__global__ void Row_Split(const float* __restrict__ dB, float* __restrict__ dA, const int B, const int channel,
                          const int a_row, const int col, const int total_row, const int row_offset);

__global__ void transpose(const float* __restrict__ X, float* __restrict__ output, const int B, const int channels, 
                          const int row, const int col, const int grad = 0);

__global__ void CopynCrop(const float* __restrict__ X, float* __restrict__ Y, const int B, const int depth, const int a, const int b, const int c, const int d);

__global__ void PaddingCrop(const float* __restrict__ X, float* __restrict__ Y, const int B,const int depth,const int a, const int b, const int c, const int d);

__global__ void SumSquared(double* __restrict__ scale, const float* __restrict__ grad, const unsigned long long total_size);

template <typename T>
__global__ void Compare(const T* __restrict__ scale, const T* __restrict__ scale_test, const float epsilon, unsigned long long total)
{   
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    const T a = scale[idx];
    const T b = scale_test[idx];
    if(fabs((double)(a-b)) > (double)epsilon) 
    {
        __trap();
        return;
    }
}

void MuonUpdate(float* __restrict__ output, const float* __restrict__ grad, float* __restrict__ b_t, float* __restrict__ O_t, const float mew, const float lr, const int H, const int W);

__global__ void SGDUpdate(float* __restrict__ output, const float* __restrict__ grad, const unsigned long long total_size, const float lr);

__global__ void AdamUpdate(float* __restrict__ output, const float* __restrict__ grad, const unsigned long long total_size, const int t, float* __restrict__ m, float* __restrict__ v,
                           const float b1, const float b2, const float epsilon, const float lr);

__global__ void AdamWUpdate(float* __restrict__ output, const float* __restrict__ grad, const unsigned long long total_size, const int t, float* __restrict__ m, float* __restrict__ v,
                           const float b1, const float b2, const float epsilon, const float lambda, const float lr);

__global__ void KeyPrepareUpdate(float* __restrict__ embed_grad, const float* __restrict__ input_grad, const int* __restrict__ keys, const int clen, const int max_clen, const int vocab, const int embed_dim, const unsigned long long total);

__global__ void OneHotEmbeddings(float* __restrict__ output, const int* __restrict__ keys,int clen,int max_clen,int vocab_size, const unsigned long long total_size);

__global__ void BCompress(const float* __restrict__ X, float* __restrict__ Y, int B,int channels, int rows, int columns, const float scale = 1.0f);

__global__ void BCumAdd(float* __restrict__ X, const float* __restrict__ Y, int B, int channels, int rows, int columns);

__global__ void broadcast_add_general(const float* __restrict__ X, const float* __restrict__ bias, float* __restrict__ output, const int B, const int channels, 
const int a, const int b, const int c, const int d);

__global__ void broadcast_add_backward(const float* __restrict__ grad_out, float* __restrict__ grad_B, const int B, const int channels, 
const int a, const int b, const int c, const int d);

__global__ void broadcast_mul_general(const float* __restrict__ X, const float* __restrict__ bias, float* __restrict__ output, const int B, const int channels, 
const int a, const int b, const int c, const int d);

__global__ void broadcast_mul_backward_X(const float* __restrict__ grad_out, const float* __restrict__ bias, float* __restrict__ grad_X,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d);

__global__ void broadcast_mul_backward_B(const float* __restrict__ grad_out, const float* __restrict__ X, float* __restrict__ grad_B,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d);


                                          
__global__ void broadcast_div_general(const float* __restrict__ X, const float* __restrict__ bias, float* __restrict__ output, 
                                      const int batch_size, const int channels, const int a, const int b, const int c, const int d);

__global__ void broadcast_div_backward_X(const float* __restrict__ grad_out, const float* __restrict__ bias, float* __restrict__ grad_X,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d);

__global__ void broadcast_div_backward_B(const float* __restrict__ grad_out, const float* __restrict__ X, const float* __restrict__ B, float* __restrict__ grad_B,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d);

__global__ void broadcast_div_left_general(const float* __restrict__ num, const float* __restrict__ den, float* __restrict__ output, 
                                      const int batch_size, const int channels, const int a, const int b, const int c, const int d);

__global__ void broadcast_div_left_backward_den(const float* __restrict__ grad_out, const float* __restrict__ num, const float* __restrict__ den, float* __restrict__ grad_den,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d);

__global__ void broadcast_div_left_backward_num(const float* __restrict__ grad_out, const float* __restrict__ den, float* __restrict__ grad_num,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d);

                                        

__global__ void broadcast_channel_add(const float* __restrict__ X, const float* __restrict__ bias, float* __restrict__ output, 
const unsigned int batch, const unsigned int channels, const unsigned int row, const unsigned int col);

__global__ void Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total);

template<typename T1, typename T2>
__global__ void WriteConvert(const T1* __restrict__ input, T2* __restrict__ output, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockDim.x* blockIdx.x;
    if(idx >= total) return;
    output[idx] = static_cast<T2>(input[idx]); 
    return;
}

template<typename T>
__global__ void Write_Numerals(T* __restrict__ X, const unsigned long long total)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    X[idx] = idx;
}

__global__ void Scale_Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total, const float scale);

__global__ void Scale_Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total, const float* scale, const bool divide = false);

__global__ void Scale_Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned int batch, const unsigned long long total, const float* scale, const bool divide = false);

__global__ void Scale_Write_Left(const float* __restrict__ num, const float* __restrict__ den, float* __restrict__ Y, const unsigned int num_batch, const unsigned int den_batch, const unsigned long long total);

__global__ void Accumulate_Left_Div(const float* __restrict__ grad_out, const float* __restrict__ num, const float* __restrict__ den, float* __restrict__ grad_den, const unsigned int num_batch, const unsigned int den_batch, const unsigned long long total);

__global__ void ScalarMulGradScale(const float* __restrict__ grad_out, const float* __restrict__ X, float* __restrict__ grad_scale, const unsigned int scale_batch, const unsigned int x_batch, const unsigned long long total);

__global__ void ScalarDivGradScale(const float* __restrict__ grad_out, const float* __restrict__ X, const float* __restrict__ scale, float* __restrict__ grad_scale, const unsigned int scale_batch, const unsigned int x_batch, const unsigned long long total);

__global__ void ScalarDivLeftGradNum(const float* __restrict__ grad_out, const float* __restrict__ den, float* __restrict__ grad_num, const unsigned int num_batch, const unsigned int den_batch, const unsigned long long total);

__global__ void AccumulateBC(const float* __restrict__ X, const float* __restrict__ scale, float* __restrict__ Y, const unsigned int B, const unsigned int C, const unsigned int H, const unsigned int W);

__global__ void AccumulateBC_Grad(const float* __restrict__ X, const float* __restrict__ scale, const float* __restrict__ upstream, float* __restrict__ Y, const unsigned int B, const unsigned int C, const unsigned int H, const unsigned int W);

__global__ void AccumulateB(const float* __restrict__ X, float* __restrict__ Y, const float* scale, const unsigned int batch, const unsigned long long total, const bool divide=false);

__global__ void SelfAdd(float* __restrict__ X, const unsigned long long total_size, const float scale);

__global__ void Accumulate(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total_size, const float scale = 1.0f);

__global__ void Accumulate(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total_size, const float* scale, const bool divide=false);

__global__ void ScaleAdd(const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ Z, const float scale, const unsigned long long total_size);

__global__ void softmax_ce_backward_kernel(const float* __restrict__ softmax, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ dX, const float inv_norm, const unsigned long long total, const bool last, const float* __restrict__ target_row_sum = nullptr, const int row_width = 1);

__global__ void Update(float* __restrict__ output, const float*  __restrict__ grad, const unsigned long long total_size, const double* __restrict__ scale, const float lr);

__global__ void batch_channel_squeeze(const float* __restrict__ X, float* __restrict__ sum_out, const unsigned int batch, const unsigned int depth, const unsigned int a, const unsigned int b);

__global__ void Channel_Squeeze1D(const float* __restrict__ X, float*  __restrict__ sum_out, const int B, const int depth, const int a, const int b);

template <typename T1, typename T2>
__global__ void SV(T1* __restrict__ X, const T2 scale, const unsigned long long total, const int type)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total){return;}
    const T1 factor = scale;
    if(type==0) X[global_idx] *= factor;
    else X[global_idx] /= factor;
}

template <typename T1, typename T2>
__global__ void SG(const T1* __restrict__ X, T1* __restrict__ Y, const T2 scale, const unsigned long long total, const int deriv)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total){return;}
    const T1 factor = scale;
    if(deriv==0) Y[global_idx] = X[global_idx] * factor;
    else Y[global_idx] += X[global_idx] * factor;

}

template <typename T1, typename T2>
__global__ void SP(T1* __restrict__ X, const T2 *scale, const unsigned long long total, const int type)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total){return;}
    const T1 factor = scale[0];
    if(type==0) X[global_idx] *= factor;
    else X[global_idx] /= factor;
}


__global__ void Sqrt_Scale(double* __restrict__ X, const double scale, const int type = 0);

__global__ void Clip_Scale(double* __restrict__ X, const double max_norm);


__global__ void mse_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool deriv);

__global__ void  ce_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool deriv);

__global__ void   e_kernel(const float* __restrict__ X, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool deriv);


__global__ void scalar_mse_kernel(const float* __restrict__ X, const float* __restrict__ target, float*__restrict__ output, const unsigned long long total);

__global__ void scalar_mae_kernel(const float* __restrict__ X, const float* __restrict__ target, float*__restrict__ output, const unsigned long long total);

__global__ void scalar_ce_kernel(const  float* __restrict__ X, const float* __restrict__ target, float*__restrict__ output, const unsigned long long total);

__global__ void scalar_sce_kernel(const float* __restrict__ logits, const float* __restrict__ maxArr, const float* __restrict__ sumArr, const float* __restrict__ target, float* __restrict__ output, const int col, const unsigned long long total);

__global__ void scalar_bce_kernel(const  float* __restrict__ X, const float* __restrict__ target, float*__restrict__ output, const unsigned long long total);

__global__ void scalar_mce_kernel(const  float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ mask, const float* norm_count, float*__restrict__ output, const unsigned int row, const unsigned int col, const unsigned long long total);

__global__ void scalar_e_kernel( const  float* __restrict__ X, float* __restrict__ output, const int B, const unsigned long long total);


__global__ void deriv_mse_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total,const bool last, const bool full);

__global__ void deriv_mae_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total,const bool last, const bool full);

__global__ void deriv_ce_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool full, const float scale = 1.0f);

__global__ void deriv_bce_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool full);

__global__ void deriv_mce_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, const float* __restrict__ mask, 
const float* __restrict__ norm_count, float* __restrict__ output, const unsigned int row, const unsigned int col,  const unsigned long long total,
const bool last, const bool full, const float scale = 1.0f);

__global__ void deriv_e_kernel(const float* __restrict__ X, const float* __restrict__ grad, float* __restrict__ output, const int B, const unsigned long long total, const bool last, const bool full);



__global__ void idx_mse_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ t_idx, float* __restrict__ out, const int B, const int col);

__global__ void idx_mse_backward(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ t_idx, const float* __restrict__ grad, float* __restrict__ out, const int B, const int col, const bool last, const bool full);

__global__ void idx_huber_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ t_idx, float* __restrict__ out, const int B, const int col, const float delta);

__global__ void idx_huber_backward(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ t_idx, const float* __restrict__ grad, float* __restrict__ out, const int B, const int col, const float delta, const bool last);


__global__ void BatchMinMaxNorm(float* __restrict__ X, const float* __restrict__ max, const float *__restrict__ min, const int B, const unsigned long long total_size);

__global__ void BatchMinMaxDeNorm(float* __restrict__ X, const float max, const float min,const int B, const unsigned long long total_size);

__global__ void StdNorm(float* __restrict__ X, const float img_max, const float mean, const float std, const unsigned long long total);

__global__ void StdDeNorm(float* __restrict__ X, const float img_max, const float mean, const float std, const unsigned long long total);

__global__ void AddNoise(float* __restrict__ X, const float* __restrict__ noise, const float* __restrict__ t, const int T, const unsigned int batch, const unsigned long long total_size);

__global__ void UnifNoise_from(float*__restrict__ Y, const float* __restrict__ min, const float* __restrict__ max, const unsigned long long total_size, const uint64_t seed);

__global__ void UnifNoise(float*__restrict__ Y, const float mean, const float std, const unsigned long long total_size, const uint64_t seed);

__global__ void GaussianNoise(float* __restrict__ Y, const float mean, const float std, const unsigned long long total_size, const uint64_t seed);

__global__ void ReplaceNoise(float* __restrict__ X, const float* __restrict__ Y, const float beta, const unsigned long long total_size, const uint64_t seed);


__global__ void BMax(const float* __restrict__ data, float* __restrict__ value, int B, int channel, int out_size);

__global__ void BMin(const float* __restrict__ data, float* __restrict__ value, int B, int channel, int out_size);

__global__ void FindMax(const float* __restrict__ data, float* __restrict__ maxArr, int B, int channels, int row, int col, int type);

__global__ void FindMaxM(const float* __restrict__ data, float* __restrict__ maxArr, int B, int channels, int row, int col, int type, const int kv_offset = 0);

__global__ void SumRows(const float* __restrict__ data, float* __restrict__ arr, const int B, const int channels, const int row, const int col);

__global__ void SumCols(const float* __restrict__ data, float* __restrict__ arr, const int B, const int channels, const int row, const int col, const bool safe_zero = true);

__global__ void SumToOneKernel(const float* __restrict__ data, int* __restrict__ invalid, const unsigned long long rows, const int col, const float tol);

__global__ void Scale_arr(float* __restrict__ data, const float* __restrict__ arr, const int B, const int channels, const int row, const int col, const int mode, const int transposed);

__global__ void Accumulate_rmsnorm_kernel(const float* __restrict__ grad, const float* __restrict__ normalized, const float* __restrict__ norms, float* __restrict__ x_grad, const int B, const int channels, const int row, const int col, const int type);

__global__ void natural_logarithm(const float* __restrict__ data, const float* __restrict__ surrogate_deriv, float* __restrict__ output, const unsigned long long total_size, const int deriv=0);

__global__ void exponentiate(const float* __restrict__ data, const float* __restrict__ surrogate_deriv, float* __restrict__ output, const unsigned long long total_size, const int deriv=0);
__global__ void exponentiate(const float* __restrict__ data, float* __restrict__ output, const float* __restrict__ maxArr, const int channels, const int row, const int col, const int type, const unsigned long long total_size);

void SoftMax(const float* __restrict__ data, float* __restrict__ arr, float* __restrict__ output, float* __restrict__ maxArr, const int B, const int channels, const int row, const int col, const int type);

__global__ void deriv_softmax(const float* __restrict__ output, const float* __restrict__ grad, float* __restrict__ dinput, const int B, const int channels, const int row, const int col, const int type);

void deriv_SoftMax(const float* __restrict__ output,const float* __restrict__ grad, float* __restrict__ dinput, const int B,const int channels,const int row,const int col, const int type);

__global__ void exponentiateM(const float* __restrict__ data, float* __restrict__ output, const float* __restrict__ maxArr, const int channels, const int row, const int col, const int type, const unsigned long long total_size, const int kv_offset = 0);

void SoftMask(const float*__restrict__ data, float* __restrict__ arr, float* __restrict__ output, float* __restrict__ maxArr, const int B, const int channels, const int row, const int col, const int type, const int kv_offset = 0);

__global__ void SumSquaredSqrtRows(const float* __restrict__ data, float* __restrict__ arr,const int B, const int channels, const int row, const int col);

__global__ void SumSquaredSqrtCols(const float* __restrict__ data, float* __restrict__ arr,const int B, const int channels, const int row, const int col);

template<typename numeric>
__global__ void ISNAN(const numeric* __restrict__ X, const unsigned long long total)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    if(X[idx] != X[idx])
    {
        printf("NaN at idx=%llu, value=%f\n", idx, (double)X[idx]);
        __trap();
    }
    return;
}

__global__ void GatherEmbeddings(float* __restrict__ output,const float* __restrict__ EmbedSpace,const int* __restrict__ keys, int c, int max_c, const int embed_dim, const unsigned long long total, const int vocab = 2147483647);

__global__ void GatherKeys(float* __restrict__ output, const int* __restrict__ keys, int c, int max_c, const unsigned long long total);

template <typename T1, typename T2>
void ScaleValue(T1*  __restrict__ X, const T2 scale, const unsigned long long total, const int type = 0)
{
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (total + tpb - 1) / tpb;
    SV<<<bpg, tpb>>>(X, scale, total, type);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) printf("ScaleValue error: %s\n", cudaGetErrorString(err));
};

template <typename T1, typename T2>
void ScaleGraph(const T1* __restrict__  X, T1* __restrict__ Y, const T2 scale, const unsigned long long total, const int deriv = 0)
{
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (total + tpb - 1) / tpb;
    SG<<<bpg, tpb>>>(X, Y, scale, total, deriv);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) printf("ScaleGraph error: %s\n", cudaGetErrorString(err));

};

template <typename T1, typename T2>
void ScalePtr(T1* __restrict__ X, const T2* __restrict__ scale, const unsigned long long total, const int type = 0)
{
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (total + tpb - 1) / tpb;
    SP<<<bpg, tpb>>>(X, scale, total, type);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) printf("ScalePtr error: %s\n", cudaGetErrorString(err));
};

__global__ void TopKSampleKernel(const float* __restrict__ arr, int* __restrict__ out_idx, const int size, const int k, const float rand_val);

__global__ void ArgMax(const float* __restrict__ arr, int* __restrict__ X, const int size);

__global__ void identityKernel(float* __restrict__ input, const int B, const int C, const int R, const float scale = 1.f);
__global__ void identityRectKernel(float* __restrict__ input, const int B, const int C, const int H, const int W, const float scale = 1.f);

__global__ void clampKernel(const float* __restrict__ input, const float* __restrict__ grad, float* __restrict__ output, const float min, const float max, const unsigned long long total, const int deriv = 0);

__global__ void minKernel(const float* __restrict__ inp_A, const float* __restrict__ inp_B, float* __restrict__ mask, 
                          float* __restrict__ grad_A, float* __restrict__ grad_B, float* __restrict__ output, const unsigned long long size, const int deriv=0);

__global__ void maxKernel(const float* __restrict__ inp_A, const float* __restrict__ inp_B, float* __restrict__ mask, 
                          float* __restrict__ grad_A, float* __restrict__ grad_B, float* __restrict__ output, const unsigned long long size, const int deriv=0);

__global__ void argmaxKernel(const float* __restrict__ inp, float* __restrict__ out, const int last_dim, const unsigned long long size, const int increment = 0);


__global__ void getactionKernel(const float* __restrict__ input, const float* __restrict__ actions, float* __restrict__ output, const int action_dim, const unsigned long long total, const bool deriv = false);

__global__ void static_assign_values( const float* __restrict__ traj, const float* __restrict__ advantages, const float* __restrict__ returns, 
    const float* __restrict__ states, const int*   __restrict__ idx,  
    float* __restrict__ out_actions, float* __restrict__ out_logp, float* __restrict__ out_adv,
    float* __restrict__ out_ret, float* __restrict__ out_states,
    const int total, const int state_dim, const int mini_batch_offset);


__global__ void gather_trajectory(
    const float* __restrict__ rep_state, const float* __restrict__ rep_traj,
    const float* __restrict__ rep_advantages, const float* __restrict__ rep_returns,
    const int start, const int T, const int state_total,
    float* __restrict__ out_states, float* __restrict__ out_actions,
    float* __restrict__ out_log_probs_old, float* __restrict__ out_advantages,
    float* __restrict__ out_returns);


__global__ void dqn_gather_batch(const float* __restrict__ state_replay, const float* __restrict__ next_state_replay, const float* __restrict__ replay_traj,
    float* __restrict__ state, float* __restrict__ next_state, float* __restrict__ actions,
    const int* __restrict__ d_idx, const int state_total, const int B);

__global__ void dqn_targets(const float* __restrict__ q_next, const float* __restrict__ replay_traj, const int* __restrict__ d_idx,
    float* __restrict__ target, const int B, const int act_dim, const float gamma);

// MNIST STUFF

__global__ void scatter_images_kernel(const float* __restrict__ d_src, float* __restrict__ d_out, const int*   __restrict__ d_row_idx, int stride, int img_size);

__global__ void onehot_kernel(float* __restrict__ labels, const int* __restrict__ row_idx, const float* __restrict__ src,int batch, int stride);

__global__ void cl_scatter_kernel(const float* __restrict__ d_src, float* __restrict__ d_out, const int* __restrict__ d_src_rows, int stride, int img_size);

__global__ void cl_target(float* target, const int B, const int total);

__global__ void nceKernel(const float* __restrict__ X, float* __restrict__ Y, const int num_pos, const int num_neg, const int b);

__global__ void nceDerivKernel(const float* __restrict__ X, const float* __restrict__ grad, float* __restrict__ dX, const int num_pos, const int num_neg, const int b);


// regular ol matrix ops

__global__ void write_to_diagonal_kernel(const float* __restrict__ X, float* __restrict__ Y, const int B, const int C, const int H);

__global__ void only_diagonal_kernel(const float* __restrict__ X, float* __restrict__ Y, const int B, const int C, const int H);

__global__ void augmentedRowReduction(float* __restrict__ X, float* __restrict__ Y, const int B, const int C, const int H);

__global__ void diagonalKernel(const float* __restrict__ X, float* __restrict__ output, const int B, const int C, const int H);

__global__ void scalar_diagonal_sum(const float* __restrict__ A, float* __restrict__ output, const int B, const int C, const int H);

__global__ void scalar_diagonal_product(const float* __restrict__ A, float* __restrict__ output, const int B, const int C, const int H);

__global__ void upper_triangular_factorization(float* __restrict__ U, const int B, const int C, const int H, const int W);

__global__ void lu_factorization(float* __restrict__ L, float* __restrict__ U, const int B, const int C, const int H, const int W);

__global__ void lu_factorization_pivoted(float* __restrict__ L, float* __restrict__ U, int* __restrict__ piv, float* __restrict__ det_sign, const int B, const int C, const int H, const int W);

__global__ void tril_triu_combine_kernel(const float* __restrict__ Lt_dL, const float* __restrict__ dU_Ut, float* __restrict__ M, const int B, const int C, const int K);

__global__ void solveLX(const float* __restrict__ L, float* __restrict__ X, const int B, const int C, const int H, const int* __restrict__ piv = nullptr);

__global__ void permute_rows_add_kernel(const float* __restrict__ src, float* __restrict__ dst, const int* __restrict__ piv, const int B, const int C, const int H);

__global__ void solveUy(const float* __restrict__ U,const float* __restrict__ Y, float* __restrict__ X, const int B, const int C, const int H);

__global__ void schur_backward_kernel(const float* __restrict__ P, const float* __restrict__ D, const float* __restrict__ P_inv,
                                      const float* __restrict__ dP, const float* __restrict__ dD, const float* __restrict__ dP_inv,
                                      float* __restrict__ M_buf, float* __restrict__ G_buf,
                                      float* __restrict__ dX, const int B, const int C, const int H);

__global__ void gram_schmidt_rows(float* __restrict__ Q, float* __restrict__ R, const int B, const int C, const int H);

__global__ void gram_schmidt_cols(float* __restrict__ Q, float* __restrict__ R, const int B, const int C, const int H);

__global__ void frechet_preparation(const float* __restrict__ X, const float* __restrict__  dY, float* __restrict__ dX, const unsigned int B, const unsigned int C, const unsigned int H);

__global__ void collect_frechet(const float* __restrict__ dY, float* __restrict__ dX, const unsigned int B, const unsigned int C, const unsigned int H);

__global__ void GenerateGridKernel(float* __restrict__ grid_out, const int H, const int W);

__global__ void GridSampleBilinearForward(const float* __restrict__ input, const float* __restrict__ grid, float* __restrict__ output,
const int batch, const int channels, const int Hf, const int Wf, const int N, const bool align_corners);

__global__ void GridSampleBilinearBackward(const float* __restrict__ input, const float* __restrict__ grid,
const float* __restrict__ grad_output, float* __restrict__ grad_input, float* __restrict__ grad_grid, 
const int batch, const int channels, const int Hf, const int Wf, const int N, const bool align_corners);

