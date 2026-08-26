#include "kernels.h"

__device__ __forceinline__ float warpReduceSum(float val, int offset)
{
    for (int off = offset; off > 0; off >>= 1) 
        val += __shfl_down_sync(0xffffffff, val, off);
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem)
{
    const int lane   = threadIdx.x & 31;
    const int warpId = threadIdx.x >> 5;
    const int nWarps = (blockDim.x + 31) >> 5;

    val = warpReduceSum(val, 16);      

    if (lane == 0) smem[warpId] = val;
    __syncthreads();

    val = 0.0;
    if (threadIdx.x == 0)
        for (int w = 0; w < nWarps; ++w) val += smem[w];

    return val;                           
}

__device__ __forceinline__ float warpReduceProd(float val, int offset)
{
    for (int off = offset; off > 0; off >>= 1) 
        val *= __shfl_down_sync(0xffffffff, val, off);
    return val;
}

__device__ __forceinline__ float block_reduce_prod(float val, float* smem)
{
    const int lane   = threadIdx.x & 31;
    const int warpId = threadIdx.x >> 5;
    const int nWarps = (blockDim.x + 31) >> 5;

    val = warpReduceProd(val, 16);      

    if (lane == 0) smem[warpId] = val;
    __syncthreads();

    val = 1.0;
    if (threadIdx.x == 0) {for (int w = 0; w < nWarps; ++w) val *= smem[w];}
    return val;                           
}

__device__ double atomicAddDouble(double* __restrict__ address, double val)
{
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do 
    {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
            __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);

    return __longlong_as_double(old);
}

__device__ inline void atomicProd(float* __restrict__ addr, float value) {
    int* addr_as_int = (int*)addr;
    int old = *addr_as_int, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_as_int, assumed, __float_as_int(value * __int_as_float(assumed)));
    } while (assumed != old);
}

__device__ inline void atomicMaxFloat(float* __restrict__ addr, float value) {
    int* addr_as_int = (int*)addr;
    int old = *addr_as_int, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_as_int, assumed,
                        __float_as_int(fmaxf(value, __int_as_float(assumed))));
    } while (assumed != old);
}

__device__ inline void atomicMinFloat(float* __restrict__ addr, float value) {
    int* addr_as_int = (int*)addr;
    int old = *addr_as_int, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_as_int, assumed, __float_as_int(fminf(value, __int_as_float(assumed))));
    } while (assumed != old);
}

__device__ int ceil_div(const int a, const int b){return (a + b - 1) / b;}

__global__ void nth_row_kernel(const float* __restrict__ X, float* __restrict__ Y, const int which_row, const int b, const int c, const int h, const int w, const bool deriv)
{
    const unsigned long long idx = threadIdx.x  +  blockDim.x * blockIdx.x;
    if(idx  >= b * c * w) return;
    const unsigned long long b_idx = idx / (c * w);
    const unsigned long long c_idx = (idx / w) % c;
    const unsigned long long w_idx = (idx % w);
    const unsigned long long src = b_idx*c*h*w + c_idx*h*w + (which_row-1) * w + w_idx;
    if(deriv) Y[src] += X[idx];
    else Y[idx] = X[src];

}

__global__ void permute(const float* __restrict__ X, float* __restrict__ Y, const int d0, const int d1, const int d2, const int d3, const int i0, const int i1, const int i2, const int i3)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(idx >= d0*d1*d2*d3) return;
    
    int dims[4] = {d0, d1, d2, d3};
    int perm[4] = {i0, i1, i2, i3};
    int orig_coords[4];
    long long temp = idx;

    orig_coords[3] = temp % d3; temp /= d3;
    orig_coords[2] = temp % d2; temp /= d2;
    orig_coords[1] = temp % d1; temp /= d1;
    orig_coords[0] = temp;
    

    int new_coords[4];
    new_coords[0] = orig_coords[perm[0]];
    new_coords[1] = orig_coords[perm[1]];
    new_coords[2] = orig_coords[perm[2]];
    new_coords[3] = orig_coords[perm[3]];
    
    int new_dims[4] = {dims[perm[0]], dims[perm[1]], dims[perm[2]], dims[perm[3]]};

    long long out_idx = new_coords[0];
    out_idx = out_idx * new_dims[1] + new_coords[1];
    out_idx = out_idx * new_dims[2] + new_coords[2];
    out_idx = out_idx * new_dims[3] + new_coords[3];
    Y[out_idx] = X[idx];
}

__global__ void mulKernel(const float*  X, const float* Y, float* Z, const unsigned long long total_size, const bool deriv)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(idx >= total_size) return;
    if(deriv) Z[idx] += X[idx]*Y[idx];
    else Z[idx] = X[idx]*Y[idx];
}

__global__ void RotaryPositionalEncoding(const float* __restrict__ X, float* __restrict__ Y, const unsigned int batch, const unsigned int channel, const unsigned int height, const unsigned int width, const unsigned int offset, const bool deriv)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    const unsigned long long total = (unsigned long long)batch * channel * height * width;
    if(idx >= (total >> 1)) return;
    const unsigned int half_width = width >> 1;
    const unsigned long long half_out = (unsigned long long)height * half_width;
    const unsigned int b_idx = idx / (channel * half_out);
    const unsigned int c_idx = (idx / half_out) % channel;
    const unsigned int h_idx = (idx / half_width) % height;
    const unsigned int p_idx = idx % half_width;

    const unsigned long long row = ((unsigned long long)b_idx * channel + c_idx) * height + h_idx;
    const unsigned long long g0 = row * (unsigned long long)width + 2ull * p_idx;
    const unsigned long long g1  = g0 + 1ull;

    const float inv_freq = powf(10, -8.0 * (float)p_idx / (float)width);
    const float theta = (float)(h_idx + offset - 1) * inv_freq; // 1 based indexing for offset
    float s,c;
    sincosf(theta, &s, &c);
    const float x0 = X[g0], x1 = X[g1];
    if(!deriv)
    {
        Y[g0] = x0 * c - x1 * s;
        Y[g1] = x0 * s + x1 * c;
    }
    else
    {
        Y[g0] += x0 * c + x1 * s;
        Y[g1] += x1 * c - x0 * s;
    }

}

__global__ void PEncoding(float* __restrict__ X, const float* batched_t, const unsigned int batch, const unsigned int t_dim, const unsigned long long  total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total_size) return;

    const unsigned int b_idx = global_idx / t_dim;
    const unsigned int l_idx = global_idx % t_dim;

    const int half_dim = t_dim / 2;
    const int freq_idx = (l_idx < half_dim) ? l_idx : l_idx - half_dim;
    
    const float exponent = -(float)freq_idx * logf(10000.0) / (half_dim - 1);
    const float freq = expf(exponent);
    const float angle = (float)batched_t[b_idx] * freq;
    const float cos_angle = cosf(angle);
    const float sin_angle = sinf(angle);
    X[global_idx] = (l_idx < half_dim) ? cos_angle : sin_angle;
}

__global__ void MatPEncoding(const float* __restrict__ X, float* __restrict__ output, const int batch, const int row, const int col, const int total, const int start_idx)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total) return;
    
    const int pos_idx = (global_idx % (row * col)) / col  + (start_idx - 1);
    const int dim_idx = global_idx % col;
    const int i = dim_idx / 2;

    const float exponent = (2.0 * i) / col;
    const float freq = 1.0 / powf(10000.0, exponent);
    const float angle = (float)pos_idx * freq;
    const float cos_angle = cosf(angle);
    const float sin_angle = sinf(angle);
    output[global_idx] = X[global_idx] + ((dim_idx % 2 == 0) ? sin_angle : cos_angle);
}

__global__ void bmm(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, 
                    const int batch_size, const int m, const int n, const int p, const int backward, 
                    const int A, const int B, const int C, const float scale) 
{
    int batch_idx = blockIdx.z;
    if (batch_idx >= batch_size) return;
    
    int row = threadIdx.y + blockIdx.y * blockDim.y;
    int col = threadIdx.x + blockIdx.x * blockDim.x;
    
    __shared__ float s_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_B[BLOCK_SIZE][BLOCK_SIZE];
    
    float sum = 0.0f;
    
    int batch_offset_a = (A == 0)? 0 : batch_idx * m * n;
    int batch_offset_b = (B == 0)? 0 : batch_idx * n * p;
    int batch_offset_c = (C == 0)? 0 : batch_idx * m * p;
    
    for (int t = 0; t < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) {
        if (row < m && (t * BLOCK_SIZE + threadIdx.x) < n) 
            s_A[threadIdx.y][threadIdx.x] = a[batch_offset_a + (row * n) + t * BLOCK_SIZE + threadIdx.x];
        else
            s_A[threadIdx.y][threadIdx.x] = 0.0f;
        if (col < p && (t * BLOCK_SIZE + threadIdx.y) < n)
            s_B[threadIdx.y][threadIdx.x] = b[batch_offset_b + (t * BLOCK_SIZE + threadIdx.y) * p + col];
        else
            s_B[threadIdx.y][threadIdx.x] = 0.0f;
        
        __syncthreads();
        
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        }
        
        __syncthreads();
    }
    if(row < m && col < p)
    {
    if(backward == 0) c[batch_offset_c + row * p + col] = scale *sum;
    else  atomicAdd(&c[batch_offset_c + row * p + col], scale * sum);
    }

}

__global__ void bmmABT(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, const int batch_size, const int m, const int n, const int p, const int backward, const int A, const int B, const int C, const float scale) //has atomic 
{
    int batch_idx = blockIdx.z;
    if (batch_idx >= batch_size) return;
    
    int row = threadIdx.y + blockIdx.y * blockDim.y;
    int col = threadIdx.x + blockIdx.x * blockDim.x;
    
    __shared__ float s_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_B[BLOCK_SIZE][BLOCK_SIZE];
    
    float sum = 0.0f;
    
    // Calculate batch offsets for contiguous memory layout
    int batch_offset_a = (A == 0)? 0 : batch_idx * m * n;
    int batch_offset_b = (B == 0)? 0 : batch_idx * p * n;  // B^T is stored as p × n
    int batch_offset_c = (C == 0)? 0 : batch_idx * m * p;
    
    for (int t = 0; t < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) {
        if (row < m && (t * BLOCK_SIZE + threadIdx.x) < n)
            s_A[threadIdx.y][threadIdx.x] = a[batch_offset_a + row * n + t*BLOCK_SIZE + threadIdx.x];
        else
            s_A[threadIdx.y][threadIdx.x] = 0.0f;
        
        if (col < p && (t * BLOCK_SIZE + threadIdx.y) < n)
            s_B[threadIdx.y][threadIdx.x] = b[batch_offset_b + col * n + t*BLOCK_SIZE + threadIdx.y]; // B^T access
        else
            s_B[threadIdx.y][threadIdx.x] = 0.0f;
        
        __syncthreads();
        
        for (int k = 0; k < BLOCK_SIZE; ++k)
            sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        
        __syncthreads();
    }
    if(row < m && col < p)
    {
    if(backward ==0) c[batch_offset_c + row * p + col] = scale * sum;
    else  atomicAdd(&c[batch_offset_c + row * p + col], scale * sum);
    }

    
}

__global__ void bmmATB(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, 
                       const int batch_size, const int m, const int n, const int p, const int backward, 
                       const int A, const int B, const int C, const float scale) 
{
    int batch_idx = blockIdx.z;
    if (batch_idx >= batch_size) return;
    int row = threadIdx.y + blockIdx.y * blockDim.y; 
    int col = threadIdx.x + blockIdx.x * blockDim.x; 

    __shared__ float s_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_B[BLOCK_SIZE][BLOCK_SIZE]; 
    float sum = 0.0f;

    int batch_offset_a = (A==0)? 0: batch_idx*m*n; // A [m × n]
    int batch_offset_b = (B==0)? 0: batch_idx*m*p; // B [m × p]
    int batch_offset_c = (C==0)? 0: batch_idx*n*p; // C [n × p]
    
    for (int t = 0; t < (m + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) {
        
        int k_A = t * BLOCK_SIZE + threadIdx.x;
        if (k_A < m && row < n) { s_A[threadIdx.y][threadIdx.x] = a[batch_offset_a + k_A * n + row];} 
        else {s_A[threadIdx.y][threadIdx.x] = 0.0f;}
        
        int k_B = t * BLOCK_SIZE + threadIdx.y;
        if (k_B < m && col < p) {
            s_B[threadIdx.y][threadIdx.x] = b[batch_offset_b + k_B * p + col];
        } else {
            s_B[threadIdx.y][threadIdx.x] = 0.0f;
        }
        
        __syncthreads();
        
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        }
        
        __syncthreads();
    }
    if (row < n && col < p)
    {
    if (backward == 0) c[batch_offset_c + row * p + col] = scale * sum;
    else  atomicAdd(&c[batch_offset_c + row * p + col], scale * sum);
    }

}

__global__ void bmmT(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, 
                        const int batch_size, const int m, const int n, const int p, const int backward, 
                        const int A, const int B, const int C, const float scale)
{
    int batch_idx = blockIdx.z;
    if (batch_idx >= batch_size) return;

    int row = threadIdx.y + blockIdx.y * blockDim.y;  // C row → n
    int col = threadIdx.x + blockIdx.x * blockDim.x;  // C col → p

    __shared__ float s_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_B[BLOCK_SIZE][BLOCK_SIZE];

    float sum = 0.0f;

    int batch_offset_a = (A==0) ? 0 : batch_idx * m * n; // A [m×n]
    int batch_offset_b = (B==0) ? 0 : batch_idx * p * m; // B [p×m] (for Bᵀ)
    int batch_offset_c = (C==0) ? 0 : batch_idx * n * p; // C [n×p]

    for (int t = 0; t < (m + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) {

        int k_A = t * BLOCK_SIZE + threadIdx.x;
        if (k_A < m && row < n)
            s_A[threadIdx.y][threadIdx.x] = a[batch_offset_a + k_A * n + row];
        else
            s_A[threadIdx.y][threadIdx.x] = 0.0f;

        int k_B = t * BLOCK_SIZE + threadIdx.y;
        if (k_B < m && col < p)
            s_B[threadIdx.y][threadIdx.x] =
                b[batch_offset_b + col * m + k_B];
        else
            s_B[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int k = 0; k < BLOCK_SIZE; ++k)
            sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];

        __syncthreads();
    }

    if (row < n && col < p) {
        if (!backward) c[batch_offset_c + row * p + col] = scale * sum;
        else  atomicAdd(&c[batch_offset_c + row * p + col], scale * sum);
    }
}

__device__ __forceinline__ int batch_chan_offset(int flag, int batch_idx, int channel_idx, int num_channels, int inner_size)
{
    /*
    0 (bits 00) → [1 × 1 × …] broadcast both
    1 (bits 01) → [B × 1 × …] has batch, broadcast channel
    2 (bits 10) → [1 × C × …] broadcast batch, has channel
    3 (bits 11) → [B × C × …] has both
    */

    const int has_batch = flag & 1;
    const int has_chan  = (flag >> 1) & 1;
    const int chan_stride_in_batch = has_chan ? num_channels : 1;
    return (has_batch ? batch_idx * chan_stride_in_batch : 0) * inner_size
         + (has_chan  ? channel_idx                      : 0) * inner_size;
}

__global__ void bcmm(const float* __restrict__ a, const float* __restrict__ b,float* __restrict__ c, 
                    const  int batch_size, const int num_channels, const int m, const int n, const int p,
                    const int backward, const int A, const int B, const int C, const float scale)     // m x n * n x p 00 [1x1], 01 [Bx1], 10 [1xC], 11 [BxC]
{
    const int linear_idx = blockIdx.z;
    if (linear_idx >= batch_size * num_channels) return;
    const int batch_idx   = linear_idx / num_channels;
    const int channel_idx = linear_idx % num_channels;

    const int row = threadIdx.y + blockIdx.y * blockDim.y;
    const int col = threadIdx.x + blockIdx.x * blockDim.x;

    __shared__ float s_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_B[BLOCK_SIZE][BLOCK_SIZE];

    float sum = 0.0f;

    const int off_a = batch_chan_offset(A, batch_idx, channel_idx, num_channels, m * n);
    const int off_b = batch_chan_offset(B, batch_idx, channel_idx, num_channels, n * p);
    const int off_c = batch_chan_offset(C, batch_idx, channel_idx, num_channels, m * p);

    for (int t = 0; t < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) 
    {
        s_A[threadIdx.y][threadIdx.x] = (row < m && (t * BLOCK_SIZE + threadIdx.x) < n) ? a[off_a + row * n + (t * BLOCK_SIZE + threadIdx.x)] : 0.0f;
        s_B[threadIdx.y][threadIdx.x] = (col < p && (t * BLOCK_SIZE + threadIdx.y) < n) ? b[off_b + (t * BLOCK_SIZE + threadIdx.y) * p + col]: 0.0f;
        __syncthreads();

        for (int k = 0; k < BLOCK_SIZE; ++k) sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < p) 
    {
        if (backward == 0) c[off_c + row * p + col]  = scale * sum;
        else               atomicAdd(&c[off_c + row * p + col], scale * sum);
    }
}

__global__ void bcmmABT(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
                       const int batch_size, const int num_channels, const int m, const int n, const int p,
                       const int backward, const int A, const int B, const int C, const float scale)   // m x n * p x n 00 [1x1], 01 [Bx1], 10 [1xC], 11 [BxC]
{
    const int linear_idx = blockIdx.z;
    if (linear_idx >= batch_size * num_channels) return;
    const int batch_idx   = linear_idx / num_channels;
    const int channel_idx = linear_idx % num_channels;

    const int row = threadIdx.y + blockIdx.y * blockDim.y;
    const int col = threadIdx.x + blockIdx.x * blockDim.x;

    __shared__ float s_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_B[BLOCK_SIZE][BLOCK_SIZE];

    float sum = 0.0f;

    const int off_a = batch_chan_offset(A, batch_idx, channel_idx, num_channels, m * n);
    const int off_b = batch_chan_offset(B, batch_idx, channel_idx, num_channels, p * n);
    const int off_c = batch_chan_offset(C, batch_idx, channel_idx, num_channels, m * p);
    for (int t = 0; t < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) 
    {
        s_A[threadIdx.y][threadIdx.x] = (row < m && (t * BLOCK_SIZE + threadIdx.x) < n) ? a[off_a + row * n + (t * BLOCK_SIZE + threadIdx.x)] : 0.0f;
        s_B[threadIdx.y][threadIdx.x] = (col < p && (t * BLOCK_SIZE + threadIdx.y) < n) ? b[off_b + col * n + (t * BLOCK_SIZE + threadIdx.y)] : 0.0f;
        __syncthreads();
        for (int k = 0; k < BLOCK_SIZE; ++k)
            sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < p) 
    {
        if (backward == 0) c[off_c + row * p + col]  = scale * sum;
        else               atomicAdd(&c[off_c + row * p + col], scale * sum);
    }
}

__global__ void bcmmATB(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
                       const int batch_size, const int num_channels, const int m, const int n, const int p,
                       const int backward, const int A, const int B, const int C, const float scale)   // n x m * n x p 00 [1x1], 01 [Bx1], 10 [1xC], 11 [BxC]
{
    const int linear_idx = blockIdx.z;
    if (linear_idx >= batch_size * num_channels) return;

    const int batch_idx   = linear_idx / num_channels;
    const int channel_idx = linear_idx % num_channels;

    const int row = threadIdx.y + blockIdx.y * blockDim.y;
    const int col = threadIdx.x + blockIdx.x * blockDim.x;  

    __shared__ float s_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_B[BLOCK_SIZE][BLOCK_SIZE];

    float sum = 0.0f;

    const int off_a = batch_chan_offset(A, batch_idx, channel_idx, num_channels, n * m);
    const int off_b = batch_chan_offset(B, batch_idx, channel_idx, num_channels, n * p);
    const int off_c = batch_chan_offset(C, batch_idx, channel_idx, num_channels, m * p);

    for (int t = 0; t < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) 
    {

        s_A[threadIdx.y][threadIdx.x] = (t * BLOCK_SIZE + threadIdx.x < n && row < m) ? a[off_a + (t * BLOCK_SIZE + threadIdx.x) * m + row] : 0.0f;
        s_B[threadIdx.y][threadIdx.x] = (t * BLOCK_SIZE + threadIdx.y < n && col < p) ? b[off_b + (t * BLOCK_SIZE + threadIdx.y) * p + col] : 0.0f;
        
        __syncthreads();
        for (int k = 0; k < BLOCK_SIZE; ++k) sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < p) 
    {
        if (backward == 0) c[off_c + row * p + col]  = scale * sum;
        else               atomicAdd(&c[off_c + row * p + col], scale * sum);
    }
}

__global__ void bcmmT(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
                        const int batch_size, const int num_channels, const int m, const int n, const int p,
                        const int backward,   const int A, const int B, const int C, const float scale) // n x m * p x n 00 [1x1], 01 [Bx1], 10 [1xC], 11 [BxC]
{
    const int linear_idx = blockIdx.z;
    if (linear_idx >= batch_size * num_channels) return;
    const int batch_idx   = linear_idx / num_channels;
    const int channel_idx = linear_idx % num_channels;

    const int row = threadIdx.y + blockIdx.y * blockDim.y;  
    const int col = threadIdx.x + blockIdx.x * blockDim.x; 

    __shared__ float s_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_B[BLOCK_SIZE][BLOCK_SIZE];

    float sum = 0.0f;

    const int off_a = batch_chan_offset(A, batch_idx, channel_idx, num_channels, n * m);
    const int off_b = batch_chan_offset(B, batch_idx, channel_idx, num_channels, p * n);
    const int off_c = batch_chan_offset(C, batch_idx, channel_idx, num_channels, m * p);

    for (int t = 0; t < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) 
    {
        s_A[threadIdx.y][threadIdx.x] = ((t * BLOCK_SIZE + threadIdx.x) < n && row < m) ? a[off_a + (t * BLOCK_SIZE + threadIdx.x) * m + row] : 0.0f;
        s_B[threadIdx.y][threadIdx.x] = ((t * BLOCK_SIZE + threadIdx.y) < n && col < p) ? b[off_b + col * n + (t * BLOCK_SIZE + threadIdx.y)] : 0.0f;

        __syncthreads();
        for (int k = 0; k < BLOCK_SIZE; ++k)
            sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < p) 
    {
        if (!backward) c[off_c + row * p + col]  = scale * sum;
        else           atomicAdd(&c[off_c + row * p + col], scale * sum);
    }
}

__global__ void LayerMean(const float* __restrict__ data, float* __restrict__ mean,
                          const int batch, const int channels, const int row, const int col, const bool scale)
{
    __shared__ float smem[THREADSPERBLOCK];

    const int batch_idx  = blockIdx.x;         
    const int out_size   = row * col;
    const int group_size = channels * out_size;  
    const int tid        = threadIdx.x;

    float sum = 0.0;
    for (int i = tid; i < group_size; i += blockDim.x)
    {
        const int channel_idx = i / out_size;
        const int spatial     = i % out_size;
        sum += data[batch_idx * channels * out_size + channel_idx * out_size + spatial];
    }

    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0)
    {
        if(scale == true) mean[batch_idx] = smem[0] / group_size;
        else mean[batch_idx] = smem[0];
    } 
}

__global__ void BatchMean(const float* __restrict__ data, float* __restrict__ mean, 
                          const int batch, const int channels, const int row, const int col, const bool scale)
{
    __shared__ float smem[THREADSPERBLOCK];

    const int channel_idx = blockIdx.x;           // one block per channel
    const int out_size    = row * col;
    const int group_size  = batch * out_size;     // elements this block reduces over
    const int tid         = threadIdx.x;

    float sum = 0.0;
    for (int i = tid; i < group_size; i += blockDim.x)
    {
        const int batch_idx = i / out_size;
        const int spatial   = i % out_size;
        sum += data[batch_idx * channels * out_size + channel_idx * out_size + spatial];
    }

    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0)
    {
        if(scale == true) mean[channel_idx] = smem[0] / group_size;
        else mean[channel_idx] = smem[0];
    } 
}

__global__ void GroupMean(const float* __restrict__ data, float* __restrict__ mean, const int batch, 
                          const int channels, const int groups, const int row, const int col, const bool scale)
{
    __shared__ float smem[THREADSPERBLOCK];

    const int group_size = (channels / groups) * row * col;  
    const int batch_idx  = blockIdx.x / groups;
    const int group_idx  = blockIdx.x % groups;
    const int ch_start   = group_idx * (channels / groups);
    const int tid        = threadIdx.x;
    float sum = 0.0;
    for (int i = tid; i < group_size; i += blockDim.x)
    {
        const int local_ch  = i / (row * col);
        const int spatial   = i % (row * col);
        const int ch        = ch_start + local_ch;
        sum += data[(batch_idx * channels + ch) * (row * col) + spatial];
    }

    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0) 
    {
        if(scale == true) mean[blockIdx.x] = smem[0] / group_size;
        else mean[blockIdx.x] = smem[0];
    } 
}

__global__ void InstanceMean(const float* __restrict__ data, float* __restrict__ mean,
                             const int batch,const int channels,const int row, const int col, const bool scale)
{
    __shared__ float smem[THREADSPERBLOCK];

    const int out_idx  = blockIdx.x;             
    const int out_size = row * col;
    const int tid      = threadIdx.x;

    float sum = 0.0;
    for (int i = tid; i < out_size; i += blockDim.x)
        sum += data[out_idx * out_size + i];

    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0)
    {
        if(scale == true) mean[out_idx] = smem[0] / out_size;
        else mean[out_idx] = smem[0];
    } 
}

__global__ void VectorMean(const float* __restrict__ data, float* __restrict__ mean,
                            const int batch, const int channels, const int row, const int col, const bool scale)
{
    const int vec_idx = blockIdx.x;     
    const int lane    = threadIdx.x;   
    const int base    = vec_idx * col;
    float sum = 0.0f;
    for (int i = lane; i < col; i += 32) sum += data[base + i];
    sum = warpReduceSum(sum);
    if (lane == 0) mean[vec_idx] = scale ? sum / col : sum;
}

__global__ void LayerStd(const float* __restrict__ data, const float* __restrict__ mean, float* __restrict__ std,
                         const int batch, const int channels, const int row, const int col)
{
    __shared__ float smem[THREADSPERBLOCK];

    const int batch_idx  = blockIdx.x;
    const int out_size   = row * col;
    const int group_size = channels * out_size;
    const int tid        = threadIdx.x;
    const float mu      = mean[batch_idx];

    float sum = 0.0;
    for (int i = tid; i < group_size; i += blockDim.x)
    {
        const int channel_idx = i / out_size;
        const int spatial     = i % out_size;
        const float diff     = data[batch_idx * channels * out_size + channel_idx * out_size + spatial] - mu;
        sum += diff * diff;
    }

    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0) std[batch_idx] = smem[0];
}

__global__ void BatchStd(const float* __restrict__ data, const float* __restrict__ mean, float* __restrict__ std,
                         const int batch, const int channels, const int row, const int col)
{
    __shared__ float smem[THREADSPERBLOCK];

    const int channel_idx = blockIdx.x;
    const int out_size    = row * col;
    const int group_size  = batch * out_size;
    const int tid         = threadIdx.x;
    const float mu       = mean[channel_idx];

    float sum = 0.0;
    for (int i = tid; i < group_size; i += blockDim.x)
    {
        const int batch_idx = i / out_size;
        const int spatial   = i % out_size;
        const float diff   = data[batch_idx * channels * out_size + channel_idx * out_size + spatial] - mu;
        sum += diff * diff;
    }

    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0) std[channel_idx] = smem[0];
}

__global__ void GroupStd(const float* __restrict__ data, const float* __restrict__ mean, float* __restrict__ var,
                         const int batch, const int channels, const int groups, const int row, const int col)
{
    __shared__ float smem[THREADSPERBLOCK];

    const int group_size = (channels / groups) * row * col;
    const int batch_idx  = blockIdx.x / groups;
    const int group_idx  = blockIdx.x % groups;
    const int ch_start   = group_idx * (channels / groups);
    const int tid        = threadIdx.x;
    const float mu      = mean[blockIdx.x];

    float sum = 0.0;
    for (int i = tid; i < group_size; i += blockDim.x)
    {
        const int local_ch = i / (row * col);
        const int spatial  = i % (row * col);
        const int ch       = ch_start + local_ch;
        const float diff  = data[(batch_idx * channels + ch) * (row * col) + spatial] - mu;
        sum += diff * diff;
    }

    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0) var[blockIdx.x] = smem[0]; 
}

__global__ void InstanceStd(const float* __restrict__ data, const float* __restrict__ mean, float* __restrict__ std,
                            const int batch, const int channels, const int row, const int col)
{
    __shared__ float smem[THREADSPERBLOCK];

    const int out_idx  = blockIdx.x;
    const int out_size = row * col;
    const int tid      = threadIdx.x;
    const float mu    = mean[out_idx];

    float sum = 0.0;
    for (int i = tid; i < out_size; i += blockDim.x)
    {
        const float diff = data[out_idx * out_size + i] - mu;
        sum += diff * diff;
    }

    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0) std[out_idx] = smem[0];
}

__global__ void VectorStd(const float* __restrict__ data, const float* __restrict__ mean, float* __restrict__ std,
                           const int batch, const int channels, const int row, const int col)
{
    const int vec_idx = blockIdx.x;
    const int lane     = threadIdx.x;
    const int base      = vec_idx * col;
    const float mu       = mean[vec_idx];

    float sum = 0.0f;
    for (int i = lane; i < col; i += 32)
    {
        const float diff = data[base + i] - mu;
        sum += diff * diff;
    }
    sum = warpReduceSum(sum);
    if (lane == 0) std[vec_idx] = sum;  
}

__global__ void LNorm(float* __restrict__ data, const float* __restrict__ mean, const float*  __restrict__ std,
                      const int batch,const int channels, const int row,const int col,const float gamma,
                      const float beta,const float epsilon) //γ*((x-μ)/sqrtf(σ^2+ε))+β;
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >=batch*channels*row*col) return;
    const int out_size = row*col;
    const int batch_idx   = (global_idx / (channels*out_size));
    data[global_idx] = gamma*((data[global_idx]-mean[batch_idx])*rsqrtf((1.0f/(channels*out_size))*std[batch_idx] + epsilon)) + beta;

}

__global__ void BNorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__ std,
                      const int batch, const int channels, const int row, const int col, const float gamma,
                      const float beta, const float epsilon) //γ*((x-μ)/sqrtf(σ^2+ε))+β;
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >=batch*channels*row*col) return;
    const int out_size  = row*col;
    const int channel_idx = (global_idx / out_size) % channels;
    data[global_idx] = gamma*((data[global_idx]-mean[channel_idx])*rsqrtf((1.0f/(batch*out_size))*std[channel_idx] + epsilon))+beta;
    
}

__global__ void GNorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__ var,
                      const int batch, const int channels, const int groups, const int row, const int col,
                      const float gamma, const float beta, const float epsilon)  //γ*((x-μ)/sqrtf(σ^2+ε))+β;
{
    const unsigned long long global_idx = threadIdx.x + (unsigned long long)blockDim.x * blockIdx.x;
    if (global_idx >= (unsigned long long)batch * channels * row * col) return;

    const int out_size    = row * col;
    const int depth       = channels / groups;
    const int batch_idx   = (int)(global_idx / (channels * out_size));
    const int channel_idx = (int)(global_idx / out_size) % channels;
    const int group_idx   = channel_idx / depth;
    const int g           = batch_idx * groups + group_idx;
    const float inv_N = 1.0f / (float)(depth * out_size);
    const float mu    = (float)mean[g];
    data[global_idx] = gamma * (data[global_idx] - mu)*rsqrt((float)var[g] * inv_N + epsilon) + beta;
}

__global__ void INorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__  std,
                      const int batch, const int channels, const int row, const int col, const float gamma, 
                      const float beta, const float epsilon) //γ*((x-μ)/sqrtf(σ^2+ε))+β;
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >=batch*channels*row*col) return;
    const int out_size = row*col;
    const int batch_idx   = (global_idx / (channels*out_size));
    const int channel_idx = (global_idx / out_size) % channels;
    data[global_idx] = gamma*((data[global_idx] - mean[batch_idx*channels+channel_idx])* rsqrtf((1.0f/out_size)*std[batch_idx*channels+channel_idx] + epsilon)) + beta;
}

__global__ void VNorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__ std,
                       const int batch, const int channels, const int row, const int col,
                       const float gamma, const float beta, const float epsilon)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * row * col;
    if (global_idx >= total) return;
    const int vec_idx = global_idx / col;
    data[global_idx] = gamma * ((data[global_idx] - mean[vec_idx]) * rsqrtf((1.0f / col) * std[vec_idx] + epsilon)) + beta;
}


__global__ void LayerBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, 
                              const float* __restrict__ ggamma, const float* __restrict__ ggammanode, const float* __restrict__ variance, 
                              const float gamma, const float epsilon, const int batch, const int channels, const int row, const int col)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >=batch*channels*row*col) return;
    const int out_size = row*col;
    const int batch_idx = global_idx / (channels * out_size);
    const int N = channels * out_size; 
    
    const float std_inv = rsqrtf(variance[batch_idx] / N + epsilon);
    igrad[global_idx] += std_inv * (gamma * ngrad[global_idx]-(ggamma[batch_idx]/N) - node[global_idx] * (ggammanode[batch_idx] / N));

}

__global__ void BatchBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, 
                              const float* __restrict__ ggamma, const float* __restrict__ ggammanode, const float* __restrict__ variance, 
                              const float gamma, const float epsilon, const int batch, const int channels, const int row, const int col)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >=batch*channels*row*col) return;
    const int out_size  = row*col;
    const int channel_idx = (global_idx / out_size) % channels;
    const int N = batch * out_size; 
    const float std_inv = rsqrtf(variance[channel_idx]/ N + epsilon);
    igrad[global_idx] += std_inv * (gamma * ngrad[global_idx] - (ggamma[channel_idx] / N) - node[global_idx] * (ggammanode[channel_idx] / N));
}

__global__ void GroupBackward(float*__restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, const float* __restrict__ ggamma,const float* __restrict__ ggammanode, 
                              const float* __restrict__ variance, const float gamma, const float epsilon, const int batch, 
                              const int channels, const int groups, const int row, const int col)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= batch*channels*row*col) return;
    const int out_size = row*col;
    const int batch_idx   = (global_idx / (channels*out_size));
    const int channel_idx = (global_idx / out_size) % channels;
    const int group_idx   = channel_idx / (channels / groups);
    const int depth = channels / groups;
    const int N = depth * out_size;  
    const int variance_idx = batch_idx * groups + group_idx;
    const float std_inv = rsqrtf(variance[variance_idx] / N + epsilon);
    
    igrad[global_idx] += std_inv * (gamma * ngrad[global_idx] - (ggamma[variance_idx] / N)
                         - node[global_idx] * (ggammanode[variance_idx] / N));


}

__global__ void InstanceBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, const float* __restrict__ ggamma,const float* __restrict__ ggammanode, 
                              const float* __restrict__ variance, const float gamma, const float epsilon, const int batch, 
                              const int channels, const int row, const int col)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >=batch*channels*row*col) return;
    const int out_size = row*col;
    const int batch_idx   = (global_idx / (channels*out_size));
    const int channel_idx = (global_idx / out_size) % channels;
    const int N = out_size; 
    const int variance_idx = batch_idx * channels + channel_idx;
    const float std_inv = rsqrtf(variance[variance_idx] / N + epsilon); // 1/sqrt
    
    igrad[global_idx] += std_inv * (gamma * ngrad[global_idx] - (ggamma[variance_idx] / N)
                         - node[global_idx] * (ggammanode[variance_idx] / N));

}

__global__ void VectorBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad,
                                const float* __restrict__ ggamma, const float* __restrict__ ggammanode, const float* __restrict__ variance,
                                const float gamma, const float epsilon, const int batch, const int channels, const int row, const int col)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * row * col;
    if (global_idx >= total) return;

    const int vec_idx = global_idx / col;
    const int N = col;

    const float std_inv = rsqrtf(variance[vec_idx] / N + epsilon);
    igrad[global_idx] += std_inv * (gamma * ngrad[global_idx] - (ggamma[vec_idx] / N) - node[global_idx] * (ggammanode[vec_idx] / N));
}


__global__ void LayerMeanGrad(const float* __restrict__ ngrad, float* __restrict__ igrad, const int batch, const int channels, const int row, const int col)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >=batch*row*col) return;
    const int out_size = row*col;
    const int N = channels * out_size; 
    const int batch_idx = global_idx / N;
    igrad[global_idx] += ngrad[batch_idx] / N;
}

__global__ void BatchMeanGrad(const float* __restrict__ ngrad, float* __restrict__ igrad, const int batch, const int channels, const int row, const int col)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >=batch*channels*row*col) return;
    const int out_size = row*col;
    const int N = batch * out_size; 
    const int channel_idx = (global_idx / out_size) % channels;
    igrad[global_idx] += ngrad[channel_idx] / N;
}


__global__ void dropoutKernel(const float* __restrict__ data, float* __restrict__ mask, float* __restrict__ output, const unsigned long long size, const float p, const uint64_t seed, const int deriv)
{
    const unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= size) return;
    if(deriv == 0)
    {
        curandStatePhilox4_32_10_t state;
        curand_init(seed, idx, 0, &state);
        float val = curand_uniform(&state);
        mask[idx] = (val > p) ? 1.0f : 0.0f;
        output[idx] = data[idx] * mask[idx] * (1.0f / (1.0f - p));
    }

    else  output[idx] += data[idx] * mask[idx] * (1.0f / (1.0f - p));
}

__global__ void Standard_Weights(float* __restrict__ w, const unsigned long long size, const float scale, const uint64_t seed){
    const unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= size) return;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, idx, 0, &state);
    float val = curand_uniform(&state);
    w[idx] = (val * 2.0f - 1.0f) * scale; // unif(-1/scale , 1/scale);
}

__global__ void PadOutput(const float* __restrict__ input, float* __restrict__ output, const int batch, const int channels, 
                          const int inH, const int inW, const int outH, const int outW, const int padTop, const int padLeft)
{
    const unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch * (unsigned long long)channels *(unsigned long long)outH * (unsigned long long)outW;
    if(idx >= total) return;

    const int w = idx % outW;
    const int h = (idx / outW) % outH;
    const int c = (idx / (outW * outH)) % channels;
    const int b = idx / (outW * outH * channels);
    const int in_h = h - padTop;
    const int in_w = w - padLeft;
    if (in_h >= 0 && in_h < inH && in_w >= 0 && in_w < inW) 
    {
        int in_idx = ((b * channels + c) * inH + in_h) * inW + in_w;
        output[idx] += input[in_idx];
    }
    return;
        

}

__global__ void CV2D(const float* __restrict__ X, const float* __restrict__ K, const float* __restrict__ bias, float* __restrict__ Y, 
                     const int N, const int Cout, const int Cin, const int H, const int W, const int KH, const int KW, const int pad, const int stride)
{
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    int n_cout = blockIdx.z * blockDim.z + threadIdx.z;

    int n = n_cout / Cout;
    int cout = n_cout % Cout;

    if (n >= N) return;

    int OH = (2 * pad + H - KH) / stride + 1;
    int OW = (2 * pad + W - KW) / stride + 1;

    if (out_x >= OW || out_y >= OH) return;

    float sum = 0.0f;

    for (int cin = 0; cin < Cin; ++cin)
    for (int kh = 0; kh < KH; ++kh)
    for (int kw = 0; kw < KW; ++kw) {
        int in_y = out_y * stride - pad + kh;
        int in_x = out_x * stride - pad + kw;
        
        if (in_y >= 0 && in_y < H && in_x >= 0 && in_x < W) {
            long long x_id = ((unsigned long long)n * Cin + cin) * (H * W) + in_y * W + in_x;
            long long k_id = ((unsigned long long)cout * Cin + cin) * (KH * KW) + kh * KW + kw;
            sum += X[x_id] * K[k_id];
        }
    }

    long long y_id = ((unsigned long long)n * Cout + cout) * (OH * OW) + out_y * OW + out_x;
    Y[y_id] = (bias != nullptr) ? sum + bias[cout] : sum;
}

__global__ void GV2D(const float* __restrict__ X, const float* __restrict__ dZ, float* __restrict__ dK, const int batch, 
                     const int out,const int in,const int a,const int b,const int c,const int d,const int pad,const int stride) // Assignment gradient kernel
{
    int cout = blockIdx.x * blockDim.x + threadIdx.x;
    int cin  = blockIdx.y * blockDim.y + threadIdx.y;
    int kpos = blockIdx.z * blockDim.z + threadIdx.z;
    int kh = kpos / d;
    int kw = kpos % d;
    if (cout >= out || cin >= in || kh >= c || kw >= d) return;

    float sum = 0.0f;

    int OH =  (2 * pad + a - c) / stride + 1;                   
    int OW =  (2 * pad + b - d) / stride + 1;

    for (int n = 0; n < batch; ++n)
    for (int oy = 0; oy < OH; ++oy)
    for (int ox = 0; ox < OW; ++ox) 
    {
        int in_y = oy * stride - pad + kh;
        int in_x = ox * stride - pad + kw;
        if (in_y < 0 || in_y >= a || in_x < 0 || in_x >= b) continue;

        long long x_id = ((unsigned long long)n * in + cin) * (a * b) + in_y * b + in_x;
        long long g_id = ((unsigned long long)n * out + cout) * (OH * OW) + oy * OW + ox;
        sum += X[x_id] * dZ[g_id];
    }

    long long k_id = ((unsigned long long)cout * in + cin) * (c * d)+ kh * d + kw;
    dK[k_id] = sum;
}

__global__ void CV2D_GradInput(const float* __restrict__ dY,const float* __restrict__ K, float* __restrict__ dX,
                               const int batch, const int out, const int inp, const int a, const int b,const int c,
                               const int d, const int outR, const int outC, const int pad,  const int stride)
{
    int iw = blockIdx.x * blockDim.x + threadIdx.x;
    int ih = blockIdx.y * blockDim.y + threadIdx.y;
    int z  = blockIdx.z * blockDim.z + threadIdx.z;

    if (iw >= b || ih >= a || z >= batch * inp) return;

    const int n  = z / inp;
    const int ic = z % inp;

    float sum = 0.0f;

    for (int oc = 0; oc < out; oc++) {
        for (int kh = 0; kh < c; kh++) {
            int num_r = ih + pad - kh;
            if (num_r < 0 || num_r % stride != 0) continue;
            int oy = num_r / stride;
            if (oy >= outR) continue;

            for (int kw = 0; kw < d; kw++) {
                int num_c = iw + pad - kw;
                if (num_c < 0 || num_c % stride != 0) continue;
                int ox = num_c / stride;
                if (ox >= outC) continue;

                int dy_idx = ((n * out + oc) * outR + oy) * outC + ox;
                int k_idx  = ((oc * inp + ic) * c + kh) * d + kw;
                sum += dY[dy_idx] * K[k_idx];
            }
        }
    }

    dX[((n * inp + ic) * a + ih) * b + iw] += sum;
}

__global__ void CVT2D(const float* __restrict__ input, const float* __restrict__ weights, const float* __restrict__ bias, 
                      float* __restrict__ output, const int batch, const int out_channels,  const int inp_channels,  
                      const int inp_h, const int inp_w, const int kernel_h, const int kernel_w, const int pad, const int stride)
{
    const int out_h = (inp_h - 1) * stride - 2 * pad + kernel_h;
    const int out_w = (inp_w - 1) * stride - 2 * pad + kernel_w;
    
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (col >= out_w || row >= out_h || z >= batch * out_channels) return;
    
    int b = z / out_channels;
    int oc = z % out_channels;
    
    float sum = 0.0f;
    
    for (int ic = 0; ic < inp_channels; ic++) {
    for (int kh = 0; kh < kernel_h; kh++) {
    for (int kw = 0; kw < kernel_w; kw++) {
        int in_row = (row + pad - kh);
        int in_col = (col + pad - kw);
        if (in_row % stride == 0 && in_col % stride == 0) 
        {
            in_row /= stride;
            in_col /= stride;
                    
            if (in_row >= 0 && in_row < inp_h && in_col >= 0 && in_col < inp_w) {
                        int inp_idx = ((b * inp_channels + ic) * inp_h + in_row) * inp_w + in_col;
                        int weight_idx = ((oc * inp_channels + ic) * kernel_h + kh) * kernel_w + kw;
                        sum += input[inp_idx] * weights[weight_idx];
                    }
                }
            }
        }
    }
    
    if (bias != nullptr) {
        sum += bias[oc];
    }
    
    int out_idx = ((b * out_channels + oc) * out_h + row) * out_w + col;
    output[out_idx] = sum;
}

__global__ void GVT2D(const float* __restrict__ input,const float* __restrict__ grad_output,float* __restrict__ grad_weights,
                      const int batch, const int out_channels, const int inp_channels,const int inp_h, const int inp_w,
                      const int kernel_h, const int kernel_w,const int pad, const int stride)
{
    const int out_h = (inp_h - 1) * stride - 2 * pad + kernel_h;
    const int out_w = (inp_w - 1) * stride - 2 * pad + kernel_w;
    const int oc  = blockIdx.x;
    const int tid = threadIdx.x;
    const int inner = inp_channels * kernel_h * kernel_w;
    const int spatial = batch * inp_h * inp_w;

    for (int w = tid; w < inner; w += blockDim.x)
    {
        const int ic = w / (kernel_h * kernel_w);
        const int kh = (w % (kernel_h * kernel_w)) / kernel_w;
        const int kw = w % kernel_w;

        float sum = 0.0f;

        for (int i = 0; i < spatial; i++)
        {
            const int b      = i / (inp_h * inp_w);
            const int in_row = (i % (inp_h * inp_w)) / inp_w;
            const int in_col = i % inp_w;

            const int out_row = in_row * stride - pad + kh;
            const int out_col = in_col * stride - pad + kw;

            if (out_row >= 0 && out_row < out_h && out_col >= 0 && out_col < out_w)
            {
                const int inp_idx  = ((b * inp_channels + ic) * inp_h + in_row) * inp_w + in_col;
                const int grad_idx = ((b * out_channels + oc) * out_h + out_row) * out_w + out_col;
                sum += input[inp_idx] * grad_output[grad_idx];
            }
        }

        const int weight_idx = ((oc * inp_channels + ic) * kernel_h + kh) * kernel_w + kw;
        grad_weights[weight_idx] = sum;
    }
}

__global__ void CVT2D_GradInput(const float* __restrict__ grad_output, const float* __restrict__ weights, float* __restrict__ grad_input, 
                                const int batch, const  int out_channels, const int inp_channels, const int inp_h, const int inp_w, 
                                const int kernel_h, const int kernel_w, const int pad, const int stride)
{
    const int out_h = (inp_h - 1) * stride - 2 * pad + kernel_h;
    const int out_w = (inp_w - 1) * stride - 2 * pad + kernel_w;
    
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (col >= inp_w || row >= inp_h || z >= batch * inp_channels) return;
    
    int b = z / inp_channels;
    int ic = z % inp_channels;
    
    float sum = 0.0f;
    for (int oc = 0; oc < out_channels; oc++) {
        for (int kh = 0; kh < kernel_h; kh++) {
            for (int kw = 0; kw < kernel_w; kw++) {
                int out_row = row * stride - pad + kh;
                int out_col = col * stride - pad + kw;
                
                if (out_row >= 0 && out_row < out_h && out_col >= 0 && out_col < out_w) {
                    int grad_idx = ((b * out_channels + oc) * out_h + out_row) * out_w + out_col;
                    int weight_idx = ((oc * inp_channels + ic) * kernel_h + kh) * kernel_w + kw;
                    sum += grad_output[grad_idx] * weights[weight_idx];
                }
            }
        }
    }
    
    int inp_idx = ((b * inp_channels + ic) * inp_h + row) * inp_w + col;
    grad_input[inp_idx] = sum;
}

__global__ void ReLU(const float* __restrict__ input, float* __restrict__ output, const int total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(global_idx >= total_size){return;}
    const float val  = input[global_idx];
    if(val < 0){output[global_idx] = 0.0f;}
    else{output[global_idx] = val;}
} 

__global__ void deriv_ReLU(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const int total_size)
{
    const unsigned long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= total_size) return;
    float mask = (input[idx] > 0.0f) ? 1.0f : 0.0f;
    grad_out[idx] += grad_in[idx] * mask;
}

__global__ void LeakyReLU(const float* __restrict__ input, float* __restrict__ output, const int total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(global_idx >= total_size){return;}
    const float val  = input[global_idx];
    if(val < 0){output[global_idx] = 0.01f* input[global_idx];}
    else{output[global_idx] = val;}
} 

__global__ void deriv_LeakyReLU(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const int total_size)
{
    const unsigned long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= total_size) return;
    float mask = (input[idx] < 0.0f) ? 0.01f : 1.0f;
    grad_out[idx] += grad_in[idx] * mask;
}

__global__ void SiLU(const float* __restrict__ input, float* __restrict__ output, const int total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(global_idx >= total_size){return;}
    const float val  = input[global_idx];
    output[global_idx] = val *(1.0f / (1.0f + expf(-val)));
} 

__global__ void deriv_SiLU(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const int total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_idx >= total_size) return;
    const float val = input[global_idx];
    const float exp = expf(val);
    const float negexp = 1.0f / exp;
    const float sigma = 1.0f / (1.0f + negexp);
    const float deriv = sigma + (val / (exp + negexp + 2.0f)); 
    grad_out[global_idx] += grad_in[global_idx] * deriv;
}

__global__ void TaNH(const float* __restrict__ input, float* __restrict__ output, const int total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_idx >= total_size) return;
    output[global_idx] = tanhf(input[global_idx]);
}

__global__ void deriv_TaNH(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const int total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_idx >= total_size) return;
    const float exp2 = expf(2.0f * input[global_idx]);
    const float negexp2 = 1.0f / exp2;
    const float deriv = 4.0f / (exp2 + negexp2 + 2.0f); 
    grad_out[global_idx] += grad_in[global_idx] * deriv;

}

__global__ void GeLU(const float* __restrict__ input, float* __restrict__ output, const int total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_idx >= total_size) return;
    const float x = input[global_idx];
    const float val = sqrtf(2.0f / PI) * (x + 0.044715f * x * x * x);
    const float tanh_val = tanhf(val);
    output[global_idx] = 0.5f * x * (1.0f + tanh_val);

}

__global__ void deriv_GeLU(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const int total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_idx >= total_size) return;
    const float x = input[global_idx];
    const float root = sqrtf(2.0f / PI);
    const float u = root * (x + 0.044715f * x * x * x);
    const float dU_dx = root * (1.0f + 0.134145f * x * x);
    const float tanh_u = tanhf(u);
    grad_out[global_idx] += (0.5f + 0.5f * tanh_u + 0.5f*x*(1.0f - tanh_u * tanh_u)*dU_dx)*grad_in[global_idx];
}

__global__ void Sigmoid(const float* __restrict__ input, float* __restrict__ output, const int total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_idx >= total_size) return;
    const float negexp = expf( -1.0f * input[global_idx]);
    output[global_idx] = 1.0f / (1.0f + negexp);

}

__global__ void deriv_Sigmoid(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const int total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_idx >= total_size) return;
    const float exp = expf(input[global_idx]);
    const float negexp = 1.0f / exp;
    const float deriv = 1.0f / (exp + negexp + 2.0f); 
    grad_out[global_idx] += grad_in[global_idx] * deriv;


}

__global__ void CopynCrop(const float* __restrict__ X, float* __restrict__ Y, const int batch_size,
                          const int depth, const int a, const int b, const int c, const int d) // (a,b) -> (c,d)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;

    if(global_idx >= batch_size * depth * c * d){return;}

    const int diff_row = (a - c) / 2;
    const int diff_col = (b - d) / 2;
    const int batch = global_idx / (depth * c * d);
    const int matrix =  (global_idx / (c * d)) % depth;
    const int temp = global_idx % (c * d); 
    const int outRow = temp / d;
    const int outCol = temp % d;
    const int xOffset = batch * depth * a * b + matrix * a * b + (outRow + diff_row) * b + outCol + diff_col;
    const int yOffset = batch * depth * c * d + matrix * c * d + outRow * d + outCol;
    Y[yOffset] = X[xOffset];

}

__global__ void PaddingCrop(const float* __restrict__ X, float* __restrict__ Y, const int batch_size,const int depth, 
                            const int a, const int b, const int c, const int d) // (c,d)->(a,b)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;

    if(global_idx >= batch_size * depth * a * b){return;}

    const int diff_row = (a - c) / 2;
    const int diff_col = (b - d) / 2;
    const int batch = global_idx / (depth * a * b);
    const int matrix =  (global_idx / (a * b)) % depth;
    const int temp = global_idx % (a * b); 
    const int outRow = temp / b;
    const int outCol = temp % b;
    const int xrow = (outRow - diff_row);
    const int xcol = (outCol - diff_col);
    if(xrow >= 0 && xrow < c && xcol >= 0 && xcol < d){
    const int xOffset = batch * depth * c * d + matrix * c * d +  xrow * d + xcol;
    Y[global_idx] += X[xOffset];}
}

__global__ void HeadifyColChannel(const float* __restrict__ input, float* __restrict__ output, const int batch, const int heads, const int seq, const int head_dim, const int flag)
{
    const int total = batch * heads * seq * head_dim;
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx >= total) return;

    const int d = idx % head_dim;
    const int s = (idx / head_dim) % seq;
    const int h = (idx / (head_dim * seq)) % heads;
    const int b = idx / (head_dim * seq * heads);
    const int embed = heads * head_dim;
    const int headified_idx = b * (heads * seq * head_dim) + h * (seq * head_dim) + s * head_dim + d;
    const int flat_idx      = b * (seq * embed)            + s * embed             + h * head_dim + d;

    if (flag == 0) 
    {
        output[headified_idx] = input[flat_idx];
        return;
    }

    if (flag == 1)  
    {
        atomicAdd(&output[flat_idx], input[headified_idx]);
        return;
    }
    if (flag == 2) 
    {
        output[flat_idx] = input[headified_idx];
        return;
    }
    if (flag == 3)
    {
        atomicAdd(&output[headified_idx], input[flat_idx]);
        return;
    }
}

__global__ void Channel_Concat(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, const int batch, const int c1, const int c2, const int row, const int col)
{
    const unsigned long long global_idx =  threadIdx.x + blockDim.x * blockIdx.x;
    const int outsize = row*col;
    if(global_idx >= batch * (c1+c2)* outsize) return;
    const int batch_idx = global_idx / ((c1+c2)*outsize);
    const int channel_idx = (global_idx / outsize) % (c1+c2);
    const int outRow = (global_idx % outsize) / col;
    const int outCol = (global_idx % outsize) % col;
    if(channel_idx < c1) C[global_idx] = A[batch_idx*c1*outsize+channel_idx*outsize+outRow*col+outCol];
    else C[global_idx] = B[batch_idx*c2*outsize+(channel_idx-c1)*outsize+ outRow*col + outCol];
}

__global__ void Channel_Split(float* __restrict__ A, float* __restrict__ B, const float* __restrict__ C, const int batch, const int c1, const int c2, const int row, const int col)
{
    const unsigned long long global_idx =  threadIdx.x + blockDim.x * blockIdx.x;
    const int outsize = row*col;
    if(global_idx >= batch * (c1+c2)* outsize) return;
    const int batch_idx = global_idx / ((c1+c2)*outsize);
    const int channel_idx = (global_idx / outsize) % (c1+c2);
    const int outRow = (global_idx % outsize) / col;
    const int outCol = (global_idx % outsize) % col;
    if(channel_idx < c1) A[batch_idx*c1*outsize+channel_idx*outsize+outRow*col+outCol] += C[global_idx];
    else  B[batch_idx*c2*outsize+(channel_idx-c1)*outsize+outRow*col+outCol] += C[global_idx];
}

__global__ void Column_Concat(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, const int batch, const int channel, const int row, const int c1, const int c2)
{   
    const unsigned long long global_idx =  threadIdx.x + blockDim.x * blockIdx.x;
    const unsigned long long A_size = batch * channel * row * c1;
    if(global_idx >= batch * channel * row * (c1+c2)) return;
    if(global_idx < A_size) C[global_idx] = A[global_idx];
    else C[global_idx] = B[global_idx - A_size];
}

__global__ void Column_Split(float* __restrict__ A, float* __restrict__ B, const float* __restrict__ C, const int batch, const int channel, const int row, const int c1, const int c2)
{   
    const unsigned long long global_idx =  threadIdx.x + blockDim.x * blockIdx.x;
    const unsigned long long A_size = batch * channel * row * c1;
    if(global_idx >= batch * channel * row * (c1+c2)) return;
    if(global_idx < A_size) A[global_idx] += C[global_idx];
    else B[global_idx - A_size] += C[global_idx];
}

__global__ void Vector_Concat(const float* __restrict__ A, float* __restrict__ B, const int batch, const int channel,
                             const int row, const int a_col, const int total_col, const int col_offset) 
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockDim.x * blockIdx.x;
    const unsigned long long A_size = (unsigned long long)batch * channel * row * a_col;
    if (idx >= A_size) return;
    
    const int col_a = idx % a_col;
    const int rem1  = idx / a_col;
    const int r     = rem1 % row;
    const int rem2  = rem1 / row;
    const int ch    = rem2 % channel;
    const int b     = rem2 / channel;

    const unsigned long long B_idx = (unsigned long long)b  * (channel * row * total_col) + (unsigned long long)ch * (row * total_col) +
                            (unsigned long long)r  * total_col +(col_a + col_offset);
    B[B_idx] = A[idx];
}

__global__ void Vector_Split(const float* __restrict__ dB, float* __restrict__ dA, const int batch, const int channel,
                       const int row, const int a_col, const int total_col, const int col_offset)
{
    const unsigned long long idx    = threadIdx.x + (unsigned long long)blockDim.x * blockIdx.x;
    const unsigned long long dA_size = (unsigned long long)batch * channel * row * a_col;
    if (idx >= dA_size) return;

    const int col_a = idx % a_col, rem1  = idx / a_col, r = rem1 % row;
    const int rem2  = rem1 / row, ch = rem2 % channel, b = rem2 / channel;
    const unsigned long long dB_idx =(unsigned long long)b  * (channel * row * total_col) + (unsigned long long)ch * (row * total_col)+
    (unsigned long long)r  * total_col +(col_a + col_offset);

    dA[idx] += dB[dB_idx];
}

__global__ void SumSquared(double* __restrict__ scale, const float* __restrict__ grad, const unsigned long long total_size)
{
    if (threadIdx.x + blockDim.x * blockIdx.x >= total_size) return;

    const int tpb = blockDim.x;
    const unsigned long long block_start = (unsigned long long)blockIdx.x * tpb;
    const unsigned long long block_end   = min(block_start + tpb, total_size);

    double block_sum = 0.0;
    if (threadIdx.x == 0) 
    {
        for (long long i = block_start; i < block_end; ++i) 
        {
            float g = grad[i];
            if (g != g) {printf("COMPUTATIONAL ERROR: Input to SumSquared is bogus at idx %lld\n", i);}
            double dg = (double)g;
            block_sum += dg * dg;
        }
        atomicAddDouble(scale, block_sum);
    }
}

__global__ void AdamUpdate(float* __restrict__ output, const float* __restrict__ grad, const int total_size, const int t, float* __restrict__ m, float* __restrict__ v,
                           const float b1, const float b2, const float epsilon, const float lr){

    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(global_idx >= total_size){return;}
    const float g = grad[global_idx];
    m[global_idx] = b1 * m[global_idx] + (1.0 - b1) * g;
    v[global_idx] = b2 * v[global_idx] + (1.0 - b2) * g * g;
    const float m_hat = m[global_idx] / (1.0 - powf(b1, t));
    const float v_hat = v[global_idx] / (1.0 - powf(b2, t));
    const float v_hat_scale = sqrtf(v_hat);
    output[global_idx] -= lr * m_hat / (v_hat_scale + epsilon);
}

__global__ void AdamWUpdate(float* __restrict__ output, const float* __restrict__ grad, const int total_size, const int t, float* __restrict__ m, float* __restrict__ v,
                           const float b1, const float b2, const float epsilon, const float lambda, const float lr){

    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(global_idx >= total_size){return;}
    const float g = grad[global_idx];
    m[global_idx] = b1 * m[global_idx] + (1.0 - b1) * g;
    v[global_idx] = b2 * v[global_idx] + (1.0 - b2) * g * g;
    const float m_hat = m[global_idx] / (1.0 - pow(b1, t));
    const float v_hat = v[global_idx] / (1.0 - pow(b2, t));
    const float v_hat_scale = sqrtf(v_hat);
    output[global_idx] -= lr * ((m_hat / (v_hat_scale + epsilon)) + lambda * output[global_idx]);
}

__global__ void KeyUpdate(float* __restrict__ EmbedSpace, const float* __restrict__ grad, const int* __restrict__ keys, const int clen, const int max_clen, 
                          const int embed_dim, const float lr, const unsigned long long total)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(global_idx >= total) return;
    
    const unsigned int batch_idx = global_idx / (clen * embed_dim);
    const unsigned int key_row = global_idx % (clen * embed_dim);
    const unsigned int token_idx = key_row / embed_dim;
    const unsigned int dim_idx = key_row  % embed_dim;
    const int key = keys[batch_idx * max_clen + token_idx];
    if(key == INT_MIN || key < 0) return;
    atomicAdd(&EmbedSpace[key * embed_dim + dim_idx], -lr * grad[global_idx]);
}

__global__ void OneHotEmbeddings(float* __restrict__ output,const int* __restrict__ keys,int clen,int max_clen,int vocab_size, const unsigned long long total_size)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    const unsigned int key_row = global_idx / clen;
    const unsigned int key_col = global_idx % clen;
    if(global_idx >= total_size) return;
    const int key = keys[key_row * max_clen + key_col];
    if(key == INT_MIN || key < 0 || key >= vocab_size) return;
    output[global_idx * vocab_size + key] = 1.0f;
}

__global__ void BCompress(const float* __restrict__ X, float* __restrict__ Y, int batch, int channels, int rows, int columns, const float scale)
{

    int col = blockIdx.x; 
    if (col >= columns) return;
    int tid = threadIdx.x;
    int total_rows = batch * channels * rows;
    float sum = 0.0f;
    for (int i = tid; i < total_rows; i += blockDim.x){sum += X[i * columns + col];}
    sum = warpReduceSum(sum);
    static __shared__ float shared_sums[BLOCK_SIZE];
    int lane = tid % BLOCK_SIZE;
    int wid = tid / BLOCK_SIZE;

    if (lane == 0) shared_sums[wid] = sum;
    __syncthreads();
    if (wid == 0)
    {
        sum = (tid < (blockDim.x / BLOCK_SIZE)) ? shared_sums[lane] : 0.0f;
        sum = warpReduceSum(sum);
        if (tid == 0){atomicAdd(&Y[col], sum * scale);}
    }
}

__global__ void BCumAdd(float* __restrict__ X, const float* __restrict__ Y, int batch, int channels, int rows, int columns)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(idx >= batch * channels * rows) return;
    const int base_offset = idx * columns;
    for(int i = 0; i < columns; ++i){X[base_offset + i] += Y[i];}
}

__global__ void broadcast_add_general(const float* __restrict__ X, const float* __restrict__ bias, float* __restrict__ output, 
                                      const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x; 
    const int output_size = a * b;
    if(global_idx >= batch_size * channels * output_size) return;
    
    const int batch_idx = global_idx / (channels * output_size);
    const int channel_idx = (global_idx / output_size) % channels;
    const int spatial_idx = global_idx % output_size;
    const int row = spatial_idx / b;
    const int col = spatial_idx % b;
    
    // Map to B's spatial dimensions (with broadcasting)
    const int b_row = (c == 1) ? 0 : (row * c / a);  // If c=1, always use row 0
    const int b_col = (d == 1) ? 0 : (col * d / b);  // If d=1, always use col 0
    const int b_idx = batch_idx * channels * c * d + channel_idx * c * d + b_row * d + b_col;
    
    output[global_idx] = X[global_idx] + bias[b_idx];
}

__global__ void broadcast_add_backward(const float* __restrict__ grad_out, float* __restrict__ grad_B, const int batch_size, 
                                       const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    const int B_size = c * d;
    if(global_idx >= batch_size * channels * B_size) return;
    
    const int batch_idx = global_idx / (channels * B_size);
    const int channel_idx = (global_idx / B_size) % channels;
    const int b_spatial_idx = global_idx % B_size;
    const int b_row = b_spatial_idx / d;
    const int b_col = b_spatial_idx % d;
    const int stride_a = a / c; 
    const int stride_b = b / d; 
    
    float sum = 0.0f;
    for(int i = 0; i < stride_a; ++i) {
        for(int j = 0; j < stride_b; ++j) {
            const int a_row = b_row * stride_a + i;
            const int a_col = b_col * stride_b + j;
            const int grad_idx = batch_idx * channels * a * b + 
                                channel_idx * a * b + 
                                a_row * b + a_col;
            sum += grad_out[grad_idx];
        }
    }
    
    grad_B[global_idx] += sum;
}

__global__ void broadcast_mul_general(const float* __restrict__ X, const float* __restrict__ bias, float* __restrict__ output, 
                                      const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x; 
    const int output_size = a * b;
    if(global_idx >= batch_size * channels * output_size) return;
    
    const int batch_idx = global_idx / (channels * output_size);
    const int channel_idx = (global_idx / output_size) % channels;
    const int spatial_idx = global_idx % output_size;
    const int row = spatial_idx / b;
    const int col = spatial_idx % b;
    
    // Map to B's spatial dimensions (with broadcasting)
    const int b_row = (c == 1) ? 0 : (row * c / a);  // If c=1, always use row 0
    const int b_col = (d == 1) ? 0 : (col * d / b);  // If d=1, always use col 0
    const int b_idx = batch_idx * channels * c * d + channel_idx * c * d + b_row * d + b_col;
    
    output[global_idx] = X[global_idx] * bias[b_idx];
}

__global__ void transpose(const float* __restrict__ X, float* __restrict__ output, const int batch_size, const int channels, 
                          const int row, const int col, const int indicator)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x; 
    const unsigned long long input_size = row * col;
    const int total_size = batch_size * channels * input_size;
    if (global_idx >= total_size) return;
    const int bc_idx = global_idx / input_size;
    const int inner = global_idx % input_size;
    const int i = inner / col; 
    const int j = inner % col;   
    const int transposed = j * row + i;
    if (indicator == 0) output[bc_idx * input_size + transposed] = X[global_idx];
    else output[bc_idx * input_size + transposed] += X[global_idx];
}

__global__ void broadcast_channel_add(const float* __restrict__ X, const float* __restrict__ bias, float* __restrict__ output, 
    const unsigned int batch, const unsigned int channels, const unsigned int row, const unsigned int col)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x; 
    const unsigned long long output_size = row * col;
    if(global_idx >= batch * channels * output_size){return;}
    const unsigned int b_idx = global_idx / (channels * output_size); 
    const unsigned int c_idx = (global_idx / output_size) % channels;
    output[global_idx] = X[global_idx] + bias[b_idx * channels + c_idx];
}

__global__ void Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x  + blockDim.x * blockIdx.x;
    if(idx >= total) return;
    Y[idx] = X[idx];
}

__global__ void Scale_Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total, const float scale)
{
    const unsigned long long idx = threadIdx.x  + blockDim.x * blockIdx.x;
    if(idx >= total) return;
    Y[idx] = scale * X[idx];
}

__global__ void Scale_Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total, const float* scale)
{
    const unsigned long long idx = threadIdx.x  + blockDim.x * blockIdx.x;
    if(idx >= total) return;
    Y[idx] = scale[0] * X[idx];
}

__global__ void Scale_Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned int batch, const unsigned long long total, const float* scale)
{
    const unsigned long long idx = threadIdx.x  + blockDim.x * blockIdx.x;
    if(idx >= total) return;
    const unsigned int b =  (idx * batch) / (total);
    Y[idx] = scale[b] * X[idx];
}

__global__ void AccumulateBC(const float* __restrict__ X, const float* __restrict__ scale, float* __restrict__ Y, const unsigned int B, const unsigned int C, const unsigned int H, const unsigned int W)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    const unsigned long long total = (unsigned long long) B * C * H * H;
    if (idx >= total){return;}
    const int bc_idx = idx / (H*H);
    Y[idx] +=  scale[bc_idx] *X[idx];
}

__global__ void AccumulateB(const float* __restrict__ X, float* __restrict__ Y, const float* scale, const unsigned int batch, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x  + blockDim.x * blockIdx.x;
    if(idx >= total) return;
    const unsigned int b =  (idx * batch) / (total);
    Y[idx] += scale[b] * X[idx];
}

__global__ void Accumulate(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total_size, const double scale)
{
    const unsigned long long row_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (row_idx >= total_size){return;}
    Y[row_idx] += scale*X[row_idx];

}

__global__ void SelfAdd(float* __restrict__ X, const unsigned long long total_size, const double scale)
{
    const unsigned long long row_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (row_idx >= total_size){return;}
    X[row_idx] += scale*X[row_idx];

}


__global__ void Accumulate(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total_size, const float* scale)
{
    const unsigned long long row_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (row_idx >= total_size){return;}
    Y[row_idx] += (*scale)*X[row_idx];

}

__global__ void ScaleAdd(const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ Z, const float scale, const unsigned long long total_size)
{
    const unsigned long long row_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (row_idx >= total_size){return;}
    Z[row_idx] = X[row_idx] + scale * Y[row_idx];
    
}

__global__ void Update(float* __restrict__ output, const float* __restrict__ grad, const int total_size, const double* __restrict__ scale, const float lr)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (global_idx >= total_size) return;
    const float g = lr * grad[global_idx] / (float)(*scale);
    output[global_idx] -= g;
}

__global__ void batch_channel_squeeze(const float* __restrict__ X, float* __restrict__ average, const unsigned int batch, const unsigned int depth, const unsigned int a, const unsigned int b)
{
    __shared__ float smem[THREADSPERBLOCK];

    const int channel_idx = blockIdx.x;
    const int batch_idx   = blockIdx.y;
    const int spatial      = a * b;
    const int tid          = threadIdx.x;

    const float* X_ptr = X + batch_idx * depth * spatial + channel_idx * spatial;

    float sum = 0.0f;
    for (int s = tid; s < spatial; s += blockDim.x) sum += X_ptr[s];

    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0) average[batch_idx * depth + channel_idx] += smem[0];
}

__global__ void Channel_Squeeze1D(const float* __restrict__ X, float* __restrict__ average,
                                   const int batch, const int depth, const int a, const int b)
{
    __shared__ float smem[THREADSPERBLOCK];

    const int channel_idx = blockIdx.x; 
    const int spatial     = a * b;
    const int group_size  = batch * spatial;
    const int tid         = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x)
    {
        const int batch_idx = i / spatial;
        const int s         = i % spatial;
        sum += X[batch_idx * depth * spatial + channel_idx * spatial + s];
    }

    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0) average[channel_idx] += smem[0];
}

__global__ void Sqrt_Scale(double* __restrict__ X, const double scale, const int type)
{
    const unsigned int idx = threadIdx.x + blockDim.x * blockIdx.x; 
    if(idx == 0 && X[0] == X[0])
    {
        const double curr = sqrt(X[0]);
        if (type == 0) X[0] = (curr > 1.0) ? curr * scale : scale;
        else X[0] = (curr > 1.0) ? curr / scale : 1.0 / scale;
    }
    
    else printf("COMPUTATIONAL ERROR: Input to SQRTSCALE is nan");
}

__global__ void mse_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool deriv) 
{   
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total){return;}
    const float tar =   target[global_idx];
    const float x_val = X[global_idx];
    if(!deriv) output[global_idx] = (tar - x_val) * (tar - x_val);
    if(deriv && !last) output[global_idx] -= 2.0f * (tar - x_val);
    if(deriv && last)  output[global_idx] -= 2.0f * (tar - x_val) * grad[global_idx];

}

__global__ void  ce_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool deriv) 
{   
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total){return;}
    const float tar = target[global_idx];
    const float x_val = X[global_idx];
    if(!deriv) output[global_idx] = output[global_idx] = - tar * logf(x_val + 1e-27f);
    if(deriv && !last) output[global_idx] -= tar / (x_val + 1e-27f);
    if(deriv && last)  output[global_idx] -= tar * grad[global_idx] / (x_val + 1e-27f);
}

__global__ void e_kernel(const float* __restrict__ X, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool deriv) 
{   
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total){return;}
    const float x_val = X[global_idx];
    if(!deriv) output[global_idx] = -x_val * logf(x_val + 1e-27f);
    if(deriv && !last) output[global_idx] -= (logf(x_val + 1e-27f) + 1.0f);
    if(deriv &&  last) output[global_idx] -= (logf(x_val + 1e-27f) + 1.0f) * grad[global_idx];
}

__global__ void scalar_mse_kernel(const float* __restrict__ X, const float* __restrict__ target, float*__restrict__ output, const unsigned long long total)
{
    __shared__ float smem[THREADSPERBLOCK];
    const unsigned long long gid = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    float val = 0.0f;
    if (gid < total) { float d = (float)target[gid] - (float)X[gid]; val = d * d; }
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(output, (float)(val / (float)total));
}

__global__ void scalar_ce_kernel(const  float* __restrict__ X, const float* __restrict__ target, float*__restrict__ output, const unsigned long long total)
{
    __shared__ float smem[THREADSPERBLOCK];
    const unsigned long long gid = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    float val = 0.0f;
    if (gid < total) val = -(float)target[gid] * logf((float)X[gid] + 1e-27f);
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(output, (float)(val / (float)total));
}

__global__ void scalar_e_kernel( const  float* __restrict__ X, float* __restrict__ output, const int batch, const unsigned long long total)
{
    __shared__ float smem[THREADSPERBLOCK];
    const unsigned long long gid = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    float val = 0.0f;
    if (gid < total) { float x = (float)X[gid]; val = -x * logf(x + 1e-27f); }
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(output, (float)(val / (float)batch));
}

__global__ void deriv_mse_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total,const bool last, const bool full) 
{   
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total){return;}
    const float tar = target[global_idx];
    const float x_val = X[global_idx];
    const unsigned long long idx = full ? global_idx : 0;
    if(last) output[global_idx] += 2.0f * (x_val - tar) / (float)total;
    else {output[global_idx] += (2.0f * (x_val - tar) * grad[idx]) / (float)total;} // Grad is a single scalar

}

__global__ void deriv_ce_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool full) 
{   
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total){return;}
    const float tar = target[global_idx];
    const float x_val = X[global_idx];
    const unsigned long long idx = full ? global_idx : 0;
    if(last) output[global_idx] -=  (tar / (x_val + 1e-27f)) / (float)total;
    else output[global_idx] -=  (tar*grad[idx] / (x_val + 1e-27f)) / (float)total;
}

__global__ void deriv_e_kernel(const float* __restrict__ X, const float* __restrict__ grad, float* __restrict__ output, const int batch, const unsigned long long total, const bool last, const bool full) 
{   
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total) return;
    const float x_val = X[global_idx];
    const unsigned long long idx = full ? global_idx : 0;
    if(last) output[global_idx] -= (logf(x_val + 1e-27f) + 1.0f) / (float)batch;
    else output[global_idx] -= (logf(x_val + 1e-27f) + 1.0f)*grad[idx] / (float)batch;
}

__global__ void idx_mse_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ t_idx, float* __restrict__ out, const int batch, const int col)
{
    __shared__ float smem[THREADSPERBLOCK];
    const unsigned long long gid = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    float val = 0.0f;
    if (gid < batch) { float d = (float)target[gid] - (float)X[gid * col + (int)t_idx[gid]]; val = d * d; }
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(out, (float)(val / (float)batch));
}

__global__ void idx_mse_backward(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ t_idx, const float* __restrict__ grad, float* __restrict__ out, const int batch, const int col, const bool last, const bool full)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(idx >= batch) return;
    const float factor =  2.0 * (X[idx * col + (int)t_idx[idx]] - target[idx]);
    if(last) out[idx] += factor / (float)batch;
    else     out[idx] += factor*grad[0] / (float)batch;
}

__global__ void BatchMinMaxNorm(float* __restrict__ X, const float * __restrict__ max, const float * __restrict__ min, const int batch, const unsigned long long total_size) 
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total_size){return;} // 2(x-a)/(b-a) - 1
    const int batch_idx = (global_idx / (total_size / batch));
    const float range = max[batch_idx] - min[batch_idx];
    X[global_idx] = (range > 1e-8) ? 2 * ((X[global_idx] -  min[batch_idx])/(max[batch_idx] - min[batch_idx])) - 1 : 1.0;

}

__global__ void BatchMinMaxDeNorm(float* __restrict__ X,const float max, const float min,const int batch, const unsigned long long total_size) // 
{
    const int global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total_size){return;} // (y+1)(b-a)/2 + a
    const float range = max-min;
    X[global_idx] = (range > 1e-8f) ? (((X[global_idx]+1.0)*(max-min))/2) + min : min;

}

__global__ void StdNorm(float* __restrict__ X, const float img_max, const float mean, const float std, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx >= total) return;
    X[idx] = ((X[idx] / img_max) - (float)mean) / (float)std; 
}

__global__ void StdDeNorm(float* __restrict__ X, const float img_max, const float mean, 
                                            const float std, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx >= total) return;
    float val = ((X[idx] * std) + mean) * img_max; 
    X[idx] = fmaxf(0.0f, fminf(255.0f, val));
}

__global__ void AddNoise(float* __restrict__ X, const float* __restrict__ noise, const float* __restrict__ t, const int T, 
const unsigned int batch, const unsigned long long total_size)
{   

    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total_size){return;}
    const unsigned long long rem = total_size / batch;
    const unsigned long long b_idx = global_idx / rem;
    const float s = 0.008;
    const float t_scale = (t[b_idx] / (float)T) + s;
    const float cost_t = cos((t_scale / (1.0f+s))*PIBY2);
    const float cost_t_b = cos((s / (1.0f + s))*PIBY2);
    const float alpha = (cost_t* cost_t) / (cost_t_b*cost_t_b);  
    const float root_beta = sqrt(1.0f - alpha);  
    X[global_idx]  = sqrt(alpha)*X[global_idx] + root_beta * noise[global_idx];
}

__global__ void UnifNoise(float* __restrict__ Y, const float mean, const float std, const unsigned long long total_size, const uint64_t seed)
{
    long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(global_idx >= total_size){return;}
    curandStatePhilox4_32_10_t  state;

    curand_init(seed, global_idx, 0, &state);
    const float epsilon = mean + curand_uniform(&state) * (std - mean);
    Y[global_idx] = epsilon;
}

__global__ void GaussianNoise(float* __restrict__ Y, const float mean, const float std, const unsigned long long total_size, const uint64_t seed)
{
    long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(global_idx >= total_size) return;
    curandStatePhilox4_32_10_t  state;

    curand_init(seed, global_idx, 0, &state);
    Y[global_idx] = mean + std * curand_normal(&state);
}

__global__ void ReplaceNoise(float* __restrict__ X, const float* __restrict__ Y, const float beta, const unsigned long long total_size, const uint64_t seed)
{   
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total_size) return;
    curandStatePhilox4_32_10_t  state;
    curand_init(seed, global_idx, 0, &state);
    const float noise = curand_normal(&state);
    X[global_idx] = Y[global_idx] + beta * noise;
}

__global__ void BMax(const float* __restrict__ data, float* __restrict__ value, int batch, int channel, int out_size)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= batch*channel){return;}
    const int batch_idx = global_idx /channel;
    const int channel_idx = global_idx % channel;
    float val = -FLT_MAX;
    for(int i =0; i < out_size; ++i)
    {
    size_t idx = batch_idx * channel*out_size + channel_idx* out_size + i;
     if(data[idx] > val) { val = data[idx];}
    }

    atomicMaxFloat(&value[batch_idx], val);
}

__global__ void BMin(const float* __restrict__ data, float* __restrict__ value, int batch, int channel, int out_size)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    const int batch_idx = global_idx / channel;
    const int channel_idx = global_idx % channel;
    if(global_idx >= batch*channel){return;}
    float val = FLT_MAX;
    for(int i =0; i< out_size; ++i)
    {
    size_t idx = batch_idx * channel*out_size + channel_idx* out_size + i;
     if(data[idx] < val) { val = data[idx];}
    }

    atomicMinFloat(&value[batch_idx], val);
}

__global__ void FindMax(const float* __restrict__ data, float* __restrict__ maxArr, int batch, int channels, int row, int col, int type)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (type == 0) {                           
        if (gid >= batch * channels * row) return;
        int bc = gid / row, r = gid % row;
        float m = -FLT_MAX;
        for (int c = 0; c < col; ++c)
            m = fmaxf(m, data[bc * row * col + r * col + c]);
        maxArr[gid] = m;
    } else {                                   
        if (gid >= batch * channels * col) return;
        int bc = gid / col, c = gid % col;
        float m = -FLT_MAX;
        for (int r = 0; r < row; ++r)
            m = fmaxf(m, data[bc * row * col + r * col + c]);
        maxArr[gid] = m;
    }
}

__global__ void SumRows(const float* __restrict__ data, float* __restrict__ arr, const int batch, const int channels, const int row, const int col)
{
    /*
    Note a very important fact for any future errors, in order to prevent future errors, 
    SumCols and rows ignores all 0s because it was designed for softmax/mask, so if the entire row or col adds to 0, ill be one
    */
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= batch * channels * col) return;

    int bc = gid / col, c = gid % col;
    float sum = 0.0f;
    for (int r = 0; r < row; ++r)
        sum += data[bc * row * col + r * col + c];
    if (sum < 1e-45f) sum = 1.0f;
    arr[gid] = sum;
}

__global__ void SumCols(const float* __restrict__ data, float* __restrict__ arr, const int batch, const int channels, const int row, const int col)
{
    /*
    Note a very important fact for any future errors, in order to prevent future errors, 
    SumCols and rows ignores all 0s because it was designed for softmax, so if the entire row or col adds to 0, ill be one
    */
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= batch * channels * row) return;

    int bc = gid / row, r = gid % row;
    float sum = 0.0f;
    for (int c = 0; c < col; ++c)
        sum += data[bc * row * col + r * col + c];
    if (sum < 1e-45f) sum = 1.0f;
    arr[gid] = sum;
}

__global__ void Scale_arr(float* __restrict__ data, const float* __restrict__ arr, const int batch, const int channels, const int row, const int col, const int mode, const int transposed)
{
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= batch * channels * row * col) return;

    int bc     = global_idx / (row * col);
    int row_in = (global_idx % (row * col)) / col;
    int col_in = (global_idx % (row * col)) % col;

    const int arr_idx = transposed ? bc * col + col_in : bc * row + row_in;
    const float value = arr[arr_idx];
    if (mode == 0) data[global_idx] *= value;
    else           data[global_idx] /= value;
}

__global__ void Accumulate_rmsnorm_kernel(const float* __restrict__ grad, const float* __restrict__ normalized, const float* __restrict__ norms, float* __restrict__ x_grad, const int batch, const int channels, const int row, const int col, const int type)  // 0 = row-wise, 1 = col-wise
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * channels * row * col;
    if (gid >= total) return;
    int bc     = gid / (row * col);
    int row_in = (gid % (row * col)) / col;
    int col_in = (gid % (row * col)) % col;
    float dot = 0.0f;
    if (type == 1)
    {
        for (int r = 0; r < row; ++r)
        {
            int idx = bc * row * col + r * col + col_in;
            dot += grad[idx] * normalized[idx];
        }
        const float inv_norm = 1.0f / norms[bc * col + col_in];
        x_grad[gid] += (grad[gid] - normalized[gid] * dot) * inv_norm;
    }
    else
    {
        for (int c = 0; c < col; ++c)
        {
            int idx = bc * row * col + row_in * col + c;
            dot += grad[idx] * normalized[idx];
        }
        const float inv_norm = 1.0f / norms[bc * row + row_in];
        x_grad[gid] += (grad[gid] - normalized[gid] * dot) * inv_norm;
    }
}

__global__ void exponentiate(const float* __restrict__ data, const float* __restrict__ surrogate_deriv, float* __restrict__ output, const unsigned long long total_size, const int deriv)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x *blockIdx.x;
    if(global_idx >= total_size) return;
    if(deriv == 1) output[global_idx] += data[global_idx] * surrogate_deriv[global_idx];
    else{ output[global_idx] = expf(data[global_idx]);}
}

__global__ void natural_logarithm(const float* __restrict__ data, const float* __restrict__ surrogate_deriv, float* __restrict__ output, const unsigned long long total_size, const int deriv)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x *blockIdx.x;
    if(global_idx >= total_size) return;
    if(deriv == 1) output[global_idx] += surrogate_deriv[global_idx] / (data[global_idx] + 1e-27f);
    else{ output[global_idx] = logf(data[global_idx] + 1e-27f);}
}

__global__ void exponentiate(const float* __restrict__ data, float* __restrict__ output, const float* __restrict__ maxArr,
                             const int channels, const int row, const int col, const int type, const unsigned long long total_size)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx >= total_size) return;

    const unsigned int bc = idx / (row * col);
    const unsigned int r  = (idx % (row * col)) / col;
    const unsigned int c  = (idx % (row * col)) % col;

    const unsigned int arr_idx = (type == 0) ? bc * row + r : bc * col + c;
    const float value = data[idx] - maxArr[arr_idx];
    if(value > 88.72f) printf("Overflow about to occur in exponentiation kernel: %f", value);
    output[idx] = expf(value);
}

__global__ void exponentiateM(const float* __restrict__ data, float* __restrict__ output, const float* __restrict__ maxArr, const int channels, const int row, const int col, const int type, const unsigned long long total_size)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx >= total_size) return;

    const int bc = idx / (row * col);
    const int r  = (idx % (row * col)) / col;
    const int c  = (idx % (row * col)) % col;

    if (c > r) { output[idx] = 0.0f; return; }

    const int arr_idx = (type == 0) ? bc * row + r : bc * col + c;
    output[idx] = expf(data[idx] - maxArr[arr_idx]);
}

__global__ void deriv_softmax(const float* __restrict__ output, const float* __restrict__ grad, float* __restrict__ dinput, 
                              const int batch, const int channels, const int row, const int col, const int type)
{
    const unsigned long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (type == 0) {
        if (global_idx >= batch * channels * row) return;
        int bc = global_idx / row, r = global_idx % row;

        float dot = 0.0f;
        for (int c = 0; c < col; ++c) {
            const unsigned long long idx = (unsigned long long)bc * row * col + (unsigned long long)r * col + c;
            dot += grad[idx] * output[idx];
        }
        for (int c = 0; c < col; ++c) {
            const unsigned long long idx = (unsigned long long)bc * row * col + (unsigned long long)r * col + c;
            atomicAdd(&dinput[idx], output[idx] * (grad[idx] - dot));
        }
    } else {
        if (global_idx >= batch * channels * col) return;
        const unsigned long long bc = global_idx / col, c = global_idx % col;

        float dot = 0.0f;
        for (int r = 0; r < row; ++r) {
        const unsigned long long idx = (unsigned long long)bc * row * col + (unsigned long long)r * col + c;
            dot += grad[idx] * output[idx];
        }
        for (int r = 0; r < row; ++r) {
        const unsigned long long idx = (unsigned long long)bc * row * col + (unsigned long long)r * col + c;
            atomicAdd(&dinput[idx], output[idx] * (grad[idx] - dot));
        }
    }
}

void SoftMax(const float* __restrict__ data, float* __restrict__ arr, float* __restrict__ output, float* __restrict__ maxArr,
             const int batch, const int channels, const int row, const int col, const int type)
{
    const int tpb        = THREADSPERBLOCK;
    const unsigned long long total_size = (unsigned long long)batch * channels * row * col;
    const int max_elems  = (type == 0) ? batch * channels * row
                                       : batch * channels * col;

    FindMax<<<(max_elems+tpb-1) / tpb, tpb>>>(
        data, maxArr, batch, channels, row, col, type);

    exponentiate<<<(total_size + tpb - 1) / tpb, tpb>>>(
        data, output, maxArr, channels, row, col, type, total_size);

    if (type == 0) {
        SumCols<<<(batch * channels * row + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col);
        Scale_arr<<<(total_size + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col, 1, 0);
    } else {
        SumRows<<<(batch * channels * col + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col);
        Scale_arr<<<(total_size + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col, 1, 1);
    }
}

void SoftMask(const float* __restrict__ data, float* __restrict__ arr, float* __restrict__ output, float* __restrict__ maxArr,
              const int batch, const int channels, const int row, const int col, const int type)
{
    const int tpb        = THREADSPERBLOCK;
    const unsigned long long total_size = (unsigned long long)batch * channels * row * col;
    const int max_elems  = (type == 0) ? batch * channels * row
                                       : batch * channels * col;

    FindMax<<<(max_elems + tpb - 1) / tpb, tpb>>>(
        data, maxArr, batch, channels, row, col, type);

    exponentiateM<<<(total_size + tpb - 1) / tpb, tpb>>>(
        data, output, maxArr, channels, row, col, type, total_size);

    if (type == 0) {
        SumCols<<<(batch * channels * row + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col);
        Scale_arr<<<(total_size + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col, 1, 0);
    } else {
        SumRows<<<(batch * channels * col + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col);
        Scale_arr<<<(total_size + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col, 1, 1);
    }
}

void deriv_SoftMax(const float* __restrict__ output, const float* __restrict__ grad, float* __restrict__ dinput, const int batch, const int channels, const int row, const int col, const int type)
{
    const int tpb = THREADSPERBLOCK;
    const int elems = (type == 0) ? batch * channels * row
                                  : batch * channels * col;
    deriv_softmax<<<(elems + tpb - 1) / tpb, tpb>>>(
        output, grad, dinput, batch, channels, row, col, type);
}

__global__ void SumSquaredSqrtRows(const float* __restrict__ data, float* __restrict__ arr, const int batch, const int channels, const int row, const int col) // Calculate the sum over rows per column
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= batch * channels * col) return;

    int bc = gid / col, c = gid % col;
    float sum = 0.0f;
    for (int r = 0; r < row; ++r)
    {
        const float val = data[bc * row * col + r * col + c];
        sum += val * val;
    } 

    if(sum < 1e-27f) printf("Warning, SumSquaredSqrtRows is basically 0: %f.... nan val incoming", sum);
    arr[gid] = sqrtf(sum);
}

__global__ void SumSquaredSqrtCols(const float* __restrict__ data, float* __restrict__ arr,const int batch, const int channels, const int row, const int col) // Calculates the sum over cols per row
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= batch * channels * row) return;
    int bc = gid / row, r = gid % row;
    float sum = 0.0f;
    for (int c = 0; c < col; ++c)
    {
        const float val =data[bc * row * col + r * col + c];
        sum += val * val;
    }
    
    if(sum < 1e-27f) printf("Warning, SumSquaredSqrtCols is basically 0: %f.... nan val incoming", sum);
    arr[gid] = sqrtf(sum);
}

__global__ void GatherEmbeddings(float* __restrict__ output,const float* __restrict__ EmbedSpace,const int* __restrict__ keys, int c, int max_c, const int embed_dim, const unsigned long long total)
{
    const unsigned long long global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(global_idx >= total) return;
    
    const unsigned int batch_idx = global_idx / (c * embed_dim);
    const unsigned int key_row = global_idx % (c * embed_dim);
    const unsigned int token_idx = key_row / embed_dim;
    const unsigned int dim_idx = key_row  % embed_dim;
    const int key = keys[batch_idx * max_c + token_idx];
    
    // For masked positions, output zero
    if(key == INT_MIN || key < 0) {
        output[global_idx] = 0.0f;
    } else {
        output[global_idx] = EmbedSpace[key * embed_dim + dim_idx];
    }
}

__global__ void GatherKeys(float* __restrict__ output, const int* __restrict__ keys, int c, int max_c, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= total) return;
    const unsigned int b_idx = idx / c;
    const unsigned int c_idx = idx % c;
    output[idx] = keys[b_idx * max_c + c_idx];
}

__global__ void TopKSampleKernel(const float* __restrict__ arr, int* __restrict__ out_idx, const int size, const int k, const float rand_val)
{
    if (threadIdx.x > 0 || blockIdx.x > 0) return;
    float top_vals[THREADSPERBLOCK];
    int   top_idxs[THREADSPERBLOCK];
    int   found = 0;

    for (int i = 0; i < size && found < k; ++i)
    {
        top_vals[found] = arr[i];
        top_idxs[found] = i;
        found++;
    }

    for (int i = 1; i < found; ++i)
    {
        float v = top_vals[i]; int id = top_idxs[i];
        int j = i - 1;
        while (j >= 0 && top_vals[j] < v)
        { top_vals[j+1] = top_vals[j]; top_idxs[j+1] = top_idxs[j]; j--; }
        top_vals[j+1] = v; top_idxs[j+1] = id;
    }
    
    for (int i = k; i < size; ++i)
    {
        if (arr[i] > top_vals[k-1])
        {
            top_vals[k-1] = arr[i];
            top_idxs[k-1] = i;
            int j = k - 1;
            while (j > 0 && top_vals[j] > top_vals[j-1])
            {
                float tv = top_vals[j];   top_vals[j]   = top_vals[j-1]; top_vals[j-1] = tv;
                int   ti = top_idxs[j];   top_idxs[j]   = top_idxs[j-1]; top_idxs[j-1] = ti;
                j--;
            }
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < k; ++i) sum += top_vals[i];
    if (sum < 1e-8f) sum = 1.0f;
    for (int i = 0; i < k; ++i) top_vals[i] /= sum;

    float cumulative = rand_val;
    int   chosen     = top_idxs[k - 1];  
    for (int i = 0; i < k; ++i)
    {
        cumulative -= top_vals[i];
        if (cumulative <= 0.0f) { chosen = top_idxs[i]; break; }
    }

    out_idx[0] = chosen;
}

__global__ void ArgMax(const float* __restrict__ arr, int* __restrict__ X, const int size)
{
    const unsigned int global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (global_idx > 0) return;
    int max_idx = 0;
    float max_val = arr[0];
    for (int i = 1; i < size; ++i) {
        if (arr[i] > max_val) {
            max_val = arr[i];
            max_idx = i;
        }
    }
    X[0] = max_idx;
}

__global__ void identityKernel(float* __restrict__ input, const int B, const int C, const int R, const float scale)
{
    const unsigned long long total = (unsigned long long)B * C * R * R;
    const unsigned long long idx = threadIdx.x + blockDim.x* blockIdx.x;
    if(idx >= total) return;
    const int mat = R * R;
    const int h_idx = (idx % mat) / R;
    const int w_idx = (idx % R); 
    if(h_idx == w_idx) input[idx] = scale;
    else input[idx] = 0.f;
}

__global__ void clampKernel(const float* __restrict__ input, const float* __restrict__ grad, float* __restrict__ output, const float min, const float max, const unsigned long long total, const int deriv)
{
    int global_idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(global_idx >= total) return;
    float val = input[global_idx];
    if(deriv == 1) output[global_idx] += (val > min && val < max) ? grad[global_idx] : 0.0f;
    else output[global_idx] = fminf(fmaxf(input[global_idx], min), max);
}

__global__ void minKernel(const float* __restrict__ inp_A, const float* __restrict__ inp_B, float* __restrict__ mask, 
                          float* __restrict__ grad_A, float* __restrict__ grad_B, float* __restrict__ output, const unsigned long long size, const int deriv)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(idx >= size) return;
    const float A = inp_A[idx], B = inp_B[idx]; // 1.0f A, -1.0f B;
    const float val = (A > B) ? B : A;
    if(deriv == 1)
    {
        const float indicator = mask[idx]; // output is a place holder for node->grad
        if(indicator == 1.0f) grad_A[idx] += output[idx];
        if(indicator == -1.0f) grad_B[idx] += output[idx];
    }
    else{mask[idx] = (val == A) ? 1.0f : -1.0f; output[idx] = val;}

}

__global__ void maxKernel(const float* __restrict__ inp_A, const float* __restrict__ inp_B, float* __restrict__ mask, 
                          float* __restrict__ grad_A, float* __restrict__ grad_B, float* __restrict__ output, const unsigned long long size, const int deriv)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(idx >= size) return;
    const float A = inp_A[idx], B = inp_B[idx]; // 1.0f A, -1.0f B;
    const float val = (A < B) ? B : A;
    if(deriv == 1)
    {
        const float indicator = mask[idx]; 
        if(indicator == 1.0f) grad_A[idx] += output[idx];
        if(indicator == -1.0f) grad_B[idx] += output[idx];
    }
    else{mask[idx] = (val == A) ? 1.0f : -1.0f; output[idx] = val;}

}

__global__ void getactionKernel(const float* __restrict__ input, const float* __restrict__ actions, float* __restrict__ output, const int action_dim, const unsigned long long total, const bool deriv)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(idx >= total) return;
    const int ac_id = actions[idx];
    if(deriv) output[idx * action_dim + ac_id] += input[idx];
    else output[idx] = input[idx * action_dim + ac_id];
}

__global__ void static_assign_values( const float* __restrict__ traj, const float* __restrict__ advantages, const float* __restrict__ returns, 
    const float* __restrict__ states, const int*   __restrict__ idx,   float* __restrict__ out_actions, float* __restrict__ out_logp, float* __restrict__ out_adv,
    float* __restrict__ out_ret, float* __restrict__ out_states, const int total, const int state_dim, const int mini_batch_offset)         
{
    const int global_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_idx >= total * state_dim) return;

    const int d = global_idx % state_dim;
    const int i = global_idx / state_dim;
    const int t = idx[mini_batch_offset + i];

    if (d == 0)
    {
        out_actions[i] = traj[t * 5 + 0];
        out_logp[i]    = traj[t * 5 + 2];
        out_adv[i]     = advantages[t];
        out_ret[i]     = returns[t];
    }

    out_states[i * state_dim + d] = states[t * state_dim + d];
}

__global__ void gather_trajectory(
    const float* __restrict__ rep_state, const float* __restrict__ rep_traj,
    const float* __restrict__ rep_advantages, const float* __restrict__ rep_returns,
    const int start, const int T, const int state_total,
    float* __restrict__ out_states, float* __restrict__ out_actions,
    float* __restrict__ out_log_probs_old, float* __restrict__ out_advantages,
    float* __restrict__ out_returns)
{
    const long long total_work = (long long)T * state_total;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_work) return;

    const int feat = idx % state_total;
    const int t    = idx / state_total;

    const int src_step = start + t;
    const long long src_state_off = (long long)src_step * state_total;
    const long long dst_state_off = (long long)t * state_total;

    out_states[dst_state_off + feat] = rep_state[src_state_off + feat];

    if (feat == 0)
    {
        const int a_off = src_step * 5;
        out_actions[t]       = rep_traj[a_off + 0];
        out_log_probs_old[t] = rep_traj[a_off + 2];
        out_advantages[t]    = rep_advantages[src_step];
        out_returns[t]       = rep_returns[src_step];
    }
}

__global__ void dqn_assign_values(const float* __restrict__ state_replay, const float* __restrict__ replay_traj, float* __restrict__ state, 
float* __restrict__ target, float* __restrict__ target_indices, const int* __restrict__ d_idx, const int state_total, const int batch, const int start)
{
        const int global_idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (global_idx >= batch * state_total) return;
        const int d = global_idx % state_total;
        const int i = global_idx / state_total;
        const int t = d_idx[start + i];

        if (d == 0)
        {
            target_indices[i] = replay_traj[t * 5 + 0];
            target[i]         = replay_traj[t * 5 + 3];
        }
        
        state[i * state_total + d] = state_replay[t * state_total + d];
};

// ----------------- MNIST ----------- //

__global__ void scatter_images_kernel(const float* __restrict__ d_src, float* __restrict__ d_out, const int*   __restrict__ d_row_idx, int stride, int img_size)
{
    int img = blockIdx.x;
    int pix = threadIdx.x + blockIdx.y * blockDim.x;
    if (pix >= img_size) return;

    int src_base = d_row_idx[img] * stride + 1; 
    d_out[img * img_size + pix] = d_src[src_base + pix];
}

__global__ void onehot_kernel(float* __restrict__ labels, const int* __restrict__ row_idx, const float* __restrict__ src,int batch, int stride)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) return;

    int row = row_idx[i];
    int lbl = static_cast<int>(src[row * stride]);

    labels[i * 10 + lbl] = 1.0f;
}

__global__ void cl_scatter_kernel(const float* __restrict__ d_src, float* __restrict__ d_out, const int* __restrict__ d_src_rows, int stride, int img_size)
{
    int sample = blockIdx.x;                    
    int pix    = threadIdx.x + blockIdx.y * blockDim.x;
    if (pix >= img_size) return;

    int src_base = d_src_rows[sample] * stride + 1;
    d_out[sample * img_size + pix] = d_src[src_base + pix];
}

__global__ void cl_target(float* target, const int batch, const int total) //  assumes [B x 3 x 3]
{
    const int id = threadIdx.x + blockIdx.x * blockDim.x;
    if(id >= total) return;
    const int mat = id % (total / batch);
    if(mat == 2 || mat == 5 || mat == 6 || mat == 7) target[id] = -1.f;
    else target[id] = 1.f;
};

__global__ void nceKernel(const float* __restrict__ X, float* __restrict__ Y, const int num_pos, const int num_neg, const int b)
{
    const unsigned long long w_in  = 1 + num_pos + num_neg;
    const unsigned long long w_out = num_pos;
    const unsigned long long idx   = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)b * w_out) return;

    const unsigned long long b_idx = idx / w_out;
    const unsigned long long p_idx = idx % w_out;       

    float sum_neg = 0.f;
    for (int i = 0; i < num_neg; ++i) sum_neg += expf(X[b_idx * w_in + 1 + num_pos + i]);
    const float pos = expf(X[b_idx * w_in + 1 + p_idx]);   

    Y[idx] = -logf(pos / (pos + sum_neg)) / num_pos;
}

__global__ void nceDerivKernel(const float* __restrict__ X, const float* __restrict__ grad, float* __restrict__ dX, const int num_pos, const int num_neg, const int b)
{
    const unsigned long long w_in  = 1 + num_pos + num_neg;
    const unsigned long long w_out = num_pos;
    const unsigned long long idx   = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)b * w_in) return;

    const unsigned long long b_idx = idx / w_in;
    const unsigned long long w_idx = idx % w_in;

    if (w_idx == 0) return;                

    const int b_offset = b_idx * w_in;
    float sum_neg = 0.f;
    for (int i = 0; i < num_neg; ++i) sum_neg += expf(X[b_offset + 1 + num_pos + i]);

    if (w_idx < 1 + num_pos)
    {
        // Positive: w_idx in [1, num_pos], maps to grad index p_idx = w_idx - 1
        const unsigned long long p_idx   = w_idx - 1;
        const float     g       = grad[b_idx * w_out + p_idx]; 
        const float     pos     = expf(X[b_offset + w_idx]);
        dX[idx] += g * (pos / (pos + sum_neg) - 1.f) / num_pos;
    }
    
    else
    {
        const float neg = expf(X[b_offset + w_idx]);
        float d = 0.f;
        for (int p = 0; p < num_pos; ++p)
        {
            const float g   = grad[b_idx * w_out + p];
            const float pos = expf(X[b_offset + 1 + p]);
            d += g * neg / (pos + sum_neg);
        }

        dX[idx] += -d / num_pos;
    }
}

// ============= Linear Algebra Functions ============= //
__global__ void only_diagonal_kernel(const float* __restrict__ X, float* __restrict__ Y, const int B, const int C, const int H)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    const unsigned long long total = (unsigned long long)B * C * H * H;
    if (idx >= total) return;
    const int mat_size = H * H;
    const int h_id = (idx % mat_size) / H;
    const int w_id = (idx % H); 
    if(h_id == w_id) Y[idx] = X[idx];
    else Y[idx] = 0.f;
}

__global__ void diagonalKernel(const float* __restrict__ X, float* __restrict__ output, const int B, const int C, const int H)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    const unsigned long long total = (unsigned long long)B * C * H;
    if (idx >= total) return;
    const int mat_size = H * H;
    const int bc_idx = idx / H;
    const int bc_off = bc_idx * mat_size;
    const int h_id = idx % H;
    output[idx] = X[bc_off + h_id * H + h_id];
}

__global__ void scalar_diagonal_sum(const float* __restrict__ A, float* __restrict__ output, const int B, const int C, const int H)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    const unsigned long long total = (unsigned long long)B * C;
    if (idx >= total) return;
    float val = 0.0f;
    for(int i = 0; i < H; ++i) val += A[idx * H * H + i * H + i];
    output[idx] = val;
}

__global__ void scalar_diagonal_product(const float* __restrict__ A, float* __restrict__ output, const int B, const int C, const int H)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    const unsigned long long total = (unsigned long long)B * C;
    if (idx >= total) return;
    float val = 1.0f;
    for(int i = 0; i < H; ++i) val *= A[idx * H * H + i * H + i];
    output[idx] = val;
}

__global__ void upper_triangular_factorization(float* __restrict__ U, const int batch, const int channels, const int H, const int W)
{
    /*
    @brief: Before function call, L has to be the Identity and U has to have all the data of X
    */
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if(idx >= batch * channels) return;
    const int bc_idx = idx;
    const int mat_size = H * W;
    float* U_mat = &U[bc_idx * mat_size];
    for (int k = 0; k < W; ++k) // O(n^2 per thread)
    {
        for (int i = k + 1; i < H; ++i)
        {
            if (U_mat[k * W + k] == 0.0f) continue; 
            float factor = U_mat[i * W + k] / U_mat[k * W + k];
            for (int j = k; j < W; ++j)
            {
                U_mat[i * W + j] -= factor * U_mat[k * W + j];
            }
        }
    }

}

__global__ void lu_factorization(float* __restrict__ L, float* __restrict__ U, const int batch, const int channels, const int H, const int W)
{
    /*
    @brief: Before function call, L has to be the Identity and U has to have all the data of X
    */
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if(idx >= batch * channels) return;
    const int bc_idx = idx;
    const int mat_size = H * W;
    float* L_mat = &L[bc_idx * mat_size];
    float* U_mat = &U[bc_idx * mat_size];


    for (int k = 0; k < W; ++k) // O(n^2 per thread)
    {
        for (int i = k + 1; i < H; ++i)
        {
            if (U_mat[k * W + k] == 0.0f) continue; 
            float factor = U_mat[i * W + k] / U_mat[k * W + k];
            L_mat[i * W + k] = factor;
            for (int j = k; j < W; ++j)
            {
                U_mat[i * W + j] -= factor * U_mat[k * W + j];
            }
        }
    }

}

__global__ void solveLX(const float* __restrict__ L, float* __restrict__ X, const int B, const int C, const int H)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    // L = [H x H] where (H == W) since matrix needs to be N x N for inverse
    if(idx >= B * C * H) return;
    const int bc_idx = idx / H;
    const int mat_size = H * H;
    const int h_id = idx % H;
    const int bc_off = bc_idx * mat_size;    
    for(int i = 0; i < H; ++i)
    {
        float sum = 0.f;
        if(i == 0)
        {           
            X[bc_off + i* H + h_id] = static_cast<float>(h_id == 0) / L[bc_off + i * H + i];
            continue;
        };

        for(int j = 0; j < i; ++j) sum +=  L[bc_off + i * H + j] * X[bc_off + j * H + h_id];
        X[bc_off + i * H + h_id] = (i == h_id) - sum;
    }

    return;
}

__global__ void solveUy(const float* __restrict__ U, const float* __restrict__ Y, float* __restrict__ X, const int B, const int C, const int H)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)B * C * H) return;
    const int bc_idx   = idx / H;
    const int h_id     = idx % H;
    const int mat_size = H * H;
    const int bc_off   = bc_idx * mat_size;
    for (int i = H - 1; i >= 0; --i)
    {        
        float sum = 0.f;
        for (int j = i + 1; j < H; ++j) sum += U[bc_off + i * H + j] * X[bc_off + j * H + h_id];
        X[bc_off + i * H + h_id] = (Y[bc_off + i * H + h_id] - sum) / U[bc_off + i * H + i];
    }
}

__global__ void augmentedRowReduction(float* __restrict__ X, float* __restrict__ Y, const int B, const int C, const int H)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)B * C) return;

    const int mat_size = H * H;
    const int bc_off   = (int)idx * mat_size;

    float* Xm = X + bc_off; 
    float* Ym = Y + bc_off;  

    for (int k = 0; k < H; ++k)
    {
        int pivot_row = k;
        float max_val = fabsf(Xm[k * H + k]);
        for (int i = k + 1; i < H; ++i)
        {
            float v = fabsf(Xm[i * H + k]);
            if (v > max_val) { max_val = v; pivot_row = i; }
        }

        if (pivot_row != k)
        {
            for (int j = 0; j < H; ++j)
            {
                float tmp       = Xm[k * H + j];
                Xm[k * H + j]  = Xm[pivot_row * H + j];
                Xm[pivot_row * H + j] = tmp;

                tmp                   = Ym[k * H + j];
                Ym[k * H + j]         = Ym[pivot_row * H + j];
                Ym[pivot_row * H + j] = tmp;
            }
        }

        float diag = Xm[k * H + k];
        if (diag == 0.0f) continue;

        float inv_diag = 1.0f / diag;
        for (int j = 0; j < H; ++j)
        {
            Xm[k * H + j] *= inv_diag;
            Ym[k * H + j] *= inv_diag;
        }
        for (int i = 0; i < H; ++i)
        {
            if (i == k) continue;
            float factor = Xm[i * H + k];
            if (factor == 0.0f) continue;
            for (int j = 0; j < H; ++j)
            {
                Xm[i * H + j] -= factor * Xm[k * H + j];
                Ym[i * H + j] -= factor * Ym[k * H + j];
            }
        }
    }
}

__global__ void gram_schmidt_rows(float* __restrict__ Q, float* __restrict__ R, const int B, const int C, const int H)
{
    const int bc = blockIdx.x;
    if (bc >= B * C) return;
    float* __restrict__ M  = Q + bc * H * H; 
    float* __restrict__ Rm = R + bc * H * H;
    __shared__ float s_row[THREADSPERBLOCK];   
    const int j = threadIdx.x;
    for (int i = 0; i < H; ++i)
    {
        float uu = 0.0f;
        float uv = 0.0f;
        for (int t = 0; t < (H + THREADSPERBLOCK - 1) / THREADSPERBLOCK; ++t)
        {
            const int r = t * THREADSPERBLOCK + threadIdx.x;
            s_row[threadIdx.x] = (r < H) ? M[i * H + r] : 0.0f;
            __syncthreads();
            const int tile_end = min(THREADSPERBLOCK, H - t * THREADSPERBLOCK);
            for (int k = 0; k < tile_end; ++k)
            {
                const float ui_k = s_row[k];
                uu += ui_k * ui_k;
                if (j < H) uv += ui_k * M[j * H + (t * THREADSPERBLOCK + k)];
            }
            __syncthreads();
        }

        if (j == i && j < H) Rm[i * H + i] = (uu > 1e-10f) ? sqrtf(uu) : 0.0f;
        if (j > i && j < H) Rm[i * H + j] = (uu > 1e-10f) ? (uv * rsqrtf(uu)) : 0.0f;
        if (j < i && j < H) Rm[i * H + j] = 0.0f; 
        const float scale = (j > i && j < H && uu > 1e-10f) ? (uv / uu) : 0.0f;
        for (int t = 0; t < (H + THREADSPERBLOCK - 1) / THREADSPERBLOCK; ++t)
        {
            const int r = t * THREADSPERBLOCK + threadIdx.x;
            s_row[threadIdx.x] = (r < H) ? M[i * H + r] : 0.0f;
            __syncthreads();
            if (j > i && j < H)
            {
                const int tile_end = min(THREADSPERBLOCK, H - t * THREADSPERBLOCK);
                for (int k = 0; k < tile_end; ++k)
                    M[j * H + (t * THREADSPERBLOCK + k)] -= scale * s_row[k];
            }
            __syncthreads();
        }

        if (j == i && uu > 1e-10f)
        {
            const float inv_norm = rsqrtf(uu);
            for (int r = 0; r < H; ++r) M[i * H + r] *= inv_norm;
        }
        __syncthreads();
    }
}

__global__ void gram_schmidt_cols(float* __restrict__ Q, float* __restrict__ R, const int B, const int C, const int H)
{
    const int bc = blockIdx.x;
    if (bc >= B * C) return;
    float* __restrict__ M  = Q + bc * H * H;
    float* __restrict__ Rm = R + bc * H * H;
    __shared__ float s_col[THREADSPERBLOCK];
    const int j = threadIdx.x;
    for (int i = 0; i < H; ++i)
    {
        float uu = 0.0f;
        float uv = 0.0f;
        for (int t = 0; t < (H + THREADSPERBLOCK - 1) / THREADSPERBLOCK; ++t)
        {
            const int r = t * THREADSPERBLOCK + threadIdx.x;
            s_col[threadIdx.x] = (r < H) ? M[r * H + i] : 0.0f;        
            __syncthreads();
            const int tile_end = min(THREADSPERBLOCK, H - t * THREADSPERBLOCK);
            for (int k = 0; k < tile_end; ++k)
            {
                const float ui_k = s_col[k];
                uu += ui_k * ui_k;
                if (j < H) uv += ui_k * M[(t * THREADSPERBLOCK + k) * H + j]; 
            }
            __syncthreads();
        }

        if (j == i && j < H) Rm[j + j * H] = (uu > 1e-10f) ? sqrtf(uu) : 0.0f; // R[i,i]
        if (j > i && j < H) Rm[j + i * H] = (uu > 1e-10f) ? (uv * rsqrtf(uu)) : 0.0f; // R[i,j] upper triangle
        if (j < i && j < H) Rm[j + i * H] = 0.0f;                                // R[i,j] lower triangle
        const float scale = (j > i && j < H && uu > 1e-10f) ? (uv / uu) : 0.0f;
        for (int t = 0; t < (H + THREADSPERBLOCK - 1) / THREADSPERBLOCK; ++t)
        {
            const int r = t * THREADSPERBLOCK + threadIdx.x;
            s_col[threadIdx.x] = (r < H) ? M[r * H + i] : 0.0f;       
            __syncthreads();
            if (j > i && j < H)
            {
                const int tile_end = min(THREADSPERBLOCK, H - t * THREADSPERBLOCK);
                for (int k = 0; k < tile_end; ++k)
                    M[(t * THREADSPERBLOCK + k) * H + j] -= scale * s_col[k]; 
            }
            __syncthreads();
        }

        if (j == i && uu > 1e-10f)
        {
            const float inv_norm = rsqrtf(uu);
            for (int r = 0; r < H; ++r) M[r * H + i] *= inv_norm;       
        }
        __syncthreads();
    }
}

__global__ void frechet_preparation(const float* __restrict__ X, const float* __restrict__ dY, float* __restrict__ dX, const unsigned int B, const unsigned int C, const unsigned int H)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    const unsigned long long total = 4ULL*B*C*H*H;
    if(idx >= total) return;

    const unsigned long long mat_size = 4ULL*H*H;
    const unsigned int b_idx = idx / (4ULL*C*H*H);
    const unsigned int c_idx = (idx / mat_size) % C;
    const unsigned int h_idx = (idx % mat_size) / (2*H);
    const unsigned int w_idx = (idx % mat_size) % (2*H);

    const unsigned long long base = (unsigned long long)b_idx*C*H*H + (unsigned long long)c_idx*H*H;
    if (h_idx < H && w_idx < H) {
        // A_00 = X^T
        dX[idx] = X[base + w_idx*H + h_idx];
    }
    else if (h_idx >= H && w_idx >= H) {
        // A_11 = X^T
        dX[idx] = X[base + (w_idx-H)*H + (h_idx-H)];
    }
    else if (h_idx >= H && w_idx < H) {
        // A_10 = 0
        dX[idx] = 0.f;
    }
    else {
        // A_01 = dY (straight, no transpose — paired with X^T on diagonal)
        dX[idx] = dY[base + h_idx*H + (w_idx-H)];
    }
}

__global__ void collect_frechet(const float* __restrict__ dY, float* __restrict__ dX,  const unsigned int B, const unsigned int C, const unsigned int H)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    const unsigned long long total = (unsigned long long)B*C*H*H;
    if(idx >= total) return;
    const unsigned long long mat_size = H*H;
    const unsigned int b_idx = idx / (C*H*H);
    const unsigned int c_idx = (idx / mat_size) % C;
    const unsigned int h_idx = (idx % mat_size) / H;
    const unsigned int w_idx = idx % H;
    const unsigned long long ndx = b_idx*4ULL*C*H*H + c_idx*4ULL*H*H + h_idx*(2ULL*H) + (H + w_idx);
    dX[idx] += dY[ndx];
}



// ================== Image Stuff ================== //

// ============================================================================
// GenerateGrid + GridSample
// Conventions matched to Channel_Concat/CopyConcat:
//   - flat 1D index, bounds check, batch/channel/row/col decomposition
//   - THREADSPERBLOCK launch config
//   - backward uses atomicAdd because border-padding clamps multiple
//     output taps onto the same input texel (and every channel shares
//     the same grid location, so grad_grid also needs atomics)
// ============================================================================

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

// Un-normalizes a coordinate in [-1, 1] to a pixel-space float coordinate.
// align_corners = true:  -1 -> 0, 1 -> size-1   (corners of extreme pixels)
// align_corners = false: -1 -> -0.5, 1 -> size-0.5 (pixel-center convention,
//                         this is what LIIF/most SR papers use)
__device__ __forceinline__ float GridUnnormalize(float coord, int size, bool align_corners)
{
    if (align_corners) return ((coord + 1.0f) * 0.5f) * (size - 1);
    else                return ((coord + 1.0f) * size - 1.0f) * 0.5f;
}

__device__ __forceinline__ int ClampInt(int v, int lo, int hi){return v < lo ? lo : (v > hi ? hi : v);}

__global__ void GenerateGridKernel(float* __restrict__ grid_out, const int H, const int W)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * (unsigned long long)blockIdx.x;
    const int N = H * W;
    if (global_idx >= (unsigned long long)N) return;

    const int row = global_idx / W;
    const int col = global_idx % W;

    // pixel-center coords: sample position of pixel i out of W is (2i+1)/W - 1
    const float x = (2.0f * col + 1.0f) / W - 1.0f;
    const float y = (2.0f * row + 1.0f) / H - 1.0f;

    grid_out[global_idx * 2 + 0] = x; // x first (matches grid_sample's [...,0]=x,[...,1]=y)
    grid_out[global_idx * 2 + 1] = y;
}


__global__ void GridSampleBilinearForward(
    const float* __restrict__ input,
    const float* __restrict__ grid,
    float* __restrict__ output,
    const int batch, const int channels, const int Hf, const int Wf, const int N,
    const bool align_corners)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * (unsigned long long)blockIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * N;
    if (global_idx >= total) return;

    const int n_idx = global_idx % N;
    const int c_idx = (global_idx / N) % channels;
    const int b_idx = global_idx / ((unsigned long long)channels * N);

    const float gx = grid[(b_idx * N + n_idx) * 2 + 0];
    const float gy = grid[(b_idx * N + n_idx) * 2 + 1];

    const float ix = GridUnnormalize(gx, Wf, align_corners);
    const float iy = GridUnnormalize(gy, Hf, align_corners);

    const int ix0 = (int)floorf(ix);
    const int iy0 = (int)floorf(iy);
    const int ix1 = ix0 + 1;
    const int iy1 = iy0 + 1;

    const float wx1 = ix - ix0;
    const float wx0 = 1.0f - wx1;
    const float wy1 = iy - iy0;
    const float wy0 = 1.0f - wy1;

    const int ix0c = ClampInt(ix0, 0, Wf - 1);
    const int ix1c = ClampInt(ix1, 0, Wf - 1);
    const int iy0c = ClampInt(iy0, 0, Hf - 1);
    const int iy1c = ClampInt(iy1, 0, Hf - 1);

    const float* in_bc = input + ((unsigned long long)b_idx * channels + c_idx) * Hf * Wf;

    const float v00 = in_bc[iy0c * Wf + ix0c];
    const float v01 = in_bc[iy0c * Wf + ix1c];
    const float v10 = in_bc[iy1c * Wf + ix0c];
    const float v11 = in_bc[iy1c * Wf + ix1c];

    output[global_idx] = v00 * wy0 * wx0 + v01 * wy0 * wx1
                        + v10 * wy1 * wx0 + v11 * wy1 * wx1;
}

__global__ void GridSampleBilinearBackward(
    const float* __restrict__ input,
    const float* __restrict__ grid,
    const float* __restrict__ grad_output,
    float* __restrict__ grad_input,
    float* __restrict__ grad_grid, // nullable
    const int batch, const int channels, const int Hf, const int Wf, const int N,
    const bool align_corners)
{
    const unsigned long long global_idx = threadIdx.x + blockDim.x * (unsigned long long)blockIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * N;
    if (global_idx >= total) return;

    const int n_idx = global_idx % N;
    const int c_idx = (global_idx / N) % channels;
    const int b_idx = global_idx / ((unsigned long long)channels * N);

    const float gx = grid[(b_idx * N + n_idx) * 2 + 0];
    const float gy = grid[(b_idx * N + n_idx) * 2 + 1];

    const float ix = GridUnnormalize(gx, Wf, align_corners);
    const float iy = GridUnnormalize(gy, Hf, align_corners);

    const int ix0 = (int)floorf(ix);
    const int iy0 = (int)floorf(iy);
    const int ix1 = ix0 + 1;
    const int iy1 = iy0 + 1;

    const float wx1 = ix - ix0;
    const float wx0 = 1.0f - wx1;
    const float wy1 = iy - iy0;
    const float wy0 = 1.0f - wy1;

    const int ix0c = ClampInt(ix0, 0, Wf - 1);
    const int ix1c = ClampInt(ix1, 0, Wf - 1);
    const int iy0c = ClampInt(iy0, 0, Hf - 1);
    const int iy1c = ClampInt(iy1, 0, Hf - 1);

    const float go = grad_output[global_idx];

    float* gin_bc = grad_input + ((unsigned long long)b_idx * channels + c_idx) * Hf * Wf;

    atomicAdd(&gin_bc[iy0c * Wf + ix0c], go * wy0 * wx0);
    atomicAdd(&gin_bc[iy0c * Wf + ix1c], go * wy0 * wx1);
    atomicAdd(&gin_bc[iy1c * Wf + ix0c], go * wy1 * wx0);
    atomicAdd(&gin_bc[iy1c * Wf + ix1c], go * wy1 * wx1);

    if (grad_grid != nullptr)
    {
        const float* in_bc = input + ((unsigned long long)b_idx * channels + c_idx) * Hf * Wf;
        const float v00 = in_bc[iy0c * Wf + ix0c];
        const float v01 = in_bc[iy0c * Wf + ix1c];
        const float v10 = in_bc[iy1c * Wf + ix0c];
        const float v11 = in_bc[iy1c * Wf + ix1c];

        // d(val)/d(ix), d(val)/d(iy) from the bilinear weights
        const float dval_dix = wy0 * (v01 - v00) + wy1 * (v11 - v10);
        const float dval_diy = wx0 * (v10 - v00) + wx1 * (v11 - v01);

        // chain rule through GridUnnormalize: d(ix)/d(gx), d(iy)/d(gy)
        const float dix_dgx = align_corners ? (Wf - 1) * 0.5f : Wf * 0.5f;
        const float diy_dgy = align_corners ? (Hf - 1) * 0.5f : Hf * 0.5f;

        atomicAdd(&grad_grid[(b_idx * N + n_idx) * 2 + 0], go * dval_dix * dix_dgx);
        atomicAdd(&grad_grid[(b_idx * N + n_idx) * 2 + 1], go * dval_diy * diy_dgy);
    }
}

