#include "kernels.h"

__device__ __forceinline__ float warpReduceSum(float val, int offset)
{
    unsigned int mask = __activemask();
    for (int off = offset; off > 0; off >>= 1) 
        val += __shfl_down_sync(mask, val, off);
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

    val = 0.0f;
    if (threadIdx.x == 0)
        for (int w = 0; w < nWarps; ++w) val += smem[w];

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
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(which_row < 1 || which_row > h) return;
    if(idx >= (unsigned long long)b * c * w) return;
    const unsigned long long b_idx = idx / ((unsigned long long)c * w);
    const unsigned long long c_idx = (idx / w) % c;
    const unsigned long long w_idx = (idx % w);
    const unsigned long long src = ((b_idx * c + c_idx) * h + (which_row - 1)) * w + w_idx;
    if(deriv) Y[src] += X[idx];
    else Y[idx] = X[src];

}

__global__ void permute(const float* __restrict__ X, float* __restrict__ Y, const int d0, const int d1, const int d2, const int d3, const int i0, const int i1, const int i2, const int i3, const bool accumulate)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)d0 * d1 * d2 * d3;
    if(idx >= total) return;
    
    int dims[4] = {d0, d1, d2, d3};
    int perm[4] = {i0, i1, i2, i3};
    int orig_coords[4];
    unsigned long long temp = idx;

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

    unsigned long long out_idx = new_coords[0];
    out_idx = out_idx * new_dims[1] + new_coords[1];
    out_idx = out_idx * new_dims[2] + new_coords[2];
    out_idx = out_idx * new_dims[3] + new_coords[3];
    if(accumulate) Y[out_idx] += X[idx];
    else Y[out_idx] = X[idx];
}

__global__ void mulKernel(const float*  X, const float* Y, float* Z, const unsigned long long total_size, const bool deriv)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total_size) return;
    if(deriv) Z[idx] += X[idx]*Y[idx];
    else Z[idx] = X[idx]*Y[idx];
}

__global__ void divKernel(const float* X, const float* Y, const float* X_inp, float* Z, const int condition, const unsigned long long total_size)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total_size) return;
    if(condition == 0) {Z[idx] = X[idx] / Y[idx]; return;}
    if(condition == 1) {Z[idx]+= X[idx] / Y[idx]; return;}
    if(condition == 2) {Z[idx]-= (X[idx]*X_inp[idx]) / (Y[idx] * Y[idx]); return;}
}

__global__ void RotaryPositionalEncoding(const float* __restrict__ X, float* __restrict__ Y, const unsigned int batch, const unsigned int channel, const unsigned int height, const unsigned int width, const unsigned int offset, const bool deriv, const unsigned int freq_period)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if ((width & 1u) != 0u) return;
    const unsigned int half_width = width >> 1;
    const unsigned long long half_out = (unsigned long long)height * half_width;
    const unsigned long long total_pairs = (unsigned long long)batch * channel * half_out;
    if(idx >= total_pairs) return;
    const unsigned int b_idx = idx / ((unsigned long long)channel * half_out);
    const unsigned int c_idx = (idx / half_out) % channel;
    const unsigned int h_idx = (idx / half_width) % height;
    const unsigned int p_idx = idx % half_width;

    const unsigned long long row = ((unsigned long long)b_idx * channel + c_idx) * height + h_idx;
    const unsigned long long g0 = row * (unsigned long long)width + 2ull * p_idx;
    const unsigned long long g1  = g0 + 1ull;

    // freq_period != 0: frequencies restart every freq_period columns (per-head RoPE); 0 keeps one band across the full width
    const unsigned int period = freq_period ? freq_period : width;
    if (period < 2u) return;
    const unsigned int p_freq = p_idx % (period >> 1);
    const float inv_freq = powf(10.0f, -8.0f * (float)p_freq / (float)period);
    const unsigned int pos = (offset > 0u) ? (h_idx + offset - 1u) : h_idx;
    const float theta = (float)pos * inv_freq; // 1 based indexing for offset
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
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size) return;

    const unsigned int b_idx = global_idx / t_dim;
    const unsigned int l_idx = global_idx % t_dim;

    const int half_dim = t_dim / 2;
    const int freq_idx = (l_idx < half_dim) ? l_idx : l_idx - half_dim;
    const float denom = (half_dim > 1) ? (float)(half_dim - 1) : 1.0f;
    
    const float exponent = -(float)freq_idx * logf(10000.0f) / denom;
    const float freq = expf(exponent);
    const float angle = (float)batched_t[b_idx] * freq;
    const float cos_angle = cosf(angle);
    const float sin_angle = sinf(angle);
    X[global_idx] = (l_idx < half_dim) ? cos_angle : sin_angle;
}

__global__ void MatPEncoding(const float* __restrict__ X, float* __restrict__ output, const int batch, const int row, const int col, const unsigned long long total, const int start_idx)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total) return;
    
    const unsigned long long mat_size = (unsigned long long)row * col;
    const int pos_idx = (int)((global_idx % mat_size) / col) + (start_idx - 1);
    const int dim_idx = (int)(global_idx % col);
    const int i = dim_idx / 2;

    const float exponent = (2.0f * i) / col;
    const float freq = 1.0f / powf(10000.0f, exponent);
    const float angle = (float)pos_idx * freq;
    const float cos_angle = cosf(angle);
    const float sin_angle = sinf(angle);
    output[global_idx] = X[global_idx] + ((dim_idx % 2 == 0) ? sin_angle : cos_angle);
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

    const unsigned long long off_a = (unsigned long long)batch_chan_offset(A, batch_idx, channel_idx, num_channels, m * n);
    const unsigned long long off_b = (unsigned long long)batch_chan_offset(B, batch_idx, channel_idx, num_channels, n * p);
    const unsigned long long off_c = (unsigned long long)batch_chan_offset(C, batch_idx, channel_idx, num_channels, m * p);

    for (int t = 0; t < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) 
    {
        s_A[threadIdx.y][threadIdx.x] = (row < m && (t * BLOCK_SIZE + threadIdx.x) < n) ? a[off_a + (unsigned long long)row * n + (t * BLOCK_SIZE + threadIdx.x)] : 0.0f;
        s_B[threadIdx.y][threadIdx.x] = (col < p && (t * BLOCK_SIZE + threadIdx.y) < n) ? b[off_b + (unsigned long long)(t * BLOCK_SIZE + threadIdx.y) * p + col]: 0.0f;
        __syncthreads();

        for (int k = 0; k < BLOCK_SIZE; ++k) sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < p) 
    {
        const unsigned long long c_idx = off_c + (unsigned long long)row * p + col;
        if (backward == 0) c[c_idx] = scale * sum;
        else
        {
            if (C == 3) c[c_idx] += scale * sum;
            else atomicAdd(&c[c_idx], scale * sum);
        }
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

    const unsigned long long off_a = (unsigned long long)batch_chan_offset(A, batch_idx, channel_idx, num_channels, m * n);
    const unsigned long long off_b = (unsigned long long)batch_chan_offset(B, batch_idx, channel_idx, num_channels, p * n);
    const unsigned long long off_c = (unsigned long long)batch_chan_offset(C, batch_idx, channel_idx, num_channels, m * p);
    for (int t = 0; t < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) 
    {
        s_A[threadIdx.y][threadIdx.x] = (row < m && (t * BLOCK_SIZE + threadIdx.x) < n) ? a[off_a + (unsigned long long)row * n + (t * BLOCK_SIZE + threadIdx.x)] : 0.0f;
        s_B[threadIdx.y][threadIdx.x] = (col < p && (t * BLOCK_SIZE + threadIdx.y) < n) ? b[off_b + (unsigned long long)col * n + (t * BLOCK_SIZE + threadIdx.y)] : 0.0f;
        __syncthreads();
        for (int k = 0; k < BLOCK_SIZE; ++k)
            sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < p) 
    {
        const unsigned long long c_idx = off_c + (unsigned long long)row * p + col;
        if (backward == 0) c[c_idx] = scale * sum;
        else
        {
            if (C == 3) c[c_idx] += scale * sum;
            else atomicAdd(&c[c_idx], scale * sum);
        }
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

    const unsigned long long off_a = (unsigned long long)batch_chan_offset(A, batch_idx, channel_idx, num_channels, n * m);
    const unsigned long long off_b = (unsigned long long)batch_chan_offset(B, batch_idx, channel_idx, num_channels, n * p);
    const unsigned long long off_c = (unsigned long long)batch_chan_offset(C, batch_idx, channel_idx, num_channels, m * p);

    for (int t = 0; t < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) 
    {

        s_A[threadIdx.y][threadIdx.x] = (t * BLOCK_SIZE + threadIdx.x < n && row < m) ? a[off_a + (unsigned long long)(t * BLOCK_SIZE + threadIdx.x) * m + row] : 0.0f;
        s_B[threadIdx.y][threadIdx.x] = (t * BLOCK_SIZE + threadIdx.y < n && col < p) ? b[off_b + (unsigned long long)(t * BLOCK_SIZE + threadIdx.y) * p + col] : 0.0f;
        
        __syncthreads();
        for (int k = 0; k < BLOCK_SIZE; ++k) sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < p) 
    {
        const unsigned long long c_idx = off_c + (unsigned long long)row * p + col;
        if (backward == 0) c[c_idx] = scale * sum;
        else
        {
            if (C == 3) c[c_idx] += scale * sum;
            else atomicAdd(&c[c_idx], scale * sum);
        }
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

    const unsigned long long off_a = (unsigned long long)batch_chan_offset(A, batch_idx, channel_idx, num_channels, n * m);
    const unsigned long long off_b = (unsigned long long)batch_chan_offset(B, batch_idx, channel_idx, num_channels, p * n);
    const unsigned long long off_c = (unsigned long long)batch_chan_offset(C, batch_idx, channel_idx, num_channels, m * p);

    for (int t = 0; t < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) 
    {
        s_A[threadIdx.y][threadIdx.x] = ((t * BLOCK_SIZE + threadIdx.x) < n && row < m) ? a[off_a + (unsigned long long)(t * BLOCK_SIZE + threadIdx.x) * m + row] : 0.0f;
        s_B[threadIdx.y][threadIdx.x] = ((t * BLOCK_SIZE + threadIdx.y) < n && col < p) ? b[off_b + (unsigned long long)col * n + (t * BLOCK_SIZE + threadIdx.y)] : 0.0f;

        __syncthreads();
        for (int k = 0; k < BLOCK_SIZE; ++k)
            sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < p) 
    {
        const unsigned long long c_idx = off_c + (unsigned long long)row * p + col;
        if (!backward) c[c_idx] = scale * sum;
        else
        {
            if (C == 3) c[c_idx] += scale * sum;
            else atomicAdd(&c[c_idx], scale * sum);
        }
    }
}

__global__ void LayerMean(const float* __restrict__ data, float* __restrict__ mean,
                          const int batch, const int channels, const int row, const int col, const bool scale)
{
    __shared__ float smem[32];

    const int batch_idx  = blockIdx.x;
    if (batch_idx >= batch) return;
    const unsigned long long out_size   = (unsigned long long)row * col;
    const unsigned long long group_size = (unsigned long long)channels * out_size;
    const int tid        = threadIdx.x;

    float sum = 0.0f;
    for (unsigned long long i = tid; i < group_size; i += blockDim.x)
    {
        sum += data[(unsigned long long)batch_idx * group_size + i];
    }

    sum = block_reduce_sum(sum, smem);
    if (tid == 0)
    {
        if(scale == true) mean[batch_idx] = sum / group_size;
        else mean[batch_idx] = sum;
    } 
}

__global__ void BatchMean(const float* __restrict__ data, float* __restrict__ mean, 
                          const int batch, const int channels, const int row, const int col, const bool scale)
{
    __shared__ float smem[32];

    const int channel_idx = blockIdx.x;           // one block per channel
    if (channel_idx >= channels) return;
    const unsigned long long out_size    = (unsigned long long)row * col;
    const unsigned long long group_size  = (unsigned long long)batch * out_size;     // elements this block reduces over
    const int tid         = threadIdx.x;

    float sum = 0.0f;
    for (unsigned long long i = tid; i < group_size; i += blockDim.x)
    {
        const unsigned long long batch_idx = i / out_size;
        const unsigned long long spatial   = i % out_size;
        sum += data[(batch_idx * channels + channel_idx) * out_size + spatial];
    }

    sum = block_reduce_sum(sum, smem);
    if (tid == 0)
    {
        if(scale == true) mean[channel_idx] = sum / group_size;
        else mean[channel_idx] = sum;
    } 
}

__global__ void GroupMean(const float* __restrict__ data, float* __restrict__ mean, const int batch, 
                          const int channels, const int groups, const int row, const int col, const bool scale)
{
    __shared__ float smem[32];

    if ((int)blockIdx.x >= batch * groups || groups <= 0 || (channels % groups) != 0) return;
    const int ch_per_group = channels / groups;
    const unsigned long long out_size = (unsigned long long)row * col;
    const unsigned long long group_size = (unsigned long long)ch_per_group * out_size;  
    const int batch_idx  = blockIdx.x / groups;
    const int group_idx  = blockIdx.x % groups;
    const int ch_start   = group_idx * ch_per_group;
    const int tid        = threadIdx.x;
    float sum = 0.0f;
    for (unsigned long long i = tid; i < group_size; i += blockDim.x)
    {
        const unsigned long long local_ch  = i / out_size;
        const unsigned long long spatial   = i % out_size;
        const unsigned long long ch        = ch_start + local_ch;
        sum += data[((unsigned long long)batch_idx * channels + ch) * out_size + spatial];
    }

    sum = block_reduce_sum(sum, smem);
    if (tid == 0) 
    {
        if(scale == true) mean[blockIdx.x] = sum / group_size;
        else mean[blockIdx.x] = sum;
    } 
}

__global__ void InstanceMean(const float* __restrict__ data, float* __restrict__ mean,
                             const int batch,const int channels,const int row, const int col, const bool scale)
{
    __shared__ float smem[32];

    const int out_idx  = blockIdx.x;
    if (out_idx >= batch * channels) return;
    const unsigned long long out_size = (unsigned long long)row * col;
    const int tid      = threadIdx.x;

    float sum = 0.0f;
    for (unsigned long long i = tid; i < out_size; i += blockDim.x)
        sum += data[(unsigned long long)out_idx * out_size + i];

    sum = block_reduce_sum(sum, smem);
    if (tid == 0)
    {
        if(scale == true) mean[out_idx] = sum / out_size;
        else mean[out_idx] = sum;
    } 
}

__global__ void VectorMean(const float* __restrict__ data, float* __restrict__ mean, const int col, const bool scale)
{
    __shared__ float smem[32];
    const unsigned long long vec_idx = blockIdx.x;     
    const int tid = threadIdx.x;   
    const unsigned long long base = vec_idx * (unsigned long long)col;
    float sum = 0.0f;
    for (int i = tid; i < col; i += blockDim.x) sum += data[base + i];
    sum = block_reduce_sum(sum, smem);
    if (tid == 0) mean[vec_idx] = scale ? sum / col : sum;
}

__global__ void LayerStd(const float* __restrict__ data, const float* __restrict__ mean, float* __restrict__ std,
                         const int batch, const int channels, const int row, const int col)
{
    __shared__ float smem[32];

    const int batch_idx  = blockIdx.x;
    if (batch_idx >= batch) return;
    const unsigned long long out_size   = (unsigned long long)row * col;
    const unsigned long long group_size = (unsigned long long)channels * out_size;
    const int tid        = threadIdx.x;
    const float mu      = mean[batch_idx];

    float sum = 0.0f;
    for (unsigned long long i = tid; i < group_size; i += blockDim.x)
    {
        const float diff = data[(unsigned long long)batch_idx * group_size + i] - mu;
        sum += diff * diff;
    }

    sum = block_reduce_sum(sum, smem);
    if (tid == 0) std[batch_idx] = sum;
}

__global__ void BatchStd(const float* __restrict__ data, const float* __restrict__ mean, float* __restrict__ std,
                         const int batch, const int channels, const int row, const int col)
{
    __shared__ float smem[32];

    const int channel_idx = blockIdx.x;
    if (channel_idx >= channels) return;
    const unsigned long long out_size    = (unsigned long long)row * col;
    const unsigned long long group_size  = (unsigned long long)batch * out_size;
    const int tid         = threadIdx.x;
    const float mu       = mean[channel_idx];

    float sum = 0.0f;
    for (unsigned long long i = tid; i < group_size; i += blockDim.x)
    {
        const unsigned long long batch_idx = i / out_size;
        const unsigned long long spatial   = i % out_size;
        const float diff   = data[(batch_idx * channels + channel_idx) * out_size + spatial] - mu;
        sum += diff * diff;
    }

    sum = block_reduce_sum(sum, smem);
    if (tid == 0) std[channel_idx] = sum;
}

__global__ void GroupStd(const float* __restrict__ data, const float* __restrict__ mean, float* __restrict__ var,
                         const int batch, const int channels, const int groups, const int row, const int col)
{
    __shared__ float smem[32];

    if ((int)blockIdx.x >= batch * groups || groups <= 0 || (channels % groups) != 0) return;
    const int ch_per_group = channels / groups;
    const unsigned long long out_size = (unsigned long long)row * col;
    const unsigned long long group_size = (unsigned long long)ch_per_group * out_size;
    const int batch_idx  = blockIdx.x / groups;
    const int group_idx  = blockIdx.x % groups;
    const int ch_start   = group_idx * ch_per_group;
    const int tid        = threadIdx.x;
    const float mu      = mean[blockIdx.x];

    float sum = 0.0f;
    for (unsigned long long i = tid; i < group_size; i += blockDim.x)
    {
        const unsigned long long local_ch = i / out_size;
        const unsigned long long spatial  = i % out_size;
        const unsigned long long ch       = ch_start + local_ch;
        const float diff  = data[((unsigned long long)batch_idx * channels + ch) * out_size + spatial] - mu;
        sum += diff * diff;
    }

    sum = block_reduce_sum(sum, smem);
    if (tid == 0) var[blockIdx.x] = sum; 
}

__global__ void InstanceStd(const float* __restrict__ data, const float* __restrict__ mean, float* __restrict__ std,
                            const int batch, const int channels, const int row, const int col)
{
    __shared__ float smem[32];

    const int out_idx  = blockIdx.x;
    if (out_idx >= batch * channels) return;
    const unsigned long long out_size = (unsigned long long)row * col;
    const int tid      = threadIdx.x;
    const float mu    = mean[out_idx];

    float sum = 0.0f;
    for (unsigned long long i = tid; i < out_size; i += blockDim.x)
    {
        const float diff = data[(unsigned long long)out_idx * out_size + i] - mu;
        sum += diff * diff;
    }

    sum = block_reduce_sum(sum, smem);
    if (tid == 0) std[out_idx] = sum;
}

__global__ void VectorStd(const float* __restrict__ data, const float* __restrict__ mean, float* __restrict__ std, const int col)
{
    __shared__ float smem[32];
    const unsigned long long vec_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned long long base = vec_idx * (unsigned long long)col;
    const float mu = mean[vec_idx];

    float sum = 0.0f;
    for (int i = tid; i < col; i += blockDim.x)
    {
        const float diff = data[base + i] - mu;
        sum += diff * diff;
    }
    sum = block_reduce_sum(sum, smem);
    if (tid == 0) std[vec_idx] = sum;  
}

__global__ void LNorm(float* __restrict__ data, const float* __restrict__ mean, const float*  __restrict__ std,
                      const int batch,const int channels, const int row,const int col,const float gamma,
                      const float beta,const float epsilon) //γ*((x-μ)/sqrtf(σ^2+ε))+β;
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * row * col;
    if(global_idx >= total) return;
    const unsigned long long out_size = (unsigned long long)row * col;
    const unsigned long long batch_idx   = global_idx / ((unsigned long long)channels * out_size);
    data[global_idx] = gamma*((data[global_idx]-mean[batch_idx])*rsqrtf((1.0f/(channels*out_size))*std[batch_idx] + epsilon)) + beta;

}

__global__ void BNorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__ std,
                      const int batch, const int channels, const int row, const int col, const float gamma,
                      const float beta, const float epsilon) //γ*((x-μ)/sqrtf(σ^2+ε))+β;
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * row * col;
    if(global_idx >= total) return;
    const unsigned long long out_size  = (unsigned long long)row * col;
    const unsigned long long channel_idx = (global_idx / out_size) % channels;
    data[global_idx] = gamma*((data[global_idx]-mean[channel_idx])*rsqrtf((1.0f/(batch*out_size))*std[channel_idx] + epsilon))+beta;
    
}

__global__ void GNorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__ var,
                      const int batch, const int channels, const int groups, const int row, const int col,
                      const float gamma, const float beta, const float epsilon)  //γ*((x-μ)/sqrtf(σ^2+ε))+β;
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= (unsigned long long)batch * channels * row * col) return;

    const unsigned long long out_size = (unsigned long long)row * col;
    const int depth       = channels / groups;
    const int batch_idx   = (int)(global_idx / ((unsigned long long)channels * out_size));
    const int channel_idx = (int)((global_idx / out_size) % channels);
    const int group_idx   = channel_idx / depth;
    const int g           = batch_idx * groups + group_idx;
    const float inv_N = 1.0f / (float)((unsigned long long)depth * out_size);
    const float mu    = mean[g];
    data[global_idx] = gamma * (data[global_idx] - mu) * rsqrtf(var[g] * inv_N + epsilon) + beta;
}

__global__ void INorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__  std,
                      const int batch, const int channels, const int row, const int col, const float gamma, 
                      const float beta, const float epsilon) //γ*((x-μ)/sqrtf(σ^2+ε))+β;
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * row * col;
    if(global_idx >= total) return;
    const unsigned long long out_size = (unsigned long long)row * col;
    const unsigned long long batch_idx   = global_idx / ((unsigned long long)channels * out_size);
    const unsigned long long channel_idx = (global_idx / out_size) % channels;
    data[global_idx] = gamma*((data[global_idx] - mean[batch_idx*channels+channel_idx])* rsqrtf((1.0f/out_size)*std[batch_idx*channels+channel_idx] + epsilon)) + beta;
}

__global__ void VNorm(float* __restrict__ data, const float* __restrict__ mean, const float* __restrict__ std,
const unsigned long long total, const int col,const float gamma, const float beta, const float epsilon)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total) return;
    const unsigned long long vec_idx = global_idx / col;
    data[global_idx] = gamma * ((data[global_idx] - mean[vec_idx]) * rsqrtf((1.0f / col) * std[vec_idx] + epsilon)) + beta;
}


__global__ void LayerBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, 
                              const float* __restrict__ ggamma, const float* __restrict__ ggammanode, const float* __restrict__ variance, 
                              const float gamma, const float epsilon, const int batch, const int channels, const int row, const int col, const float beta)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * row * col;
    if(global_idx >= total) return;
    const unsigned long long out_size = (unsigned long long)row * col;
    const unsigned long long N = (unsigned long long)channels * out_size;
    const unsigned long long batch_idx = global_idx / N;
    const float x_hat = (gamma != 0.0f) ? (node[global_idx] - beta) / gamma : 0.0f;
    const float std_inv = rsqrtf(variance[batch_idx] / N + epsilon);
    igrad[global_idx] += std_inv * (gamma * ngrad[global_idx] - (ggamma[batch_idx] / N) - x_hat * (ggammanode[batch_idx] / N));

}

__global__ void BatchBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, 
                              const float* __restrict__ ggamma, const float* __restrict__ ggammanode, const float* __restrict__ variance, 
                              const float gamma, const float epsilon, const int batch, const int channels, const int row, const int col, const float beta)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * row * col;
    if(global_idx >= total) return;
    const unsigned long long out_size  = (unsigned long long)row * col;
    const unsigned long long channel_idx = (global_idx / out_size) % channels;
    const unsigned long long N = (unsigned long long)batch * out_size;
    const float x_hat = (gamma != 0.0f) ? (node[global_idx] - beta) / gamma : 0.0f;
    const float std_inv = rsqrtf(variance[channel_idx] / N + epsilon);
    igrad[global_idx] += std_inv * (gamma * ngrad[global_idx] - (ggamma[channel_idx] / N) - x_hat * (ggammanode[channel_idx] / N));
}

__global__ void GroupBackward(float*__restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, const float* __restrict__ ggamma,const float* __restrict__ ggammanode, 
                              const float* __restrict__ variance, const float gamma, const float epsilon, const int batch, 
                              const int channels, const int groups, const int row, const int col, const float beta)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * row * col;
    if(global_idx >= total) return;
    const unsigned long long out_size = (unsigned long long)row * col;
    const unsigned long long batch_idx   = global_idx / ((unsigned long long)channels * out_size);
    const unsigned long long channel_idx = (global_idx / out_size) % channels;
    const int depth = channels / groups;
    const unsigned long long group_idx   = channel_idx / depth;
    const unsigned long long N = (unsigned long long)depth * out_size;  
    const unsigned long long variance_idx = batch_idx * groups + group_idx;
    const float x_hat = (gamma != 0.0f) ? (node[global_idx] - beta) / gamma : 0.0f;
    const float std_inv = rsqrtf(variance[variance_idx] / N + epsilon);
    
    igrad[global_idx] += std_inv * (gamma * ngrad[global_idx] - (ggamma[variance_idx] / N)
                         - x_hat * (ggammanode[variance_idx] / N));


}

__global__ void InstanceBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad, const float* __restrict__ ggamma,const float* __restrict__ ggammanode, 
                              const float* __restrict__ variance, const float gamma, const float epsilon, const int batch, 
                              const int channels, const int row, const int col, const float beta)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * row * col;
    if(global_idx >= total) return;
    const unsigned long long out_size = (unsigned long long)row * col;
    const unsigned long long batch_idx   = global_idx / ((unsigned long long)channels * out_size);
    const unsigned long long channel_idx = (global_idx / out_size) % channels;
    const unsigned long long N = out_size; 
    const unsigned long long variance_idx = batch_idx * channels + channel_idx;
    const float x_hat = (gamma != 0.0f) ? (node[global_idx] - beta) / gamma : 0.0f;
    const float std_inv = rsqrtf(variance[variance_idx] / N + epsilon); // 1/sqrt
    
    igrad[global_idx] += std_inv * (gamma * ngrad[global_idx] - (ggamma[variance_idx] / N)
                         - x_hat * (ggammanode[variance_idx] / N));

}

__global__ void VectorBackward(float* __restrict__ igrad, const float* __restrict__ node, const float* __restrict__ ngrad,
const float* __restrict__ ggamma, const float* __restrict__ ggammanode, const float* __restrict__ variance,
const float gamma, const float epsilon, const unsigned long long total, const int col, const float beta)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total) return;

    const unsigned long long vec_idx = global_idx / col;
    const int N = col;
    const float x_hat = (gamma != 0.0f) ? (node[global_idx] - beta) / gamma : 0.0f;
    const float std_inv = rsqrtf(variance[vec_idx] / N + epsilon);
    igrad[global_idx] += std_inv * (gamma * ngrad[global_idx] - (ggamma[vec_idx] / N) - x_hat * (ggammanode[vec_idx] / N));
}


__global__ void LayerMeanGrad(const float* __restrict__ ngrad, float* __restrict__ igrad, const int batch, const int channels, const int row, const int col)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * row * col;
    if(global_idx >= total) return;
    const unsigned long long N = (unsigned long long)channels * row * col; 
    const unsigned long long batch_idx = global_idx / N;
    igrad[global_idx] += ngrad[batch_idx] / N;
}

__global__ void BatchMeanGrad(const float* __restrict__ ngrad, float* __restrict__ igrad, const int batch, const int channels, const int row, const int col)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch * channels * row * col;
    if(global_idx >= total) return;
    const unsigned long long out_size = (unsigned long long)row * col;
    const unsigned long long N = (unsigned long long)batch * out_size; 
    const unsigned long long channel_idx = (global_idx / out_size) % channels;
    igrad[global_idx] += ngrad[channel_idx] / N;
}


__global__ void dropoutKernel(const float* __restrict__ data, float* __restrict__ mask, float* __restrict__ output, const unsigned long long size, const float p, const uint64_t seed, const int deriv)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= size) return;
    if(p >= 1.0f)
    {
        if(deriv == 0) {mask[idx] = 0.0f; output[idx] = 0.0f;}
        return;
    }
    const float inv_keep = 1.0f / (1.0f - p);
    if(deriv == 0)
    {
        curandStatePhilox4_32_10_t state;
        curand_init(seed, idx, 0, &state);
        float val = curand_uniform(&state);
        mask[idx] = (val > p) ? 1.0f : 0.0f;
        output[idx] = data[idx] * mask[idx] * inv_keep;
    }

    else  output[idx] += data[idx] * mask[idx] * inv_keep;
}

__global__ void Standard_Weights(float* __restrict__ w, const unsigned long long size, const float scale, const uint64_t seed){
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= size) return;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, idx, 0, &state);
    float val = curand_uniform(&state);
    w[idx] = (val * 2.0f - 1.0f) * scale; // unif(-scale , scale);
}

__global__ void PadOutput(const float* __restrict__ input, float* __restrict__ output, const int batch, const int channels, 
                          const int inH, const int inW, const int outH, const int outW, const int padTop, const int padLeft)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch * (unsigned long long)channels *(unsigned long long)outH * (unsigned long long)outW;
    if(idx >= total) return;

    const unsigned long long out_hw = (unsigned long long)outW * outH;
    const int w = (int)(idx % outW);
    const int h = (int)((idx / outW) % outH);
    const int c = (int)((idx / out_hw) % channels);
    const int b = (int)(idx / (out_hw * channels));
    const int in_h = h - padTop;
    const int in_w = w - padLeft;
    if (in_h >= 0 && in_h < inH && in_w >= 0 && in_w < inW) 
    {
        unsigned long long in_idx = (((unsigned long long)b * channels + c) * inH + in_h) * inW + in_w;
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
                     const int out,const int in,const int a,const int b,const int c,const int d,const int pad,const int stride)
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

        unsigned long long x_id = ((unsigned long long)n * in + cin) * ((unsigned long long)a * b) + (unsigned long long)in_y * b + in_x;
        unsigned long long g_id = ((unsigned long long)n * out + cout) * ((unsigned long long)OH * OW) + (unsigned long long)oy * OW + ox;
        sum += X[x_id] * dZ[g_id];
    }

    unsigned long long k_id = ((unsigned long long)cout * in + cin) * ((unsigned long long)c * d) + (unsigned long long)kh * d + kw;
    dK[k_id] += sum;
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

                unsigned long long dy_idx = (((unsigned long long)n * out + oc) * outR + oy) * outC + ox;
                unsigned long long k_idx  = (((unsigned long long)oc * inp + ic) * c + kh) * d + kw;
                sum += dY[dy_idx] * K[k_idx];
            }
        }
    }

    dX[(((unsigned long long)n * inp + ic) * a + ih) * b + iw] += sum;
}

__device__ __forceinline__ float load_if(const float* p, const int idx, const bool ok)
{
    const float v = p[ok ? idx : 0];
    return ok ? v : 0.0f;
}
__device__ __forceinline__ int quick_div(const int a, const float inv) { return (int)((a + 0.5f) * inv); }

__device__ __forceinline__ void accumulate_tiled(const float (*s_A)[68], const float (*s_B)[260], const int row, const int col, float (*acc)[16])
{
    #pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        float a[8], b[16];
        #pragma unroll
        for (int i = 0; i < 2; ++i) *(float4*)&a[i * 4] = *(const float4*)&s_A[k][row * 4 + i * 32];
        #pragma unroll
        for (int j = 0; j < 4; ++j) *(float4*)&b[j * 4] = *(const float4*)&s_B[k][col * 4 + j * 64];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            #pragma unroll
            for (int j = 0; j < 16; ++j) acc[i][j] += a[i] * b[j];
        }
    }
}

__global__ void __launch_bounds__(128, 2) CV2D_Tiled(const float* __restrict__ X, const float* __restrict__ K, const float* __restrict__ bias, float* __restrict__ Y, 
                     const int N, const int Cout, const int Cin, const int H, const int W, const int KH, const int KW, const int pad, const int stride)
{
    __shared__ __align__(16) float s_A[2][8][68];
    __shared__ __align__(16) float s_B[2][8][260];

    const int col = threadIdx.x, row = threadIdx.y;
    const int tid = row * blockDim.x + col;
    const int OH = (2 * pad + H - KH) / stride + 1;
    const int OW = (2 * pad + W - KW) / stride + 1;
    const int quads = (OW + 3) / 4;
    const int total = N * OH * quads;
    const int size = KH * KW, taps = Cin * size, rounds = (taps + 7) / 8;
    const float inv_size = 1.0f / size, inv_kw = 1.0f / KW;
    const int q0 = blockIdx.x * 64, oc0 = blockIdx.y * 64;

    const int a_oc = tid / 2, a_k = tid % 2 * 4, k_id = tid / 16, lane = tid % 16;
    const bool a_valid = oc0 + a_oc < Cout;
    const float* A = K + (a_valid ? (unsigned long long)(oc0 + a_oc) * taps : 0);
    const float* B[4];
    int y0[4], x0[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m)
    {
        const int q = q0 + lane + m * 16;
        y0[m] = (q < total) ? q / quads % OH * stride - pad : -(1 << 28);
        x0[m] = q % quads * 4 * stride - pad;
        B[m] = X + (q < total ? (unsigned long long)(q / quads / OH) * Cin * H * W : 0);
    }

    float a[4], b[4][4];
    auto fetch = [&](const int k0)
    {
        const int k = k0 + k_id;
        const int ic = quick_div(k, inv_size);
        const int kh = quick_div(k - ic * size, inv_kw);
        const int kw = k - ic * size - kh * KW;
        const int plane = ic * H * W;
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = load_if(A, k0 + a_k + i, a_valid && k0 + a_k + i < taps);
        #pragma unroll
        for (int m = 0; m < 4; ++m)
        {
            const int y = y0[m] + kh, x = x0[m] + kw, idx = plane + y * W + x;
            const bool inside = k < taps && (unsigned)y < (unsigned)H;
            #pragma unroll
            for (int i = 0; i < 4; ++i) b[m][i] = load_if(B[m], idx + i * stride, inside && (unsigned)(x + i * stride) < (unsigned)W);
        }
    };
    auto stage = [&](const int s)
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_A[s][a_k + i][a_oc] = a[i];
        #pragma unroll
        for (int m = 0; m < 4; ++m) *(float4*)&s_B[s][k_id][lane * 4 + m * 64] = make_float4(b[m][0], b[m][1], b[m][2], b[m][3]);
    };

    float acc[8][16] = {};
    fetch(0);
    stage(0);
    if (rounds > 1) fetch(8);
    __syncthreads();
    for (int t = 0; t < rounds; ++t)
    {
        accumulate_tiled(s_A[t % 2], s_B[t % 2], row, col, acc);
        if (t + 1 < rounds)
        {
            stage((t + 1) % 2);
            if (t + 2 < rounds) fetch((t + 2) * 8);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const int q = q0 + col + j * 16;
        if (q >= total) continue;
        const int ox = q % quads * 4;
        float* line = Y + ((unsigned long long)(q / quads / OH) * Cout * OH + q / quads % OH) * OW + ox;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const int oc = oc0 + row * 4 + i % 4 + i / 4 * 32;
            if (oc >= Cout) continue;
            const float add = (bias != nullptr) ? bias[oc] : 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) if (ox + p < OW) line[(unsigned long long)oc * OH * OW + p] = acc[i][j * 4 + p] + add;
        }
    }
}

__global__ void __launch_bounds__(128, 2) CV2D_GradInput_Tiled(const float* __restrict__ dY, const float* __restrict__ K, float* __restrict__ dX,
                               const int batch, const int out, const int inp, const int a, const int b, const int c,
                               const int d, const int outR, const int outC, const int pad, const int stride)
{
    __shared__ __align__(16) float s_A[2][8][68];
    __shared__ __align__(16) float s_B[2][8][260];

    const int ry = blockIdx.z / stride, rx = blockIdx.z % stride;
    const int kh0 = (ry + pad) % stride, kw0 = (rx + pad) % stride;
    if (kh0 >= c || kw0 >= d || ry >= a || rx >= b) return;
    const int col = threadIdx.x, row = threadIdx.y;
    const int tid = row * blockDim.x + col;
    const int nh = (c - 1 - kh0) / stride + 1, nw = (d - 1 - kw0) / stride + 1;
    const int lines = (a + stride - 1) / stride;
    const int quads = ((b + stride - 1) / stride + 3) / 4;
    const int total = batch * lines * quads;
    const int size = nh * nw, taps = out * size, rounds = (taps + 7) / 8;
    const float inv_size = 1.0f / size, inv_nw = 1.0f / nw;
    const int q0 = blockIdx.x * 64, ic0 = blockIdx.y * 64;

    const int k_id = tid / 16, lane = tid % 16;
    const int ic = ic0 + lane * 4;
    const float* G[4];
    int y0[4], x0[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m)
    {
        const int q = q0 + lane + m * 16;
        y0[m] = (q < total) ? q / quads % lines + (ry + pad - kh0) / stride : -(1 << 28);
        x0[m] = q % quads * 4 + (rx + pad - kw0) / stride;
        G[m] = dY + (q < total ? (unsigned long long)(q / quads / lines) * out * outR * outC : 0);
    }

    float w[4], g[4][4];
    auto fetch = [&](const int k0)
    {
        const int k = k0 + k_id;
        const int oc = quick_div(k, inv_size);
        const int i = quick_div(k - oc * size, inv_nw);
        const int j = k - oc * size - i * nw;
        const int plane = oc * outR * outC;
        const int tap = (oc * inp + ic) * c * d + (kh0 + i * stride) * d + kw0 + j * stride;
        #pragma unroll
        for (int p = 0; p < 4; ++p) w[p] = load_if(K, tap + p * c * d, k < taps && ic + p < inp);
        #pragma unroll
        for (int m = 0; m < 4; ++m)
        {
            const int y = y0[m] - i, x = x0[m] - j, idx = plane + y * outC + x;
            const bool inside = k < taps && (unsigned)y < (unsigned)outR;
            #pragma unroll
            for (int p = 0; p < 4; ++p) g[m][p] = load_if(G[m], idx + p, inside && (unsigned)(x + p) < (unsigned)outC);
        }
    };
    auto stage = [&](const int s)
    {
        *(float4*)&s_A[s][k_id][lane * 4] = make_float4(w[0], w[1], w[2], w[3]);
        #pragma unroll
        for (int m = 0; m < 4; ++m) *(float4*)&s_B[s][k_id][lane * 4 + m * 64] = make_float4(g[m][0], g[m][1], g[m][2], g[m][3]);
    };

    float acc[8][16] = {};
    fetch(0);
    stage(0);
    if (rounds > 1) fetch(8);
    __syncthreads();
    for (int t = 0; t < rounds; ++t)
    {
        accumulate_tiled(s_A[t % 2], s_B[t % 2], row, col, acc);
        if (t + 1 < rounds)
        {
            stage((t + 1) % 2);
            if (t + 2 < rounds) fetch((t + 2) * 8);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const int q = q0 + col + j * 16;
        const int iy = q / quads % lines * stride + ry;
        const int ix = q % quads * 4 * stride + rx;
        if (q >= total || iy >= a) continue;
        float* line = dX + ((unsigned long long)(q / quads / lines) * inp * a + iy) * b + ix;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const int ch = ic0 + row * 4 + i % 4 + i / 4 * 32;
            if (ch >= inp) continue;
            #pragma unroll
            for (int p = 0; p < 4; ++p) if (ix + p * stride < b) line[(unsigned long long)ch * a * b + p * stride] += acc[i][j * 4 + p];
        }
    }
}

__global__ void __launch_bounds__(128, 2) GV2D_Tiled(const float* __restrict__ X, const float* __restrict__ dZ, float* __restrict__ dK, float* __restrict__ dB, const int batch, 
                     const int out, const int in, const int a, const int b, const int c, const int d, const int pad, const int stride, const int split_size)
{
    __shared__ __align__(16) float s_A[2][8][68];
    __shared__ __align__(16) float s_B[2][8][260];

    const int col = threadIdx.x, row = threadIdx.y;
    const int tid = row * blockDim.x + col;
    const int OH = (2 * pad + a - c) / stride + 1;
    const int OW = (2 * pad + b - d) / stride + 1;
    const int quads = (OW + 3) / 4;
    const int total = batch * OH * quads;
    const int size = c * d, taps = in * size;
    const int tap0 = blockIdx.x * 256, oc0 = blockIdx.y * 64;
    const int start = blockIdx.z * split_size;
    const int end = min(start + split_size, (total + 1) / 2);

    const int side = tid % 2, lane = tid / 2;
    const bool a_valid = oc0 + lane < out;
    int I[4];
    int y0[4], x0[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m)
    {
        const int tap = tap0 + lane + m * 64;
        y0[m] = (tap < taps) ? tap / d % c - pad : -(1 << 28);
        x0[m] = tap % d - pad;
        I[m] = (tap < taps) ? tap / size * a * b : 0;
    }

    int q = start * 2 + side, n = q / quads / OH, oy = q / quads % OH, qx = q % quads;
    float g[4], x[4][4];
    float bias_sum = 0.0f;
    auto fetch = [&]()
    {
        const int ox = qx * 4;
        const float* G = dZ + (q < total ? (unsigned long long)n * out * OH * OW : 0);
        const float* image = X + (q < total ? (unsigned long long)n * in * a * b : 0);
        const int g_idx = ((oc0 + lane) * OH + oy) * OW + ox;
        #pragma unroll
        for (int i = 0; i < 4; ++i) g[i] = load_if(G, g_idx + i, a_valid && q < total && ox + i < OW);
        #pragma unroll
        for (int m = 0; m < 4; ++m)
        {
            const int iy = y0[m] + oy * stride, ix = x0[m] + ox * stride, idx = I[m] + iy * b + ix;
            const bool inside = q < total && (unsigned)iy < (unsigned)a;
            #pragma unroll
            for (int i = 0; i < 4; ++i) x[m][i] = load_if(image, idx + i * stride, inside && ox + i < OW && (unsigned)(ix + i * stride) < (unsigned)b);
        }
        q += 2;
        qx += 2;
        while (qx >= quads)
        {
            qx -= quads;
            if (++oy == OH) { oy = 0; ++n; }
        }
    };
    auto stage = [&](const int s)
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            s_A[s][side * 4 + i][lane] = g[i];
            bias_sum += g[i];
            #pragma unroll
            for (int m = 0; m < 4; ++m) s_B[s][side * 4 + i][lane + m * 64] = x[m][i];
        }
    };

    float acc[8][16] = {};
    fetch();
    stage(0);
    if (start + 1 < end) fetch();
    __syncthreads();
    for (int t = start; t < end; ++t)
    {
        const int s = (t - start) % 2;
        accumulate_tiled(s_A[s], s_B[s], row, col, acc);
        if (t + 1 < end)
        {
            stage(1 - s);
            if (t + 2 < end) fetch();
            __syncthreads();
        }
    }

    if (tap0 == 0 && a_valid) atomicAdd(&dB[oc0 + lane], bias_sum);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const int oc = oc0 + row * 4 + i % 4 + i / 4 * 32;
        if (oc >= out) continue;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
        {
            const int k = tap0 + col * 4 + j % 4 + j / 4 * 64;
            if (k < taps) atomicAdd(&dK[(unsigned long long)oc * taps + k], acc[i][j]);
        }
    }
}

__device__ __forceinline__ void wino_B(float& v0, float& v1, float& v2, float& v3, float& v4, float& v5)
{
    const float a = v4 - 4.0f * v2, b = v3 - 4.0f * v1, c = v4 - v2, d = 2.0f * (v3 - v1);
    v0 = 4.0f * v0 - 5.0f * v2 + v4;
    v5 = 4.0f * v1 - 5.0f * v3 + v5;
    v1 = a + b;
    v2 = a - b;
    v3 = c + d;
    v4 = c - d;
}

__device__ __forceinline__ void wino_G(const float a, const float b, const float c, float* v, const int s)
{
    const float p = -(a + c) * (1.0f / 6.0f), q = -b * (1.0f / 6.0f), r = a * (1.0f / 24.0f) + c * (1.0f / 6.0f), t = b * (1.0f / 12.0f);
    v[0] = 0.25f * a;
    v[s] = p + q;
    v[2 * s] = p - q;
    v[3 * s] = r + t;
    v[4 * s] = r - t;
    v[5 * s] = c;
}

__device__ __forceinline__ void wino_GT(const float* v, const int s, float& a, float& b, float& c)
{
    const float p = v[s] + v[2 * s], q = v[s] - v[2 * s], r = v[3 * s] + v[4 * s], t = v[3 * s] - v[4 * s];
    a = 0.25f * v[0] - p * (1.0f / 6.0f) + r * (1.0f / 24.0f);
    b = t * (1.0f / 12.0f) - q * (1.0f / 6.0f);
    c = (r - p) * (1.0f / 6.0f) + v[5 * s];
}

__device__ __forceinline__ void wino_AT(const float* v, const int s, float& a, float& b, float& c, float& d)
{
    const float p = v[s] + v[2 * s], q = v[s] - v[2 * s], r = v[3 * s] + v[4 * s], t = v[3 * s] - v[4 * s];
    a = v[0] + p + r;
    b = q + 2.0f * t;
    c = p + 4.0f * r;
    d = q + 8.0f * t + v[5 * s];
}

__device__ __forceinline__ void wino_A(const float a, const float b, const float c, const float d, float* v, const int s)
{
    const float p = a + c, q = b + d, r = a + 4.0f * c, t = 2.0f * b + 8.0f * d;
    v[0] = a;
    v[s] = p + q;
    v[2 * s] = p - q;
    v[3 * s] = r + t;
    v[4 * s] = r - t;
    v[5 * s] = d;
}

__device__ __forceinline__ void wino_data(float* v)
{
    #pragma unroll
    for (int i = 0; i < 6; ++i) wino_B(v[i * 6], v[i * 6 + 1], v[i * 6 + 2], v[i * 6 + 3], v[i * 6 + 4], v[i * 6 + 5]);
    #pragma unroll
    for (int i = 0; i < 6; ++i) wino_B(v[i], v[i + 6], v[i + 12], v[i + 18], v[i + 24], v[i + 30]);
}

__device__ __forceinline__ void wino_accumulate(const float (*s)[1736], const int f, const int row, const int col, const int count, float (*acc)[8])
{
    #pragma unroll
    for (int k = 0; k < 6; ++k)
    {
        if (k >= count) break;
        const float4 a0 = *(const float4*)&s[k][f * 48 + row * 4], a1 = *(const float4*)&s[k][f * 48 + row * 4 + 16];
        const float4 b0 = *(const float4*)&s[k][f * 48 + col * 4 + 32], b1 = *(const float4*)&s[k][f * 48 + col * 4 + 40];
        const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] += a[i] * b[j];
        }
    }
}

template<bool GRAD>
__device__ __forceinline__ void wino_conv(const float* __restrict__ X, const float* __restrict__ K, const float* __restrict__ bias, float* __restrict__ Y,
                     const int N, const int Cout, const int Cin, const int H, const int W, const int OH, const int OW, const int pad)
{
    __shared__ __align__(16) float s[6][1736];
    const int tid = threadIdx.x;
    const int f = tid / 8, row = tid / 2 % 4, col = tid % 2;
    const int TH = (OH + 3) / 4, TW = (OW + 3) / 4;
    const int total = N * TH * TW;
    const int t0 = blockIdx.x * 16;
    const int oc0 = blockIdx.y * 32;

    const bool is_data = tid >= 160 && tid < 256;
    const bool is_weight = tid >= 32 && tid < 128;
    const int w = is_data ? tid - 160 : tid - 32;
    const int k_id = is_data ? w / 16 : w % 6;
    const int tile = t0 + tid % 16;
    const int oc = oc0 + w / 6 * 2;
    const int y0 = tile / TW % TH * 4 - pad, x0 = tile % TW * 4 - pad;
    const float* I = X + (unsigned long long)(tile / TW / TH) * Cin * H * W + (long long)y0 * W + x0;

    float v[36];
    auto fetch = [&](const int k)
    {
        if (is_data)
        {
            const float* J = I + (unsigned long long)k * H * W;
            #pragma unroll
            for (int i = 0; i < 6; ++i)
            {
                const bool in_y = tile < total && k < Cin && y0 + i >= 0 && y0 + i < H;
                #pragma unroll
                for (int j = 0; j < 6; ++j) v[i * 6 + j] = (in_y && x0 + j >= 0 && x0 + j < W) ? J[i * W + j] : 0.0f;
            }
        }
        else if (is_weight)
        {
            #pragma unroll
            for (int m = 0; m < 2; ++m)
            {
                const float* J = GRAD ? K + ((unsigned long long)k * Cout + oc + m) * 9 : K + ((unsigned long long)(oc + m) * Cin + k) * 9;
                #pragma unroll
                for (int i = 0; i < 9; ++i) v[m * 9 + i] = (oc + m < Cout && k < Cin) ? J[GRAD ? 8 - i : i] : 0.0f;
            }
        }
    };
    auto stage = [&]()
    {
        if (is_data)
        {
            wino_data(v);
            #pragma unroll
            for (int i = 0; i < 36; ++i) s[k_id][i * 48 + 32 + tid % 16] = v[i];
        }
        else if (is_weight)
        {
            float h[2][18];
            #pragma unroll
            for (int m = 0; m < 2; ++m)
            {
                #pragma unroll
                for (int i = 0; i < 3; ++i) wino_G(v[m * 9 + i], v[m * 9 + i + 3], v[m * 9 + i + 6], h[m] + i, 3);
            }
            #pragma unroll
            for (int i = 0; i < 6; ++i)
            {
                float u[2][6];
                wino_G(h[0][i * 3], h[0][i * 3 + 1], h[0][i * 3 + 2], u[0], 1);
                wino_G(h[1][i * 3], h[1][i * 3 + 1], h[1][i * 3 + 2], u[1], 1);
                #pragma unroll
                for (int j = 0; j < 6; ++j) *(float2*)&s[k_id][(i * 6 + j) * 48 + w / 6 * 2] = make_float2(u[0][j], u[1][j]);
            }
        }
    };

    float acc[8][8] = {};
    fetch(k_id);
    for (int k0 = 0; k0 < Cin; k0 += 6)
    {
        stage();
        __syncthreads();
        if (k0 + 6 < Cin) fetch(k0 + 6 + k_id);
        wino_accumulate(s, f, row, col, Cin - k0, acc);
        __syncthreads();
    }

    float (*r)[16][16] = (float (*)[16][16])s;
    #pragma unroll
    for (int p = 0; p < 2; ++p)
    {
        if (p) __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            *(float4*)&r[f][row * 4 + i][col * 4] = make_float4(acc[p * 4 + i][0], acc[p * 4 + i][1], acc[p * 4 + i][2], acc[p * 4 + i][3]);
            *(float4*)&r[f][row * 4 + i][col * 4 + 8] = make_float4(acc[p * 4 + i][4], acc[p * 4 + i][5], acc[p * 4 + i][6], acc[p * 4 + i][7]);
        }
        __syncthreads();
        const int ch = oc0 + p * 16 + tid / 16;
        if (tid >= 256 || tile >= total || ch >= Cout) continue;
        float v[36], h[24], y[16];
        #pragma unroll
        for (int i = 0; i < 36; ++i) v[i] = r[i][tid / 16][tid % 16];
        #pragma unroll
        for (int i = 0; i < 6; ++i) wino_AT(v + i, 6, h[i], h[i + 6], h[i + 12], h[i + 18]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) wino_AT(h + i * 6, 1, y[i * 4], y[i * 4 + 1], y[i * 4 + 2], y[i * 4 + 3]);
        const int oy = tile / TW % TH * 4, ox = tile % TW * 4;
        float* L = Y + (((unsigned long long)(tile / TW / TH) * Cout + ch) * OH + oy) * OW + ox;
        const float add = (!GRAD && bias != nullptr) ? bias[ch] : 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) if (oy + i / 4 < OH && ox + i % 4 < OW)
        {
            if (GRAD) L[i / 4 * OW + i % 4] += y[i];
            else L[i / 4 * OW + i % 4] = y[i] + add;
        }
    }
}

__global__ void __launch_bounds__(288, 1) CV2D_3x3(const float* __restrict__ X, const float* __restrict__ K, const float* __restrict__ bias, float* __restrict__ Y, 
                     const int N, const int Cout, const int Cin, const int H, const int W, const int pad)
{
    wino_conv<false>(X, K, bias, Y, N, Cout, Cin, H, W, H + 2 * pad - 2, W + 2 * pad - 2, pad);
}

__global__ void __launch_bounds__(288, 1) CV2D_GradInput_3x3(const float* __restrict__ dY, const float* __restrict__ K, float* __restrict__ dX,
                               const int batch, const int out, const int inp, const int a, const int b, const int outR, const int outC, const int pad)
{
    wino_conv<true>(dY, K, nullptr, dX, batch, inp, out, outR, outC, a, b, 2 - pad);
}

__global__ void __launch_bounds__(288, 1) GV2D_3x3(const float* __restrict__ X, const float* __restrict__ dZ, float* __restrict__ dK, float* __restrict__ dB, const int batch,
                     const int out, const int in, const int a, const int b, const int pad, const int split_size)
{
    __shared__ __align__(16) float s[6][1736];
    const int tid = threadIdx.x;
    const int f = tid / 8, row = tid / 2 % 4, col = tid % 2;
    const int OH = a + 2 * pad - 2, OW = b + 2 * pad - 2;
    const int TH = (OH + 3) / 4, TW = (OW + 3) / 4;
    const int ic0 = blockIdx.x * 16, oc0 = blockIdx.y * 32;
    const int start = blockIdx.z * split_size * 6;
    const int end = min(start + split_size * 6, batch * TH * TW);

    const bool is_data = tid >= 160 && tid < 256;
    const bool is_grad = tid >= 32 && tid < 128;
    const int w = is_data ? tid - 160 : tid - 32;
    const int k_id = w % 6;
    const int ch = is_data ? ic0 + w / 6 : oc0 + w / 6 * 2;

    float v[36];
    float sum0 = 0.0f, sum1 = 0.0f;
    auto fetch = [&](const int tile)
    {
        const int n = tile / TW / TH, ty = tile / TW % TH * 4, tx = tile % TW * 4;
        if (is_data)
        {
            const int y0 = ty - pad, x0 = tx - pad;
            const float* J = X + (long long)(((unsigned long long)n * in + ch) * a + y0) * b + x0;
            #pragma unroll
            for (int i = 0; i < 6; ++i)
            {
                const bool in_y = tile < end && ch < in && y0 + i >= 0 && y0 + i < a;
                #pragma unroll
                for (int j = 0; j < 6; ++j) v[i * 6 + j] = (in_y && x0 + j >= 0 && x0 + j < b) ? J[i * b + j] : 0.0f;
            }
        }
        else if (is_grad)
        {
            #pragma unroll
            for (int m = 0; m < 2; ++m)
            {
                const float* J = dZ + (((unsigned long long)n * out + ch + m) * OH + ty) * OW + tx;
                #pragma unroll
                for (int i = 0; i < 16; ++i) v[m * 16 + i] = (tile < end && ch + m < out && ty + i / 4 < OH && tx + i % 4 < OW) ? J[i / 4 * OW + i % 4] : 0.0f;
            }
        }
    };
    auto stage = [&]()
    {
        if (is_data)
        {
            wino_data(v);
            #pragma unroll
            for (int i = 0; i < 36; ++i) s[k_id][i * 48 + 32 + w / 6] = v[i];
        }
        else if (is_grad)
        {
            float h[2][24];
            #pragma unroll
            for (int i = 0; i < 16; ++i)
            {
                sum0 += v[i];
                sum1 += v[16 + i];
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i) wino_A(v[m * 16 + i], v[m * 16 + i + 4], v[m * 16 + i + 8], v[m * 16 + i + 12], h[m] + i, 4);
            }
            #pragma unroll
            for (int i = 0; i < 6; ++i)
            {
                float u[2][6];
                wino_A(h[0][i * 4], h[0][i * 4 + 1], h[0][i * 4 + 2], h[0][i * 4 + 3], u[0], 1);
                wino_A(h[1][i * 4], h[1][i * 4 + 1], h[1][i * 4 + 2], h[1][i * 4 + 3], u[1], 1);
                #pragma unroll
                for (int j = 0; j < 6; ++j) *(float2*)&s[k_id][(i * 6 + j) * 48 + w / 6 * 2] = make_float2(u[0][j], u[1][j]);
            }
        }
    };

    float acc[8][8] = {};
    fetch(start + k_id);
    for (int k0 = start; k0 < end; k0 += 6)
    {
        stage();
        __syncthreads();
        if (k0 + 6 < end) fetch(k0 + 6 + k_id);
        wino_accumulate(s, f, row, col, end - k0, acc);
        __syncthreads();
    }
    if (is_grad && ic0 == 0)
    {
        if (ch < out) atomicAdd(&dB[ch], sum0);
        if (ch + 1 < out) atomicAdd(&dB[ch + 1], sum1);
    }

    float (*r)[16][16] = (float (*)[16][16])s;
    #pragma unroll
    for (int p = 0; p < 2; ++p)
    {
        if (p) __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            *(float4*)&r[f][row * 4 + i][col * 4] = make_float4(acc[p * 4 + i][0], acc[p * 4 + i][1], acc[p * 4 + i][2], acc[p * 4 + i][3]);
            *(float4*)&r[f][row * 4 + i][col * 4 + 8] = make_float4(acc[p * 4 + i][4], acc[p * 4 + i][5], acc[p * 4 + i][6], acc[p * 4 + i][7]);
        }
        __syncthreads();
        const int oc = oc0 + p * 16 + tid / 16, ic = ic0 + tid % 16;
        if (tid >= 256 || ic >= in || oc >= out) continue;
        float v[36], h[18], g[9];
        #pragma unroll
        for (int i = 0; i < 36; ++i) v[i] = r[i][tid / 16][tid % 16];
        #pragma unroll
        for (int i = 0; i < 6; ++i) wino_GT(v + i, 6, h[i], h[i + 6], h[i + 12]);
        #pragma unroll
        for (int i = 0; i < 3; ++i) wino_GT(h + i * 6, 1, g[i * 3], g[i * 3 + 1], g[i * 3 + 2]);
        #pragma unroll
        for (int i = 0; i < 9; ++i) atomicAdd(&dK[((unsigned long long)oc * in + ic) * 9 + i], g[i]);
    }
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
                        unsigned long long inp_idx = (((unsigned long long)b * inp_channels + ic) * inp_h + in_row) * inp_w + in_col;
                        unsigned long long weight_idx = (((unsigned long long)oc * inp_channels + ic) * kernel_h + kh) * kernel_w + kw;
                        sum += input[inp_idx] * weights[weight_idx];
                    }
                }
            }
        }
    }
    
    if (bias != nullptr) {
        sum += bias[oc];
    }
    
    unsigned long long out_idx = (((unsigned long long)b * out_channels + oc) * out_h + row) * out_w + col;
    output[out_idx] = sum;
}

__global__ void GVT2D(const float* __restrict__ input,const float* __restrict__ grad_output,float* __restrict__ grad_weights,
                      const int batch, const int out_channels, const int inp_channels,const int inp_h, const int inp_w,
                      const int kernel_h, const int kernel_w,const int pad, const int stride)
{
    const int out_h = (inp_h - 1) * stride - 2 * pad + kernel_h;
    const int out_w = (inp_w - 1) * stride - 2 * pad + kernel_w;
    const int oc  = blockIdx.x;
    if (oc >= out_channels) return;
    const int tid = threadIdx.x;
    const unsigned long long inner = (unsigned long long)inp_channels * kernel_h * kernel_w;
    const unsigned long long spatial = (unsigned long long)batch * inp_h * inp_w;

    for (unsigned long long w = tid; w < inner; w += blockDim.x)
    {
        const int ic = (int)(w / ((unsigned long long)kernel_h * kernel_w));
        const int kh = (int)((w % ((unsigned long long)kernel_h * kernel_w)) / kernel_w);
        const int kw = (int)(w % kernel_w);

        float sum = 0.0f;

        for (unsigned long long i = 0; i < spatial; i++)
        {
            const int b      = (int)(i / ((unsigned long long)inp_h * inp_w));
            const int in_row = (int)((i % ((unsigned long long)inp_h * inp_w)) / inp_w);
            const int in_col = (int)(i % inp_w);

            const int out_row = in_row * stride - pad + kh;
            const int out_col = in_col * stride - pad + kw;

            if (out_row >= 0 && out_row < out_h && out_col >= 0 && out_col < out_w)
            {
                const unsigned long long inp_idx  = (((unsigned long long)b * inp_channels + ic) * inp_h + in_row) * inp_w + in_col;
                const unsigned long long grad_idx = (((unsigned long long)b * out_channels + oc) * out_h + out_row) * out_w + out_col;
                sum += input[inp_idx] * grad_output[grad_idx];
            }
        }

        const unsigned long long weight_idx = (((unsigned long long)oc * inp_channels + ic) * kernel_h + kh) * kernel_w + kw;
        grad_weights[weight_idx] += sum;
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
                    unsigned long long grad_idx = (((unsigned long long)b * out_channels + oc) * out_h + out_row) * out_w + out_col;
                    unsigned long long weight_idx = (((unsigned long long)oc * inp_channels + ic) * kernel_h + kh) * kernel_w + kw;
                    sum += grad_output[grad_idx] * weights[weight_idx];
                }
            }
        }
    }
    
    unsigned long long inp_idx = (((unsigned long long)b * inp_channels + ic) * inp_h + row) * inp_w + col;
    grad_input[inp_idx] += sum;
}

__device__ __forceinline__ unsigned long long inp_offset_2x2(const int n, const int inp_channels, const int inp_h, const int inp_w)
{
    const int hw = inp_h * inp_w;
    return (unsigned long long)(n / hw) * inp_channels * hw + n % hw;
}

__device__ __forceinline__ unsigned long long out_offset_2x2(const int n, const int out_channels, const int inp_h, const int inp_w)
{
    const int hw = inp_h * inp_w;
    const int rem = n % hw;
    return (unsigned long long)(n / hw) * out_channels * 4 * hw + (rem / inp_w) * 4 * inp_w + (rem % inp_w) * 2;
}

__device__ __forceinline__ void accumulate_2x2(const float (*s_A)[132], const float (*s_B)[132], const int row, const int col, float (*acc)[8])
{
    #pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        const float4 a0 = *(const float4*)&s_A[k][row * 4], a1 = *(const float4*)&s_A[k][row * 4 + 64];
        const float4 b0 = *(const float4*)&s_B[k][col * 4], b1 = *(const float4*)&s_B[k][col * 4 + 64];
        const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] += a[i] * b[j];
        }
    }
}

__global__ void __launch_bounds__(256, 2) CVT2D_2x2(const float* __restrict__ input, const float* __restrict__ weights, const float* __restrict__ bias, 
                      float* __restrict__ output, const int batch, const int out_channels, const int inp_channels, const int inp_h, const int inp_w)
{
    __shared__ float s_A[2][8][132];
    __shared__ float s_B[2][8][132];

    const int col = threadIdx.x;
    const int row = threadIdx.y;
    const int tid = row * blockDim.x + col;
    const int hw = inp_h * inp_w;
    const int total = batch * hw;
    const int n0 = blockIdx.x * 128;
    const int oc0 = blockIdx.y * 32;

    const int a_k = tid % 8, a_oc = tid / 8;
    const int b_k = tid / 32, b_n = tid % 32 * 4;
    const bool a_valid = oc0 + a_oc < out_channels;
    const bool b_valid = n0 + b_n < total;
    const float4* W = (const float4*)weights + (unsigned long long)(oc0 + a_oc) * inp_channels;
    const float* X = input + inp_offset_2x2(n0 + b_n, inp_channels, inp_h, inp_w);

    float4 w, x;
    auto fetch = [&](const int k0)
    {
        w = (a_valid && k0 + a_k < inp_channels) ? W[k0 + a_k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        x = (b_valid && k0 + b_k < inp_channels) ? *(const float4*)(X + (unsigned long long)(k0 + b_k) * hw) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };
    auto stage = [&](const int s)
    {
        *(float4*)&s_A[s][a_k][a_oc * 4] = w;
        *(float4*)&s_B[s][b_k][b_n] = x;
    };

    float acc[8][8] = {};
    const int rounds = (inp_channels + 7) / 8;
    fetch(0);
    stage(0);
    __syncthreads();
    for (int t = 0; t < rounds; ++t)
    {
        if (t + 1 < rounds) fetch((t + 1) * 8);
        accumulate_2x2(s_A[t % 2], s_B[t % 2], row, col, acc);
        if (t + 1 < rounds)
        {
            stage((t + 1) % 2);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; j += 4)
    {
        const int n = n0 + col * 4 + j * 16;
        if (n >= total) continue;
        const unsigned long long offset = out_offset_2x2(n, out_channels, inp_h, inp_w);
        #pragma unroll
        for (int i = 0; i < 8; i += 4)
        {
            const int oc = oc0 + row + i * 4;
            if (oc >= out_channels) continue;
            const float b = (bias != nullptr) ? bias[oc] : 0.0f;
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh)
            {
                const float* left = acc[i + kh * 2];
                const float* right = acc[i + kh * 2 + 1];
                float4* Y = (float4*)(output + offset + (unsigned long long)oc * 4 * hw + kh * 2 * inp_w);
                Y[0] = make_float4(left[j] + b, right[j] + b, left[j + 1] + b, right[j + 1] + b);
                Y[1] = make_float4(left[j + 2] + b, right[j + 2] + b, left[j + 3] + b, right[j + 3] + b);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) GVT2D_2x2(const float* __restrict__ input, const float* __restrict__ grad_output, float* __restrict__ grad_weights, float* __restrict__ grad_bias,
                      const int batch, const int out_channels, const int inp_channels, const int inp_h, const int inp_w, const int split_size)
{
    __shared__ float s_A[2][8][132];
    __shared__ float s_B[2][8][132];

    const int col = threadIdx.x;
    const int row = threadIdx.y;
    const int tid = row * blockDim.x + col;
    const int hw = inp_h * inp_w;
    const int total = batch * hw;
    const int ic0 = blockIdx.x * 128;
    const int oc0 = blockIdx.y * 32;
    const int start = blockIdx.z * split_size;
    const int end = min(start + split_size, (total + 7) / 8);

    const int a_n = tid % 4 * 2, a_kh = tid / 4 % 2, a_oc = tid / 8;
    const int b_n = tid % 2 * 4, b_ic = tid / 2;
    const bool a_valid = oc0 + a_oc < out_channels;
    const bool b_valid = ic0 + b_ic < inp_channels;

    float4 g, x;
    float bias_sum = 0.0f;
    auto fetch = [&](const int n0)
    {
        g = x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (a_valid && n0 + a_n < total) g = *(const float4*)(grad_output + out_offset_2x2(n0 + a_n, out_channels, inp_h, inp_w) + (unsigned long long)(oc0 + a_oc) * 4 * hw + a_kh * 2 * inp_w);
        if (b_valid && n0 + b_n < total) x = *(const float4*)(input + inp_offset_2x2(n0 + b_n, inp_channels, inp_h, inp_w) + (unsigned long long)(ic0 + b_ic) * hw);
    };
    auto stage = [&](const int s)
    {
        const int a = a_oc * 4 + a_kh * 2;
        *(float2*)&s_A[s][a_n][a] = make_float2(g.x, g.y);
        *(float2*)&s_A[s][a_n + 1][a] = make_float2(g.z, g.w);
        s_B[s][b_n][b_ic] = x.x;
        s_B[s][b_n + 1][b_ic] = x.y;
        s_B[s][b_n + 2][b_ic] = x.z;
        s_B[s][b_n + 3][b_ic] = x.w;
        if (ic0 == 0) bias_sum += g.x + g.y + g.z + g.w;
    };

    float acc[8][8] = {};
    fetch(start * 8);
    stage(0);
    __syncthreads();
    for (int t = start; t < end; ++t)
    {
        const int s = (t - start) % 2;
        if (t + 1 < end) fetch((t + 1) * 8);
        accumulate_2x2(s_A[s], s_B[s], row, col, acc);
        if (t + 1 < end)
        {
            stage(1 - s);
            __syncthreads();
        }
    }

    if (ic0 == 0 && a_valid) atomicAdd(&grad_bias[oc0 + a_oc], bias_sum);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const int oc = oc0 + row + i / 4 * 16;
        if (oc >= out_channels) continue;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const int ic = ic0 + col * 4 + j % 4 + j / 4 * 64;
            if (ic < inp_channels) atomicAdd(&grad_weights[((unsigned long long)oc * inp_channels + ic) * 4 + i % 4], acc[i][j]);
        }
    }
}

__global__ void __launch_bounds__(256, 2) CVT2D_GradInput_2x2(const float* __restrict__ grad_output, const float* __restrict__ weights, float* __restrict__ grad_input, 
                                const int batch, const int out_channels, const int inp_channels, const int inp_h, const int inp_w)
{
    __shared__ float s_A[2][8][132];
    __shared__ float s_B[2][8][132];

    const int col = threadIdx.x;
    const int row = threadIdx.y;
    const int tid = row * blockDim.x + col;
    const int hw = inp_h * inp_w;
    const int total = batch * hw;
    const int n0 = blockIdx.x * 128;
    const int ic0 = blockIdx.y * 128;

    const int k_oc = tid / 128, a_ic = tid % 128;
    const int b_kh = tid / 64 % 2, b_n = tid % 64 * 2;
    const bool a_valid = ic0 + a_ic < inp_channels;
    const bool b_valid = n0 + b_n < total;
    const float* G = grad_output + out_offset_2x2(n0 + b_n, out_channels, inp_h, inp_w) + b_kh * 2 * inp_w;

    float4 w, g;
    auto fetch = [&](const int oc0)
    {
        const int oc = oc0 + k_oc;
        w = (a_valid && oc < out_channels) ? ((const float4*)weights)[(unsigned long long)oc * inp_channels + ic0 + a_ic] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        g = (b_valid && oc < out_channels) ? *(const float4*)(G + (unsigned long long)oc * 4 * hw) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };
    auto stage = [&](const int s)
    {
        const int a = k_oc * 4;
        const int b = k_oc * 4 + b_kh * 2;
        s_A[s][a][a_ic] = w.x;
        s_A[s][a + 1][a_ic] = w.y;
        s_A[s][a + 2][a_ic] = w.z;
        s_A[s][a + 3][a_ic] = w.w;
        s_B[s][b][b_n] = g.x;
        s_B[s][b + 1][b_n] = g.y;
        s_B[s][b][b_n + 1] = g.z;
        s_B[s][b + 1][b_n + 1] = g.w;
    };

    float acc[8][8] = {};
    const int rounds = (out_channels + 1) / 2;
    fetch(0);
    stage(0);
    __syncthreads();
    for (int t = 0; t < rounds; ++t)
    {
        if (t + 1 < rounds) fetch((t + 1) * 2);
        accumulate_2x2(s_A[t % 2], s_B[t % 2], row, col, acc);
        if (t + 1 < rounds)
        {
            stage((t + 1) % 2);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; j += 4)
    {
        const int n = n0 + col * 4 + j * 16;
        if (n >= total) continue;
        const unsigned long long offset = inp_offset_2x2(n, inp_channels, inp_h, inp_w);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const int ic = ic0 + row * 4 + i % 4 + i / 4 * 64;
            if (ic >= inp_channels) continue;
            float4* dX = (float4*)(grad_input + offset + (unsigned long long)ic * hw);
            const float4 curr = *dX;
            *dX = make_float4(curr.x + acc[i][j], curr.y + acc[i][j + 1], curr.z + acc[i][j + 2], curr.w + acc[i][j + 3]);
        }
    }
}

__global__ void ReLU(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size){return;}
    const float val  = input[global_idx];
    if(val < 0){output[global_idx] = 0.0f;}
    else{output[global_idx] = val;}
} 

__global__ void deriv_ReLU(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_size) return;
    float mask = (input[idx] > 0.0f) ? 1.0f : 0.0f;
    grad_out[idx] += grad_in[idx] * mask;
}

__global__ void LeakyReLU(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size){return;}
    const float val  = input[global_idx];
    if(val < 0){output[global_idx] = 0.01f* input[global_idx];}
    else{output[global_idx] = val;}
} 

__global__ void deriv_LeakyReLU(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_size) return;
    float mask = (input[idx] < 0.0f) ? 0.01f : 1.0f;
    grad_out[idx] += grad_in[idx] * mask;
}

__global__ void SiLU(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size){return;}
    const float val  = input[global_idx];
    output[global_idx] = val *(1.0f / (1.0f + expf(-val)));
} 

__global__ void deriv_SiLU(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_size) return;
    const float x = input[global_idx];
    const float s = 1.0f / (1.0f + expf(-x));
    const float deriv = s * (1.0f + x * (1.0f - s));
    grad_out[global_idx] += grad_in[global_idx] * deriv;
}

__global__ void TaNH(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_size) return;
    output[global_idx] = tanhf(input[global_idx]);
}

__global__ void deriv_TaNH(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_size) return;
    const float t = tanhf(input[global_idx]);
    const float deriv = 1.0f - t * t;
    grad_out[global_idx] += grad_in[global_idx] * deriv;

}

__global__ void GeLU(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_size) return;
    const float x = input[global_idx];
    const float val = sqrtf(2.0f / PI) * (x + 0.044715f * x * x * x);
    const float tanh_val = tanhf(val);
    output[global_idx] = 0.5f * x * (1.0f + tanh_val);

}

__global__ void deriv_GeLU(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_size) return;
    const float x = input[global_idx];
    const float root = sqrtf(2.0f / PI);
    const float u = root * (x + 0.044715f * x * x * x);
    const float dU_dx = root * (1.0f + 0.134145f * x * x);
    const float tanh_u = tanhf(u);
    grad_out[global_idx] += (0.5f + 0.5f * tanh_u + 0.5f*x*(1.0f - tanh_u * tanh_u)*dU_dx)*grad_in[global_idx];
}

__global__ void Sigmoid(const float* __restrict__ input, float* __restrict__ output, const unsigned long long total_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_size) return;
    const float negexp = expf( -1.0f * input[global_idx]);
    output[global_idx] = 1.0f / (1.0f + negexp);

}

__global__ void deriv_Sigmoid(const float* __restrict__ input, const float* __restrict__ grad_in, float* __restrict__ grad_out, const unsigned long long total_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_size) return;
    const float s = 1.0f / (1.0f + expf(-input[global_idx]));
    const float deriv = s * (1.0f - s);
    grad_out[global_idx] += grad_in[global_idx] * deriv;


}

__global__ void CopynCrop(const float* __restrict__ X, float* __restrict__ Y, const int batch_size,
                          const int depth, const int a, const int b, const int c, const int d) // (a,b) -> (c,d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)batch_size * depth * c * d;
    if(global_idx >= total){return;}

    const int diff_row = (a - c) / 2;
    const int diff_col = (b - d) / 2;
    const unsigned long long cd = (unsigned long long)c * d;
    const unsigned long long ab = (unsigned long long)a * b;
    const unsigned long long batch = global_idx / ((unsigned long long)depth * cd);
    const unsigned long long matrix = (global_idx / cd) % depth;
    const unsigned long long temp = global_idx % cd; 
    const int outRow = (int)(temp / d);
    const int outCol = (int)(temp % d);
    const int xrow = outRow + diff_row;
    const int xcol = outCol + diff_col;
    if(xrow >= 0 && xrow < a && xcol >= 0 && xcol < b)
    {
        const unsigned long long xOffset = (batch * depth + matrix) * ab + (unsigned long long)xrow * b + xcol;
        Y[global_idx] = X[xOffset];
    }
    else Y[global_idx] = 0.0f;

}

__global__ void PaddingCrop(const float* __restrict__ X, float* __restrict__ Y, const int batch_size,const int depth, 
                            const int a, const int b, const int c, const int d) // (c,d)->(a,b)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long ab = (unsigned long long)a * b;
    const unsigned long long cd = (unsigned long long)c * d;
    if(global_idx >= (unsigned long long)batch_size * depth * ab){return;}

    const int diff_row = (a - c) / 2;
    const int diff_col = (b - d) / 2;
    const unsigned long long batch = global_idx / ((unsigned long long)depth * ab);
    const unsigned long long matrix = (global_idx / ab) % depth;
    const unsigned long long temp = global_idx % ab; 
    const int outRow = (int)(temp / b);
    const int outCol = (int)(temp % b);
    const int xrow = (outRow - diff_row);
    const int xcol = (outCol - diff_col);
    if(xrow >= 0 && xrow < c && xcol >= 0 && xcol < d){
    const unsigned long long xOffset = (batch * depth + matrix) * cd + (unsigned long long)xrow * d + xcol;
    Y[global_idx] += X[xOffset];}
}

__global__ void HeadifyColChannel(const float* __restrict__ input, float* __restrict__ output, const int batch, const int heads, const int seq, const int head_dim, const int flag)
{
    const unsigned long long total = (unsigned long long)batch * heads * seq * head_dim;
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const unsigned long long d = idx % head_dim;
    const unsigned long long s = (idx / head_dim) % seq;
    const unsigned long long h = (idx / ((unsigned long long)head_dim * seq)) % heads;
    const unsigned long long b = idx / ((unsigned long long)head_dim * seq * heads);
    const unsigned long long embed = (unsigned long long)heads * head_dim;
    const unsigned long long headified_idx = b * ((unsigned long long)heads * seq * head_dim) + h * ((unsigned long long)seq * head_dim) + s * head_dim + d;
    const unsigned long long flat_idx      = b * ((unsigned long long)seq * embed)            + s * embed                                + h * head_dim + d;

    if (flag == 0) 
    {
        output[headified_idx] = input[flat_idx];
        return;
    }

    if (flag == 1)  
    {
        output[flat_idx] += input[headified_idx];
        return;
    }
    if (flag == 2) 
    {
        output[flat_idx] = input[headified_idx];
        return;
    }
    if (flag == 3)
    {
        output[headified_idx] += input[flat_idx];
        return;
    }
}

__global__ void FusedCropConcatKernel(const float* __restrict__ X1, const float* __restrict__ X2, float* __restrict__ Y,
const int batch, const int c1, const int c2, const int a1, const int b1, const int a,  const int b, const bool broadcast2)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockDim.x * blockIdx.x;
    const unsigned long long total = (unsigned long long)batch * (c1 + c2) * a * b;
    if (idx >= total) return;

    const int outsize = a * b;
    const int batch_idx   = idx / ((unsigned long long)(c1 + c2) * outsize);
    const int channel_idx = (idx / outsize) % (c1 + c2);
    const int outRow = (idx % outsize) / b;
    const int outCol = (idx % outsize) % b;

    if (channel_idx < c1)
    {
        const int diff_row = (a1 - a) / 2;
        const int diff_col = (b1 - b) / 2;
        const int xrow = outRow + diff_row;
        const int xcol = outCol + diff_col;
        const unsigned long long gdx = (unsigned long long)batch_idx * c1 * a1 * b1 + (unsigned long long)channel_idx * a1 * b1 + xrow * b1 + xcol;
        const bool condition = (xrow >= 0 && xrow < a1 && xcol >= 0 && xcol < b1);
        Y[idx] = condition ? X1[gdx] : 0.0f;
    }

    else
    {
        const int c2_idx = channel_idx - c1;
        const int b2 = broadcast2 ? 0 : batch_idx;
        Y[idx] = X2[(unsigned long long)b2 * c2 * outsize + (unsigned long long)c2_idx * outsize + outRow * b + outCol];
    }
}

__global__ void FusedSplitUncropKernel( float* __restrict__ gradX1, float* __restrict__ gradX2, const float* __restrict__ gradY,
const int batch, const int c1, const int c2, const int a1, const int b1,const int a, const int b,const bool broadcast2)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockDim.x * blockIdx.x;
    const unsigned long long total = (unsigned long long)batch * (c1 + c2) * a * b;
    if (idx >= total) return;

    const int outsize = a * b;
    const int batch_idx   = idx / ((unsigned long long)(c1 + c2) * outsize);
    const int channel_idx = (idx / outsize) % (c1 + c2);
    const int outRow = (idx % outsize) / b;
    const int outCol = (idx % outsize) % b;
    const float g = gradY[idx];

    if (channel_idx < c1)
    {
        const int diff_row = (a1 - a) / 2;
        const int diff_col = (b1 - b) / 2;
        const int xrow = outRow + diff_row;
        const int xcol = outCol + diff_col;
        const bool condition =  (xrow >= 0 && xrow < a1 && xcol >= 0 && xcol < b1);
        const unsigned long long gdx = (unsigned long long)batch_idx * c1 * a1 * b1 + (unsigned long long)channel_idx * a1 * b1 + xrow * b1 + xcol; 
        if(condition) gradX1[gdx] += g;
    }

    else
    {
        const int c2_idx = channel_idx - c1;
        const int b2 = broadcast2 ? 0 : batch_idx;
        const unsigned long long dst = (unsigned long long)b2 * c2 * outsize + (unsigned long long)c2_idx * outsize + outRow * b + outCol;
        if(broadcast2) atomicAdd(&gradX2[dst], g);
        else gradX2[dst] += g;
    }
}

__global__ void Channel_Concat(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, const int batch, const int c1, const int c2, const int row, const int col)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long outsize = (unsigned long long)row * col;
    if(global_idx >= (unsigned long long)batch * (c1 + c2) * outsize) return;
    const unsigned long long batch_idx = global_idx / ((unsigned long long)(c1 + c2) * outsize);
    const unsigned long long channel_idx = (global_idx / outsize) % (c1 + c2);
    const unsigned long long outRow = (global_idx % outsize) / col;
    const unsigned long long outCol = (global_idx % outsize) % col;
    if(channel_idx < (unsigned long long)c1) C[global_idx] = A[(batch_idx * c1 + channel_idx) * outsize + outRow * col + outCol];
    else C[global_idx] = B[(batch_idx * c2 + (channel_idx - c1)) * outsize + outRow * col + outCol];
}

__global__ void Channel_Split(float* __restrict__ A, float* __restrict__ B, const float* __restrict__ C, const int batch, const int c1, const int c2, const int row, const int col)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long outsize = (unsigned long long)row * col;
    if(global_idx >= (unsigned long long)batch * (c1 + c2) * outsize) return;
    const unsigned long long batch_idx = global_idx / ((unsigned long long)(c1 + c2) * outsize);
    const unsigned long long channel_idx = (global_idx / outsize) % (c1 + c2);
    const unsigned long long outRow = (global_idx % outsize) / col;
    const unsigned long long outCol = (global_idx % outsize) % col;
    if(channel_idx < (unsigned long long)c1) A[(batch_idx * c1 + channel_idx) * outsize + outRow * col + outCol] += C[global_idx];
    else  B[(batch_idx * c2 + (channel_idx - c1)) * outsize + outRow * col + outCol] += C[global_idx];
}

__global__ void Column_Concat(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, const int batch, const int channel, const int row, const int c1, const int c2)
{
    const unsigned long long global_idx =  threadIdx.x + (unsigned long long)blockDim.x * blockIdx.x;
    const int cols = c1 + c2;
    if(global_idx >= (unsigned long long)batch * channel * row * cols) return;
    const unsigned long long line = global_idx / cols;
    const int col = global_idx % cols;
    if(col < c1) C[global_idx] = A[line * c1 + col];
    else C[global_idx] = B[line * c2 + (col - c1)];
}

__global__ void Column_Split(float* __restrict__ A, float* __restrict__ B, const float* __restrict__ C, const int batch, const int channel, const int row, const int c1, const int c2)
{
    const unsigned long long global_idx =  threadIdx.x + (unsigned long long)blockDim.x * blockIdx.x;
    const int cols = c1 + c2;
    if(global_idx >= (unsigned long long)batch * channel * row * cols) return;
    const unsigned long long line = global_idx / cols;
    const int col = global_idx % cols;
    if(col < c1) A[line * c1 + col] += C[global_idx];
    else B[line * c2 + (col - c1)] += C[global_idx];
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

__global__ void Row_Concat(const float* __restrict__ A, float* __restrict__ B, const int batch, const int channel,
                           const int a_row, const int col, const int total_row, const int row_offset)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockDim.x * blockIdx.x;
    const unsigned long long A_size = (unsigned long long)batch * channel * a_row * col;
    if (idx >= A_size) return;

    const int c = idx % col, rem1 = idx / col, r = rem1 % a_row;
    const int rem2 = rem1 / a_row, ch = rem2 % channel, b = rem2 / channel;
    const unsigned long long B_idx = (unsigned long long)b * channel * total_row * col + (unsigned long long)ch * total_row * col +
    (unsigned long long)(r + row_offset) * col + c;

    B[B_idx] = A[idx];
}

__global__ void Row_Split(const float* __restrict__ dB, float* __restrict__ dA, const int batch, const int channel,
                          const int a_row, const int col, const int total_row, const int row_offset)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockDim.x * blockIdx.x;
    const unsigned long long dA_size = (unsigned long long)batch * channel * a_row * col;
    if (idx >= dA_size) return;

    const int c = idx % col, rem1 = idx / col, r = rem1 % a_row;
    const int rem2 = rem1 / a_row, ch = rem2 % channel, b = rem2 / channel;
    const unsigned long long dB_idx = (unsigned long long)b * channel * total_row * col + (unsigned long long)ch * total_row * col +
    (unsigned long long)(r + row_offset) * col + c;

    dA[idx] += dB[dB_idx];
}

__global__ void SumSquared(double* __restrict__ scale, const float* __restrict__ grad, const unsigned long long total_size)
{
    __shared__ double smem[32];
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    double val = 0.0;
    if (idx < total_size)
    {
        double dg = (double)grad[idx];
        val = dg * dg;
    }

    unsigned int mask = __activemask();
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(mask, val, off);

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nWarps = (blockDim.x + 31) >> 5;
    if (lane == 0) smem[wid] = val;
    __syncthreads();

    if (threadIdx.x == 0)
    {
        double block_sum = 0.0;
        for (int w = 0; w < nWarps; ++w) block_sum += smem[w];
        atomicAddDouble(scale, block_sum);
    }
}

__global__ void ScaleSameAccumulate(float* __restrict__ output, const float* __restrict__ input, const float scale, const unsigned long long total_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_size) return;
    output[global_idx] = scale * output[global_idx] + input[global_idx];
}

__global__ void ns5_combine_kernel(const float* __restrict__ X, const float* __restrict__ AX, const float* __restrict__ A2X, float* __restrict__ out, const unsigned long long total, const float a, const float b, const float c)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    out[idx] = a * X[idx] + b * AX[idx] + c * A2X[idx];
}

void MuonUpdate(float* __restrict__ output, const float* __restrict__ grad, float* __restrict__ b_t, float* __restrict__ O_t, const float mew, const float lr, const int H, const int W)
{
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long tot = (unsigned long long)H * W;
    const unsigned long long bpg = (tot + tpb - 1) / tpb;
    ScaleSameAccumulate<<<bpg, tpb>>>(b_t, grad, mew, tot); // B_t = B_t-1 * mew + G_t
    if (H <= 1 || W <= 1)
    {
        SGDUpdate<<<bpg, tpb>>>(output, b_t, tot, lr);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) printf("MuonUpdate error: %s\n", cudaGetErrorString(err));
        return;
    }

    double* d_norm = nullptr;
    cudaMalloc(&d_norm, sizeof(double));
    cudaMemset(d_norm, 0, sizeof(double));
    SumSquared<<<bpg, tpb>>>(d_norm, b_t, tot);
    double h_norm_sq = 0.0;
    cudaMemcpy(&h_norm_sq, d_norm, sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(d_norm);
    const float inv_norm = 1.0f / (sqrtf((float)h_norm_sq) + 1e-7f);

    const bool transpose_tall = (H > W);
    const int r = transpose_tall ? W : H;
    const int c = transpose_tall ? H : W;

    float *X = nullptr, *A = nullptr, *A2 = nullptr, *AX = nullptr, *A2X = nullptr;
    cudaMalloc(&X, tot * sizeof(float));
    cudaMalloc(&A, (unsigned long long)r * r * sizeof(float));
    cudaMalloc(&A2, (unsigned long long)r * r * sizeof(float));
    cudaMalloc(&AX, tot * sizeof(float));
    cudaMalloc(&A2X, tot * sizeof(float));

    if (transpose_tall)
    {
        transpose<<<bpg, tpb>>>(b_t, X, 1, 1, H, W, 0);
        ScaleValue(X, inv_norm, tot);
    }
    else Scale_Write<<<bpg, tpb>>>(b_t, X, tot, inv_norm);

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid_rr((r + BLOCK_SIZE - 1) / BLOCK_SIZE, (r + BLOCK_SIZE - 1) / BLOCK_SIZE, 1);
    dim3 grid_rc((c + BLOCK_SIZE - 1) / BLOCK_SIZE, (r + BLOCK_SIZE - 1) / BLOCK_SIZE, 1);

    constexpr float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    for (int step = 0; step < 5; ++step)
    {
        bcmmABT<<<grid_rr, block>>>(X, X, A, 1, 1, r, c, r, 0, 3, 3, 3);
        bcmm<<<grid_rr, block>>>(A, A, A2, 1, 1, r, r, r, 0, 3, 3, 3);
        bcmm<<<grid_rc, block>>>(A, X, AX, 1, 1, r, r, c, 0, 3, 3, 3);
        bcmm<<<grid_rc, block>>>(A2, X, A2X, 1, 1, r, r, c, 0, 3, 3, 3);
        ns5_combine_kernel<<<bpg, tpb>>>(X, AX, A2X, O_t, tot, ns_a, ns_b, ns_c);
        Write<<<bpg, tpb>>>(O_t, X, tot);
    }

    if (transpose_tall) transpose<<<bpg, tpb>>>(X, O_t, 1, 1, r, c, 0);
    else Write<<<bpg, tpb>>>(X, O_t, tot);

    cudaFree(X); cudaFree(A); cudaFree(A2); cudaFree(AX); cudaFree(A2X);
    SGDUpdate<<<bpg, tpb>>>(output, O_t, tot, lr);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) printf("MuonUpdate error: %s\n", cudaGetErrorString(err));
}

__global__ void SGDUpdate(float* __restrict__ output, const float* __restrict__ grad, const unsigned long long total_size, const float lr)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size){return;}
    output[global_idx] -= lr * grad[global_idx];
}

__global__ void AdamUpdate(float* __restrict__ output, const float* __restrict__ grad, const unsigned long long total_size, const int t, float* __restrict__ m, float* __restrict__ v,
                           const float b1, const float b2, const float epsilon, const float lr)
{

    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size){return;}
    const int step = (t > 0) ? t : 1;
    const float g = grad[global_idx];
    m[global_idx] = b1 * m[global_idx] + (1.0f - b1) * g;
    v[global_idx] = b2 * v[global_idx] + (1.0f - b2) * g * g;
    const float m_hat = m[global_idx] / (1.0f - powf(b1, step));
    const float v_hat = v[global_idx] / (1.0f - powf(b2, step));
    const float v_hat_scale = sqrtf(v_hat);
    output[global_idx] -= lr * m_hat / (v_hat_scale + epsilon);
}

__global__ void AdamWUpdate(float* __restrict__ output, const float* __restrict__ grad, const unsigned long long total_size, const int t, float* __restrict__ m, float* __restrict__ v,
                           const float b1, const float b2, const float epsilon, const float lambda, const float lr){

    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size){return;}
    const int step = (t > 0) ? t : 1;
    const float g = grad[global_idx];
    m[global_idx] = b1 * m[global_idx] + (1.0f - b1) * g;
    v[global_idx] = b2 * v[global_idx] + (1.0f - b2) * g * g;
    const float m_hat = m[global_idx] / (1.0f - powf(b1, step));
    const float v_hat = v[global_idx] / (1.0f - powf(b2, step));
    const float v_hat_scale = sqrtf(v_hat);
    output[global_idx] -= lr * ((m_hat / (v_hat_scale + epsilon)) + lambda * output[global_idx]);
}

__global__ void KeyPrepareUpdate(float* __restrict__ embed_grad, const float* __restrict__ input_grad, const int* __restrict__ keys, const int clen, const int max_clen, const int vocab, const int embed_dim, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= total) return;

    const unsigned long long per_batch = (unsigned long long)clen * embed_dim;
    const unsigned int b_idx = idx / per_batch;
    const unsigned long long rem = idx % per_batch;
    const unsigned int c_idx = rem / embed_dim;
    const unsigned int d_idx = rem % embed_dim;

    const int key = keys[b_idx * max_clen + c_idx];
    if (key < 0 || key >= vocab) return;   // guards any stray out-of-range index

    atomicAdd(&embed_grad[key * embed_dim + d_idx], input_grad[idx]);
};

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
    const unsigned long long total_rows = (unsigned long long)batch * channels * rows;
    float sum = 0.0f;
    for (unsigned long long i = tid; i < total_rows; i += blockDim.x){sum += X[i * columns + col];}
    sum = warpReduceSum(sum);
    __shared__ float shared_sums[BLOCK_SIZE];
    int lane = tid % BLOCK_SIZE;
    int wid = tid / BLOCK_SIZE;

    if (lane == 0) shared_sums[wid] = sum;
    __syncthreads();
    if (wid == 0)
    {
        const int nWarps = (blockDim.x + BLOCK_SIZE - 1) / BLOCK_SIZE;
        sum = (tid < nWarps) ? shared_sums[lane] : 0.0f;
        sum = warpReduceSum(sum);
        if (tid == 0){atomicAdd(&Y[col], sum * scale);}
    }
}

__global__ void BCumAdd(float* __restrict__ X, const float* __restrict__ Y, int batch, int channels, int rows, int columns)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= (unsigned long long)batch * channels * rows) return;
    const unsigned long long base_offset = idx * columns;
    for(int i = 0; i < columns; ++i){X[base_offset + i] += Y[i];}
}

__global__ void broadcast_add_general(const float* __restrict__ X, const float* __restrict__ bias, float* __restrict__ output, 
                                      const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; 
    const unsigned long long output_size = (unsigned long long)a * b;
    if(global_idx >= (unsigned long long)batch_size * channels * output_size) return;
    
    const unsigned long long batch_idx = global_idx / ((unsigned long long)channels * output_size);
    const unsigned long long channel_idx = (global_idx / output_size) % channels;
    const unsigned long long spatial_idx = global_idx % output_size;
    const int row = (int)(spatial_idx / b);
    const int col = (int)(spatial_idx % b);
    
    // Map to B's spatial dimensions (with broadcasting)
    const int b_row = (c == 1) ? 0 : (row * c / a);  // If c=1, always use row 0
    const int b_col = (d == 1) ? 0 : (col * d / b);  // If d=1, always use col 0
    const unsigned long long b_idx = (batch_idx * channels + channel_idx) * ((unsigned long long)c * d) + (unsigned long long)b_row * d + b_col;
    
    output[global_idx] = X[global_idx] + bias[b_idx];
}

__global__ void broadcast_add_backward(const float* __restrict__ grad_out, float* __restrict__ grad_B, const int batch_size, 
                                       const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long B_size = (unsigned long long)c * d;
    if(global_idx >= (unsigned long long)batch_size * channels * B_size) return;
    
    const unsigned long long batch_idx = global_idx / ((unsigned long long)channels * B_size);
    const unsigned long long channel_idx = (global_idx / B_size) % channels;
    const unsigned long long b_spatial_idx = global_idx % B_size;
    const int b_row = (int)(b_spatial_idx / d);
    const int b_col = (int)(b_spatial_idx % d);
    const int row_start = (c == 1) ? 0 : (b_row * a + c - 1) / c;
    const int row_end   = (c == 1) ? a : ((b_row + 1) * a + c - 1) / c;
    const int col_start = (d == 1) ? 0 : (b_col * b + d - 1) / d;
    const int col_end   = (d == 1) ? b : ((b_col + 1) * b + d - 1) / d;
    const unsigned long long ab = (unsigned long long)a * b;
    const unsigned long long base = (batch_idx * channels + channel_idx) * ab;
    
    float sum = 0.0f;
    for(int a_row = row_start; a_row < row_end; ++a_row) {
        for(int a_col = col_start; a_col < col_end; ++a_col) {
            sum += grad_out[base + (unsigned long long)a_row * b + a_col];
        }
    }
    
    grad_B[global_idx] += sum;
}

__global__ void broadcast_mul_general(const float* __restrict__ X, const float* __restrict__ bias, float* __restrict__ output, 
                                      const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; 
    const unsigned long long output_size = (unsigned long long)a * b;
    if(global_idx >= (unsigned long long)batch_size * channels * output_size) return;
    
    const unsigned long long batch_idx = global_idx / ((unsigned long long)channels * output_size);
    const unsigned long long channel_idx = (global_idx / output_size) % channels;
    const unsigned long long spatial_idx = global_idx % output_size;
    const int row = (int)(spatial_idx / b);
    const int col = (int)(spatial_idx % b);
    const int b_row = (c == 1) ? 0 : (row * c / a);  // If c=1, always use row 0
    const int b_col = (d == 1) ? 0 : (col * d / b);  // If d=1, always use col 0
    const unsigned long long b_idx = (batch_idx * channels + channel_idx) * ((unsigned long long)c * d) + (unsigned long long)b_row * d + b_col;
    
    output[global_idx] = X[global_idx] * bias[b_idx];
}

__global__ void broadcast_mul_backward_X(const float* __restrict__ grad_out, const float* __restrict__ bias, float* __restrict__ grad_X,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long output_size = (unsigned long long)a * b;
    if(global_idx >= (unsigned long long)batch_size * channels * output_size) return;

    const unsigned long long batch_idx = global_idx / ((unsigned long long)channels * output_size);
    const unsigned long long channel_idx = (global_idx / output_size) % channels;
    const unsigned long long spatial_idx = global_idx % output_size;
    const int row = (int)(spatial_idx / b);
    const int col = (int)(spatial_idx % b);
    const int b_row = (c == 1) ? 0 : (row * c / a);
    const int b_col = (d == 1) ? 0 : (col * d / b);
    const unsigned long long b_idx = (batch_idx * channels + channel_idx) * ((unsigned long long)c * d) + (unsigned long long)b_row * d + b_col;

    grad_X[global_idx] += grad_out[global_idx] * bias[b_idx];
}

__global__ void broadcast_mul_backward_B(const float* __restrict__ grad_out, const float* __restrict__ X, float* __restrict__ grad_B,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long B_size = (unsigned long long)c * d;
    if(global_idx >= (unsigned long long)batch_size * channels * B_size) return;

    const unsigned long long batch_idx = global_idx / ((unsigned long long)channels * B_size);
    const unsigned long long channel_idx = (global_idx / B_size) % channels;
    const unsigned long long b_spatial_idx = global_idx % B_size;
    const int b_row = (int)(b_spatial_idx / d);
    const int b_col = (int)(b_spatial_idx % d);
    const int row_start = (c == 1) ? 0 : (b_row * a + c - 1) / c;
    const int row_end   = (c == 1) ? a : ((b_row + 1) * a + c - 1) / c;
    const int col_start = (d == 1) ? 0 : (b_col * b + d - 1) / d;
    const int col_end   = (d == 1) ? b : ((b_col + 1) * b + d - 1) / d;
    const unsigned long long ab = (unsigned long long)a * b;
    const unsigned long long base = (batch_idx * channels + channel_idx) * ab;

    float sum = 0.0f;
    for(int a_row = row_start; a_row < row_end; ++a_row) {
        for(int a_col = col_start; a_col < col_end; ++a_col) {
            const unsigned long long out_idx = base + (unsigned long long)a_row * b + a_col;
            sum += grad_out[out_idx] * X[out_idx];
        }
    }

    grad_B[global_idx] += sum;
}


__global__ void broadcast_div_general(const float* __restrict__ X, const float* __restrict__ bias, float* __restrict__ output, 
                                      const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; 
    const unsigned long long output_size = (unsigned long long)a * b;
    if(global_idx >= (unsigned long long)batch_size * channels * output_size) return;
    
    const unsigned long long batch_idx = global_idx / ((unsigned long long)channels * output_size);
    const unsigned long long channel_idx = (global_idx / output_size) % channels;
    const unsigned long long spatial_idx = global_idx % output_size;
    const int row = (int)(spatial_idx / b);
    const int col = (int)(spatial_idx % b);
    const int b_row = (c == 1) ? 0 : (row * c / a);  // If c=1, always use row 0
    const int b_col = (d == 1) ? 0 : (col * d / b);  // If d=1, always use col 0
    const unsigned long long b_idx = (batch_idx * channels + channel_idx) * ((unsigned long long)c * d) + (unsigned long long)b_row * d + b_col;
    
    output[global_idx] = X[global_idx] / bias[b_idx];
}

__global__ void broadcast_div_backward_X(const float* __restrict__ grad_out, const float* __restrict__ bias, float* __restrict__ grad_X,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long output_size = (unsigned long long)a * b;
    if(global_idx >= (unsigned long long)batch_size * channels * output_size) return;

    const unsigned long long batch_idx = global_idx / ((unsigned long long)channels * output_size);
    const unsigned long long channel_idx = (global_idx / output_size) % channels;
    const unsigned long long spatial_idx = global_idx % output_size;
    const int row = (int)(spatial_idx / b);
    const int col = (int)(spatial_idx % b);
    const int b_row = (c == 1) ? 0 : (row * c / a);
    const int b_col = (d == 1) ? 0 : (col * d / b);
    const unsigned long long b_idx = (batch_idx * channels + channel_idx) * ((unsigned long long)c * d) + (unsigned long long)b_row * d + b_col;

    grad_X[global_idx] += grad_out[global_idx]  /  bias[b_idx];
}

__global__ void broadcast_div_backward_B(const float* __restrict__ grad_out, const float* __restrict__ X, const float* __restrict__ B, float* __restrict__ grad_B,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long B_size = (unsigned long long)c * d;
    if(global_idx >= (unsigned long long)batch_size * channels * B_size) return;

    const unsigned long long batch_idx = global_idx / ((unsigned long long)channels * B_size);
    const unsigned long long channel_idx = (global_idx / B_size) % channels;
    const unsigned long long b_spatial_idx = global_idx % B_size;
    const int b_row = (int)(b_spatial_idx / d);
    const int b_col = (int)(b_spatial_idx % d);
    const int row_start = (c == 1) ? 0 : (b_row * a + c - 1) / c;
    const int row_end   = (c == 1) ? a : ((b_row + 1) * a + c - 1) / c;
    const int col_start = (d == 1) ? 0 : (b_col * b + d - 1) / d;
    const int col_end   = (d == 1) ? b : ((b_col + 1) * b + d - 1) / d;
    const unsigned long long ab = (unsigned long long)a * b;
    const unsigned long long base = (batch_idx * channels + channel_idx) * ab;
    const float b_sq = B[global_idx] * B[global_idx];

    float sum = 0.0f;
    for(int a_row = row_start; a_row < row_end; ++a_row) {
    for(int a_col = col_start; a_col < col_end; ++a_col) {
        const unsigned long long out_idx = base + (unsigned long long)a_row * b + a_col;
            sum -= (grad_out[out_idx] * X[out_idx] / b_sq);
        }
    }

    grad_B[global_idx] += sum;
}

__global__ void broadcast_div_left_general(const float* __restrict__ num, const float* __restrict__ den, float* __restrict__ output, 
                                      const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; 
    const unsigned long long output_size = (unsigned long long)a * b;
    if(global_idx >= (unsigned long long)batch_size * channels * output_size) return;
    
    const unsigned long long batch_idx = global_idx / ((unsigned long long)channels * output_size);
    const unsigned long long channel_idx = (global_idx / output_size) % channels;
    const unsigned long long spatial_idx = global_idx % output_size;
    const int row = (int)(spatial_idx / b);
    const int col = (int)(spatial_idx % b);
    const int b_row = (c == 1) ? 0 : (row * c / a);
    const int b_col = (d == 1) ? 0 : (col * d / b);
    const unsigned long long n_idx = (batch_idx * channels + channel_idx) * ((unsigned long long)c * d) + (unsigned long long)b_row * d + b_col;
    
    output[global_idx] = num[n_idx] / den[global_idx];
}

__global__ void broadcast_div_left_backward_den(const float* __restrict__ grad_out, const float* __restrict__ num, const float* __restrict__ den, float* __restrict__ grad_den,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long output_size = (unsigned long long)a * b;
    if(global_idx >= (unsigned long long)batch_size * channels * output_size) return;

    const unsigned long long batch_idx = global_idx / ((unsigned long long)channels * output_size);
    const unsigned long long channel_idx = (global_idx / output_size) % channels;
    const unsigned long long spatial_idx = global_idx % output_size;
    const int row = (int)(spatial_idx / b);
    const int col = (int)(spatial_idx % b);
    const int b_row = (c == 1) ? 0 : (row * c / a);
    const int b_col = (d == 1) ? 0 : (col * d / b);
    const unsigned long long n_idx = (batch_idx * channels + channel_idx) * ((unsigned long long)c * d) + (unsigned long long)b_row * d + b_col;
    const float dv = den[global_idx];
    grad_den[global_idx] -= grad_out[global_idx] * num[n_idx] / (dv * dv);
}

__global__ void broadcast_div_left_backward_num(const float* __restrict__ grad_out, const float* __restrict__ den, float* __restrict__ grad_num,
                                          const int batch_size, const int channels, const int a, const int b, const int c, const int d)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long B_size = (unsigned long long)c * d;
    if(global_idx >= (unsigned long long)batch_size * channels * B_size) return;

    const unsigned long long batch_idx = global_idx / ((unsigned long long)channels * B_size);
    const unsigned long long channel_idx = (global_idx / B_size) % channels;
    const unsigned long long b_spatial_idx = global_idx % B_size;
    const int b_row = (int)(b_spatial_idx / d);
    const int b_col = (int)(b_spatial_idx % d);
    const int row_start = (c == 1) ? 0 : (b_row * a + c - 1) / c;
    const int row_end   = (c == 1) ? a : ((b_row + 1) * a + c - 1) / c;
    const int col_start = (d == 1) ? 0 : (b_col * b + d - 1) / d;
    const int col_end   = (d == 1) ? b : ((b_col + 1) * b + d - 1) / d;
    const unsigned long long ab = (unsigned long long)a * b;
    const unsigned long long base = (batch_idx * channels + channel_idx) * ab;

    float sum = 0.0f;
    for(int a_row = row_start; a_row < row_end; ++a_row) {
    for(int a_col = col_start; a_col < col_end; ++a_col) {
        const unsigned long long out_idx = base + (unsigned long long)a_row * b + a_col;
        sum += grad_out[out_idx] / den[out_idx];
    }}

    grad_num[global_idx] += sum;
}


__global__ void transpose(const float* __restrict__ X, float* __restrict__ output, const int batch_size, const int channels, 
                          const int row, const int col, const int indicator)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; 
    const unsigned long long input_size = (unsigned long long)row * col;
    const unsigned long long total_size = (unsigned long long)batch_size * channels * input_size;
    if (global_idx >= total_size) return;
    const unsigned long long bc_idx = global_idx / input_size;
    const unsigned long long inner = global_idx % input_size;
    const unsigned long long i = inner / col; 
    const unsigned long long j = inner % col;   
    const unsigned long long transposed = j * row + i;
    if (indicator == 0) output[bc_idx * input_size + transposed] = X[global_idx];
    else output[bc_idx * input_size + transposed] += X[global_idx];
}

__global__ void broadcast_channel_add(const float* __restrict__ X, const float* __restrict__ bias, float* __restrict__ output, 
    const unsigned int batch, const unsigned int channels, const unsigned int row, const unsigned int col)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; 
    const unsigned long long output_size = (unsigned long long)row * col;
    if(global_idx >= (unsigned long long)batch * channels * output_size){return;}
    const unsigned long long b_idx = global_idx / ((unsigned long long)channels * output_size); 
    const unsigned long long c_idx = (global_idx / output_size) % channels;
    output[global_idx] = X[global_idx] + bias[b_idx * channels + c_idx];
}

__global__ void Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    Y[idx] = X[idx];
}

__global__ void Scale_Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total, const float scale)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    Y[idx] = scale * X[idx];
}

__global__ void Scale_Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total, const float* scale, const bool divide)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    if(divide) Y[idx] = X[idx] / scale[0];
    else Y[idx] = X[idx] * scale[0];
}

__global__ void Scale_Write(const float* __restrict__ X, float* __restrict__ Y, const unsigned int batch, const unsigned long long total, const float* scale, const bool divide)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    const unsigned long long per_batch = total / batch;
    const unsigned int b = (unsigned int)(idx / per_batch);
    if(divide) Y[idx] = X[idx] / scale[b];
    else Y[idx] = X[idx] * scale[b];
}

__global__ void Scale_Write_Left(const float* __restrict__ num, const float* __restrict__ den, float* __restrict__ Y, const unsigned int num_batch, const unsigned int den_batch, const unsigned long long total)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    const unsigned int b = (num_batch == 1) ? 0u : (unsigned int)(idx / (total / den_batch));
    Y[idx] = num[b] / den[idx];
}

__global__ void Accumulate_Left_Div(const float* __restrict__ grad_out, const float* __restrict__ num, const float* __restrict__ den, float* __restrict__ grad_den, const unsigned int num_batch, const unsigned int den_batch, const unsigned long long total)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    const unsigned int b = (num_batch == 1) ? 0u : (unsigned int)(idx / (total / den_batch));
    const float dv = den[idx];
    grad_den[idx] -= grad_out[idx] * num[b] / (dv * dv);
}

__global__ void ScalarMulGradScale(const float* __restrict__ grad_out, const float* __restrict__ X, float* __restrict__ grad_scale, const unsigned int scale_batch, const unsigned int x_batch, const unsigned long long total)
{
    __shared__ float smem[32];
    const unsigned int sb = blockIdx.x;
    if (sb >= scale_batch) return;
    const unsigned long long start = (scale_batch == 1) ? 0ull : (unsigned long long)sb * (total / x_batch);
    const unsigned long long end   = (scale_batch == 1) ? total : start + (total / x_batch);
    float sum = 0.0f;
    for (unsigned long long i = start + threadIdx.x; i < end; i += blockDim.x)
        sum += grad_out[i] * X[i];
    sum = block_reduce_sum(sum, smem);
    if (threadIdx.x == 0) grad_scale[sb] += sum;
}

__global__ void ScalarDivGradScale(const float* __restrict__ grad_out, const float* __restrict__ X, const float* __restrict__ scale, float* __restrict__ grad_scale, const unsigned int scale_batch, const unsigned int x_batch, const unsigned long long total)
{
    __shared__ float smem[32];
    const unsigned int sb = blockIdx.x;
    if (sb >= scale_batch) return;
    const unsigned long long start = (scale_batch == 1) ? 0ull : (unsigned long long)sb * (total / x_batch);
    const unsigned long long end   = (scale_batch == 1) ? total : start + (total / x_batch);
    const float s = scale[sb];
    const float inv_s2 = -1.0f / (s * s);
    float sum = 0.0f;
    for (unsigned long long i = start + threadIdx.x; i < end; i += blockDim.x)
        sum += grad_out[i] * X[i];
    sum = block_reduce_sum(sum, smem);
    if (threadIdx.x == 0) grad_scale[sb] += sum * inv_s2;
}

__global__ void ScalarDivLeftGradNum(const float* __restrict__ grad_out, const float* __restrict__ den, float* __restrict__ grad_num, const unsigned int num_batch, const unsigned int den_batch, const unsigned long long total)
{
    __shared__ float smem[32];
    const unsigned int nb = blockIdx.x;
    if (nb >= num_batch) return;
    const unsigned long long start = (num_batch == 1) ? 0ull : (unsigned long long)nb * (total / den_batch);
    const unsigned long long end   = (num_batch == 1) ? total : start + (total / den_batch);
    float sum = 0.0f;
    for (unsigned long long i = start + threadIdx.x; i < end; i += blockDim.x)
        sum += grad_out[i] / den[i];
    sum = block_reduce_sum(sum, smem);
    if (threadIdx.x == 0) grad_num[nb] += sum;
}

__global__ void AccumulateBC(const float* __restrict__ X, const float* __restrict__ scale, float* __restrict__ Y, const unsigned int B, const unsigned int C, const unsigned int H, const unsigned int W)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long hw = (unsigned long long)H * W;
    const unsigned long long total = (unsigned long long)B * C * hw;
    if (idx >= total){return;}
    const unsigned long long bc_idx = idx / hw;
    Y[idx] += scale[bc_idx] * X[idx];
}

__global__ void AccumulateBC_Grad(const float* __restrict__ X, const float* __restrict__ scale, const float* __restrict__ upstream, float* __restrict__ Y, const unsigned int B, const unsigned int C, const unsigned int H, const unsigned int W)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long hw = (unsigned long long)H * W;
    const unsigned long long total = (unsigned long long)B * C * hw;
    if (idx >= total){return;}
    const unsigned long long bc_idx = idx / hw;
    Y[idx] += scale[bc_idx] * upstream[bc_idx] * X[idx];
}

__global__ void AccumulateB(const float* __restrict__ X, float* __restrict__ Y, const float* scale, const unsigned int batch, const unsigned long long total, const bool divide)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    const unsigned long long per_batch = total / batch;
    const unsigned int b = (unsigned int)(idx / per_batch);
    if(divide) Y[idx] += X[idx] / scale[b];
    else Y[idx] += X[idx] * scale[b];
}

__global__ void Accumulate(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total_size, const float scale)
{
    const unsigned long long row_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row_idx >= total_size){return;}
    Y[row_idx] += scale * X[row_idx];

}

__global__ void SelfAdd(float* __restrict__ X, const unsigned long long total_size, const float scale)
{
    const unsigned long long row_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row_idx >= total_size){return;}
    X[row_idx] += scale * X[row_idx];

}


__global__ void Accumulate(const float* __restrict__ X, float* __restrict__ Y, const unsigned long long total_size, const float* scale, const bool divide)
{
    const unsigned long long row_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row_idx >= total_size){return;}
    if(divide) Y[row_idx] += X[row_idx] / (*scale);
    else Y[row_idx] += (*scale) * X[row_idx];

}

__global__ void ScaleAdd(const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ Z, const float scale, const unsigned long long total_size)
{
    const unsigned long long row_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row_idx >= total_size){return;}
    Z[row_idx] = X[row_idx] + scale * Y[row_idx];
    
}

__global__ void softmax_ce_backward_kernel(const float* __restrict__ softmax, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ dX, const float inv_norm, const unsigned long long total, const bool last, const float* __restrict__ target_row_sum, const int row_width)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float g = last ? 1.0f : grad[0];
    const float y_sum = (target_row_sum != nullptr && row_width > 0) ? target_row_sum[idx / (unsigned long long)row_width] : 1.0f;
    dX[idx] += (softmax[idx] * y_sum - target[idx]) * g * inv_norm;
}

__global__ void Update(float* __restrict__ output, const float* __restrict__ grad, const unsigned long long total_size, const double* __restrict__ scale, const float lr)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_size) return;
    const float g = lr * grad[global_idx] / (float)(*scale);
    output[global_idx] -= g;
}

__global__ void batch_channel_squeeze(const float* __restrict__ X, float* __restrict__ sum_out, const unsigned int batch, const unsigned int depth, const unsigned int a, const unsigned int b)
{
    __shared__ float smem[32];

    const unsigned int channel_idx = blockIdx.x;
    const unsigned int batch_idx   = blockIdx.y;
    if (channel_idx >= depth || batch_idx >= batch) return;
    const unsigned long long spatial = (unsigned long long)a * b;
    const int tid = threadIdx.x;

    const float* X_ptr = X + ((unsigned long long)batch_idx * depth + channel_idx) * spatial;

    float sum = 0.0f;
    for (unsigned long long s = tid; s < spatial; s += blockDim.x) sum += X_ptr[s];

    sum = block_reduce_sum(sum, smem);
    if (tid == 0) sum_out[(unsigned long long)batch_idx * depth + channel_idx] += sum;
}

__global__ void Channel_Squeeze1D(const float* __restrict__ X, float* __restrict__ sum_out,
                                   const int batch, const int depth, const int a, const int b)
{
    __shared__ float smem[32];

    const int channel_idx = blockIdx.x;
    if (channel_idx >= depth) return;
    const unsigned long long spatial    = (unsigned long long)a * b;
    const unsigned long long group_size = (unsigned long long)batch * spatial;
    const int tid = threadIdx.x;

    float sum = 0.0f;
    for (unsigned long long i = tid; i < group_size; i += blockDim.x)
    {
        const unsigned long long batch_idx = i / spatial;
        const unsigned long long s         = i % spatial;
        sum += X[(batch_idx * depth + channel_idx) * spatial + s];
    }

    sum = block_reduce_sum(sum, smem);
    if (tid == 0) sum_out[channel_idx] += sum;
}

__global__ void Sqrt_Scale(double* __restrict__ X, const double scale, const int type)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx != 0) return;
    if (X[0] == X[0] && X[0] >= 0.0)
    {
        const double curr = sqrt(X[0]);
        if (type == 0) X[0] = (curr > 1.0) ? curr * scale : scale;
        else if (scale != 0.0) X[0] = (curr > 1.0) ? curr / scale : 1.0 / scale;
    }
    else printf("COMPUTATIONAL ERROR: Input to SQRTSCALE is nan or negative");
}

__global__ void Clip_Scale(double* __restrict__ X, const double max_norm)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (isfinite(X[0]) && X[0] >= 0.0) X[0] = fmax(sqrt(X[0]) / max_norm, 1.0);
    else printf("COMPUTATIONAL ERROR: Gradient norm in CLIPSCALE is not finite\n");
}

__global__ void mse_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool deriv) 
{   
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total){return;}
    const float tar =   target[global_idx];
    const float x_val = X[global_idx];
    if(!deriv) output[global_idx] = (tar - x_val) * (tar - x_val);
    if(deriv &&  last) output[global_idx] -= 2.0f * (tar - x_val);
    if(deriv && !last) output[global_idx] -= 2.0f * (tar - x_val) * grad[global_idx];

}

__global__ void  ce_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool deriv) 
{   
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total){return;}
    const float tar = target[global_idx];
    const float x_val = fmaxf(X[global_idx], 1e-7f);
    if(!deriv) output[global_idx] = - tar * logf(x_val);
    if(deriv &&  last) output[global_idx] -= tar / x_val;
    if(deriv && !last) output[global_idx] -= tar * grad[global_idx] / x_val;
}

__global__ void e_kernel(const float* __restrict__ X, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool deriv) 
{   
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total){return;}
    const float x_val = fmaxf(X[global_idx], 1e-7f);
    if(!deriv) output[global_idx] = -x_val * logf(x_val);
    // d(-x log x)/dx = -(log x + 1); a final (last) node has an implicit upstream gradient of 1
    if(deriv &&  last) output[global_idx] -= (logf(x_val) + 1.0f);
    if(deriv && !last) output[global_idx] -= (logf(x_val) + 1.0f) * grad[global_idx];
}

__global__ void scalar_mse_kernel(const float* __restrict__ X, const float* __restrict__ target, float*__restrict__ output, const unsigned long long total)
{
    __shared__ float smem[32];
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    float val = 0.0f;
    if (gid < total) { float d = target[gid] - X[gid]; val = d * d; }
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(output, val / (float)total);
}

__global__ void scalar_mae_kernel(const float* __restrict__ X, const float* __restrict__ target, float*__restrict__ output, const unsigned long long total)
{
    __shared__ float smem[32];
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    float val = 0.0f;
    if (gid < total) { val = fabsf(target[gid] - X[gid]);}
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(output, val / (float)total);
}

__global__ void scalar_ce_kernel(const  float* __restrict__ X, const float* __restrict__ target, float*__restrict__ output, const unsigned long long total)
{
    __shared__ float smem[32];
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    float val = 0.0f;
    if (gid < total) val = -target[gid] * logf(fmaxf(X[gid], 1e-7f));
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(output, val / (float)total);
}

__global__ void scalar_sce_kernel(const float* __restrict__ logits, const float* __restrict__ maxArr, const float* __restrict__ sumArr, const float* __restrict__ target, float* __restrict__ output, const int col, const unsigned long long total)
{
    __shared__ float smem[32];
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    float val = 0.0f;
    if (gid < total && target[gid] != 0.0f)
    {
        const unsigned long long row = gid / col;
        val = -target[gid] * (logits[gid] - maxArr[row] - logf(sumArr[row]));
    }
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(output, val / (float)total);
}

__global__ void scalar_bce_kernel(const  float* __restrict__ X, const float* __restrict__ target, float*__restrict__ output, const unsigned long long total)
{
    // X holds probabilities (e.g. SIGMOID output), clamped away from 0 and 1 so both log terms stay finite
    __shared__ float smem[32];
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    float val = 0.0f;
    if (gid < total) 
    {
        const float x = fminf(fmaxf(X[gid], 1e-7f), 1.0f - 1e-7f);
        const float t = target[gid];
        val = -(t * logf(x) + (1.0f - t) * logf(1.0f - x));
    }
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(output, val / (float)total);
}

__global__ void scalar_mce_kernel(const  float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ mask, const float* norm_count, float*__restrict__ output, const unsigned int row, const unsigned int col,  const unsigned long long total)
{
    __shared__ float smem[32];
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    float val = 0.0f;
    if (gid < total)
    {
        const unsigned long long b_idx = gid / ((unsigned long long)row * col);
        const unsigned long long idx = gid / col;
        val = -target[gid] * logf(fmaxf(X[gid], 1e-7f)) * mask[idx] / fmaxf(norm_count[b_idx], 1.0f);
    }
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(output, val);
}

__global__ void scalar_e_kernel( const  float* __restrict__ X, float* __restrict__ output, const int batch, const unsigned long long total)
{
    __shared__ float smem[32];
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    float val = 0.0f;
    if (gid < total) { float x = fmaxf(X[gid], 1e-7f); val = -x * logf(x); }
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(output, val / (float)batch);
}


__global__ void deriv_mse_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total,const bool last, const bool full) 
{   
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total){return;}
    const float tar = target[global_idx];
    const float x_val = X[global_idx];
    const unsigned long long idx = full ? global_idx : 0;
    if(last) output[global_idx] += 2.0f * (x_val - tar) / (float)total;
    else {output[global_idx] += (2.0f * (x_val - tar) * grad[idx]) / (float)total;} // Grad is a single scalar

}

__global__ void deriv_mae_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total,const bool last, const bool full) 
{   
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total){return;}
    const float tar = target[global_idx];
    const float x_val = X[global_idx];
    const unsigned long long idx = full ? global_idx : 0;
    const float sign = (x_val > tar) ? 1.0f : ((x_val < tar) ? -1.0f : 0.0f);
    if(last) output[global_idx] += sign / (float)total;
    else {output[global_idx] += (sign*grad[idx]) / (float)total;} // Grad is a single scalar

}

__global__ void deriv_ce_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool full, const float scale) 
{   
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total){return;}
    const float tar = target[global_idx];
    const float x_val = fmaxf(X[global_idx], 1e-7f);
    const unsigned long long idx = full ? global_idx : 0;
    const float g = last ? 1.0f : grad[idx];
    output[global_idx] -= (tar * g * scale / x_val) / (float)total;
}

__global__ void deriv_bce_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, float* __restrict__ output, const unsigned long long total, const bool last, const bool full) 
{   
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total){return;}
    const float tar = target[global_idx];
    const float x_val = fminf(fmaxf(X[global_idx], 1e-7f), 1.0f - 1e-7f);
    const unsigned long long idx = full ? global_idx : 0;
    const float d = (x_val - tar) / (x_val * (1.0f - x_val)); // d/dx of -(t log x + (1-t) log(1-x))
    if(last) output[global_idx] += d / (float)total;
    else output[global_idx] += (d * grad[idx]) / (float)total; // Grad is a single scalar
}

__global__ void deriv_mce_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ grad, const float* __restrict__ mask, 
const float* __restrict__ norm_count, float* __restrict__ output, const unsigned int row, const unsigned int col,  const unsigned long long total,
const bool last, const bool full, const float scale) 
{   
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total){return;}
    const unsigned long long m_idx = global_idx / col;
    const unsigned long long b_idx = global_idx / ((unsigned long long)row * col);
    const float tar = target[global_idx];
    const float x_val = fmaxf(X[global_idx], 1e-7f);
    const unsigned long long idx = full ? global_idx : 0;
    const float g = last ? 1.0f : grad[idx];
    output[global_idx] -= (tar * g * mask[m_idx] * scale) / (x_val * fmaxf(norm_count[b_idx], 1.0f));
}

__global__ void deriv_e_kernel(const float* __restrict__ X, const float* __restrict__ grad, float* __restrict__ output, const int batch, const unsigned long long total, const bool last, const bool full) 
{   
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total) return;
    const float x_val = fmaxf(X[global_idx], 1e-7f);
    const unsigned long long idx = full ? global_idx : 0;
    if(last) output[global_idx] -= (logf(x_val) + 1.0f) / (float)batch;
    else output[global_idx] -= (logf(x_val) + 1.0f)*grad[idx] / (float)batch;
}

__global__ void idx_mse_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ t_idx, float* __restrict__ out, const int batch, const int col)
{
    __shared__ float smem[32];
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    float val = 0.0f;
    if (gid < (unsigned long long)batch)
    {
        const float raw = t_idx[gid];
        if (isfinite(raw) && raw >= 0.0f && raw < (float)col)
        {
            const int c = (int)raw;
            if (c >= 0 && c < col) { float d = target[gid] - X[gid * col + c]; val = d * d; }
        }
    }
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(out, val / (float)batch);
}

__global__ void idx_mse_backward(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ t_idx, const float* __restrict__ grad, float* __restrict__ out, const int batch, const int col, const bool last, const bool full)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= (unsigned long long)batch) return;
    const float raw = t_idx[idx];
    if (!isfinite(raw) || raw < 0.0f || raw >= (float)col) return;
    const int c = (int)raw;
    if (c < 0 || c >= col) return;
    const unsigned long long a = idx * col + c; // gradient only flows into the selected column
    const float factor = 2.0f * (X[a] - target[idx]);
    const unsigned long long g_idx = full ? idx : 0;
    if(last) out[a] += factor / (float)batch;
    else     out[a] += factor * grad[g_idx] / (float)batch;
}

__global__ void idx_huber_kernel(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ t_idx, float* __restrict__ out, const int batch, const int col, const float delta)
{
    __shared__ float smem[32];
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    float val = 0.0f;
    if (gid < (unsigned long long)batch)
    {
        const int c = (int)t_idx[gid];
        if (c >= 0 && c < col)
        {
            const float d = fabsf(X[gid * col + c] - target[gid]);
            val = (d <= delta) ? 0.5f * d * d : delta * (d - 0.5f * delta);
        }
    }
    val = block_reduce_sum(val, smem);
    if (threadIdx.x == 0) atomicAdd(out, val / (float)batch);
}

__global__ void idx_huber_backward(const float* __restrict__ X, const float* __restrict__ target, const float* __restrict__ t_idx, const float* __restrict__ grad, float* __restrict__ out, const int batch, const int col, const float delta, const bool last)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= (unsigned long long)batch) return;
    const int c = (int)t_idx[idx];
    if (c < 0 || c >= col) return;
    const unsigned long long a = idx * col + c;
    const float factor = fminf(fmaxf(X[a] - target[idx], -delta), delta);
    if(last) out[a] += factor / (float)batch;
    else     out[a] += factor*grad[0] / (float)batch;
}

__global__ void BatchMinMaxNorm(float* __restrict__ X, const float * __restrict__ max, const float * __restrict__ min, const int batch, const unsigned long long total_size) 
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size){return;} // 2(x-a)/(b-a) - 1
    const unsigned long long batch_idx = global_idx / (total_size / batch);
    const float range = max[batch_idx] - min[batch_idx];
    X[global_idx] = (range > 1e-8f) ? 2.0f * ((X[global_idx] - min[batch_idx]) / range) - 1.0f : 0.0f;

}

__global__ void BatchMinMaxDeNorm(float* __restrict__ X,const float max, const float min,const int batch, const unsigned long long total_size) // 
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size){return;} // (y+1)(b-a)/2 + a
    const float range = max-min;
    X[global_idx] = (range > 1e-8f) ? (((X[global_idx] + 1.0f) * range) * 0.5f) + min : min;

}

__global__ void StdNorm(float* __restrict__ X, const float img_max, const float mean, const float std, const unsigned long long total)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    X[idx] = ((X[idx] / img_max) - mean) / std; 
}

__global__ void StdDeNorm(float* __restrict__ X, const float img_max, const float mean,  const float std, const unsigned long long total)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float val = ((X[idx] * std) + mean) * img_max; 
    X[idx] = fmaxf(0.0f, fminf(img_max, val));
}

__global__ void AddNoise(float* __restrict__ X, const float* __restrict__ noise, const float* __restrict__ t, const int T, 
const unsigned int batch, const unsigned long long total_size)
{   

    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size){return;}
    const unsigned long long rem = total_size / batch;
    const unsigned long long b_idx = global_idx / rem;
    const float s = 0.008f;
    const float t_scale = (t[b_idx] / (float)T) + s;
    const float cost_t = cosf((t_scale / (1.0f + s)) * PIBY2);
    const float cost_t_b = cosf((s / (1.0f + s)) * PIBY2);
    const float alpha = (cost_t * cost_t) / (cost_t_b * cost_t_b);  
    const float root_beta = sqrtf(fmaxf(1.0f - alpha, 0.0f));  
    X[global_idx] = sqrtf(alpha) * X[global_idx] + root_beta * noise[global_idx];
}

__global__ void GaussianNoise(float* __restrict__ Y, const float mean, const float std, const unsigned long long total_size, const uint64_t seed)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size) return;
    curandStatePhilox4_32_10_t  state;
    curand_init(seed, global_idx, 0, &state);
    Y[global_idx] = mean + std * curand_normal(&state);
}

__global__ void UnifNoise_from(float*__restrict__ Y, const float* __restrict__ min, const float* __restrict__ max, const unsigned long long total_size, const uint64_t seed)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size){return;}
    curandStatePhilox4_32_10_t  state;
    curand_init(seed, global_idx, 0, &state);
    const float a = min[global_idx];
    const float b = max[global_idx];
    const float epsilon =  a + curand_uniform(&state) * (b - a);
    Y[global_idx] = epsilon;
}

__global__ void UnifNoise(float* __restrict__ Y, const float min_val, const float max_val, const unsigned long long total_size, const uint64_t seed)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size){return;}
    curandStatePhilox4_32_10_t  state;

    curand_init(seed, global_idx, 0, &state);
    const float epsilon = min_val + curand_uniform(&state) * (max_val - min_val);
    Y[global_idx] = epsilon;
}


__global__ void ReplaceNoise(float* __restrict__ X, const float* __restrict__ Y, const float beta, const unsigned long long total_size, const uint64_t seed)
{   
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size) return;
    curandStatePhilox4_32_10_t  state;
    curand_init(seed, global_idx, 0, &state);
    const float noise = curand_normal(&state);
    X[global_idx] = Y[global_idx] + beta * noise;
}

__global__ void BMax(const float* __restrict__ data, float* __restrict__ value, int batch, int channel, int out_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= (unsigned long long)batch * channel){return;}
    const unsigned long long batch_idx = global_idx / channel;
    const unsigned long long channel_idx = global_idx % channel;
    float val = -FLT_MAX;
    for(int i = 0; i < out_size; ++i)
    {
        unsigned long long idx = (batch_idx * channel + channel_idx) * out_size + i;
        if(data[idx] > val) { val = data[idx];}
    }

    atomicMaxFloat(&value[batch_idx], val);
}

__global__ void BMin(const float* __restrict__ data, float* __restrict__ value, int batch, int channel, int out_size)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= (unsigned long long)batch * channel){return;}
    const unsigned long long batch_idx = global_idx / channel;
    const unsigned long long channel_idx = global_idx % channel;
    float val = FLT_MAX;
    for(int i = 0; i < out_size; ++i)
    {
        unsigned long long idx = (batch_idx * channel + channel_idx) * out_size + i;
        if(data[idx] < val) { val = data[idx];}
    }

    atomicMinFloat(&value[batch_idx], val);
}

__global__ void FindMax(const float* __restrict__ data, float* __restrict__ maxArr, int batch, int channels, int row, int col, int type)
{
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long rc = (unsigned long long)row * col;

    if (type == 0) {                           
        if (gid >= (unsigned long long)batch * channels * row) return;
        const unsigned long long bc = gid / row, r = gid % row;
        float m = -FLT_MAX;
        for (int c = 0; c < col; ++c)
            m = fmaxf(m, data[bc * rc + r * col + c]);
        maxArr[gid] = m;
    } else {                                   
        if (gid >= (unsigned long long)batch * channels * col) return;
        const unsigned long long bc = gid / col, c = gid % col;
        float m = -FLT_MAX;
        for (int r = 0; r < row; ++r)
            m = fmaxf(m, data[bc * rc + (unsigned long long)r * col + c]);
        maxArr[gid] = m;
    }
}

__global__ void FindMaxM(const float* __restrict__ data, float* __restrict__ maxArr, int batch, int channels, int row, int col, int type, const int kv_offset)
{
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long rc = (unsigned long long)row * col;

    if (type == 0) {
        if (gid >= (unsigned long long)batch * channels * row) return;
        const unsigned long long bc = gid / row, r = gid % row;
        float m = -FLT_MAX;
        const int limit = (int)r + kv_offset + 1;
        const int c_end = limit < col ? limit : col;
        for (int c = 0; c < c_end; ++c)
            m = fmaxf(m, data[bc * rc + r * col + c]);
        maxArr[gid] = m;
    } else {
        if (gid >= (unsigned long long)batch * channels * col) return;
        const unsigned long long bc = gid / col, c = gid % col;
        float m = -FLT_MAX;
        const int r_start = ((int)c - kv_offset > 0) ? ((int)c - kv_offset) : 0;
        for (int r = r_start; r < row; ++r)
            m = fmaxf(m, data[bc * rc + (unsigned long long)r * col + c]);
        maxArr[gid] = m;
    }
}

__global__ void SumRows(const float* __restrict__ data, float* __restrict__ arr, const int batch, const int channels, const int row, const int col)
{
    /*
    Note a very important fact for any future errors, in order to prevent future errors, 
    SumCols and rows ignores all 0s because it was designed for softmax/mask, so if the entire row or col adds to 0, ill be one
    */
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (unsigned long long)batch * channels * col) return;

    const unsigned long long rc = (unsigned long long)row * col;
    const unsigned long long bc = gid / col, c = gid % col;
    float sum = 0.0f;
    for (int r = 0; r < row; ++r)
        sum += data[bc * rc + (unsigned long long)r * col + c];
    if (sum < 1e-45f) sum = 1.0f;
    arr[gid] = sum;
}

__global__ void SumCols(const float* __restrict__ data, float* __restrict__ arr, const int batch, const int channels, const int row, const int col, const bool safe_zero)
{
    /*
    Note a very important fact for any future errors, in order to prevent future errors, 
    SumCols and rows ignores all 0s because it was designed for softmax, so if the entire row or col adds to 0, ill be one
    */
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (unsigned long long)batch * channels * row) return;

    const unsigned long long rc = (unsigned long long)row * col;
    const unsigned long long bc = gid / row, r = gid % row;
    float sum = 0.0f;
    for (int c = 0; c < col; ++c)
        sum += data[bc * rc + r * col + c];
    if (safe_zero && sum < 1e-45f) sum = 1.0f;
    arr[gid] = sum;
}

__global__ void SumToOneKernel(const float* __restrict__ data, int* __restrict__ invalid, const unsigned long long rows, const int col, const float tol)
{
    __shared__ float smem[32];
    const unsigned long long row = blockIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < col; c += blockDim.x) sum += data[row * col + c];
    sum = block_reduce_sum(sum, smem);
    if (threadIdx.x == 0 && !(fabsf(sum - 1.0f) <= tol)) atomicAdd(invalid, 1);
}

__global__ void Scale_arr(float* __restrict__ data, const float* __restrict__ arr, const int batch, const int channels, const int row, const int col, const int mode, const int transposed)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long rc = (unsigned long long)row * col;
    if (global_idx >= (unsigned long long)batch * channels * rc) return;

    const unsigned long long bc     = global_idx / rc;
    const unsigned long long row_in = (global_idx % rc) / col;
    const unsigned long long col_in = (global_idx % rc) % col;

    const unsigned long long arr_idx = transposed ? bc * col + col_in : bc * row + row_in;
    const float value = arr[arr_idx];
    if (mode == 0) data[global_idx] *= value;
    else           data[global_idx] /= value;
}

__global__ void Accumulate_rmsnorm_kernel(const float* __restrict__ grad, const float* __restrict__ normalized, const float* __restrict__ norms, float* __restrict__ x_grad, const int batch, const int channels, const int row, const int col, const int type)  // 0 = row-wise, 1 = col-wise
{
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long rc = (unsigned long long)row * col;
    const unsigned long long total = (unsigned long long)batch * channels * rc;
    if (gid >= total) return;
    const unsigned long long bc     = gid / rc;
    const unsigned long long row_in = (gid % rc) / col;
    const unsigned long long col_in = (gid % rc) % col;
    float dot = 0.0f;
    if (type == 1)
    {
        for (int r = 0; r < row; ++r)
        {
            const unsigned long long idx = bc * rc + (unsigned long long)r * col + col_in;
            dot += grad[idx] * normalized[idx];
        }
        const float inv_norm = 1.0f / norms[bc * col + col_in];
        x_grad[gid] += (grad[gid] - normalized[gid] * dot / row) * inv_norm;
    }
    else
    {
        for (int c = 0; c < col; ++c)
        {
            const unsigned long long idx = bc * rc + row_in * col + c;
            dot += grad[idx] * normalized[idx];
        }
        const float inv_norm = 1.0f / norms[bc * row + row_in];
        x_grad[gid] += (grad[gid] - normalized[gid] * dot / col) * inv_norm;
    }
}

__global__ void exponentiate(const float* __restrict__ data, const float* __restrict__ surrogate_deriv, float* __restrict__ output, const unsigned long long total_size, const int deriv)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size) return;
    if(deriv == 1) output[global_idx] += data[global_idx] * surrogate_deriv[global_idx];
    else{ output[global_idx] = expf(data[global_idx]);}
}

__global__ void natural_logarithm(const float* __restrict__ data, const float* __restrict__ surrogate_deriv, float* __restrict__ output, const unsigned long long total_size, const int deriv)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total_size) return;
    const float value = fmaxf(data[global_idx], 1e-7f);
    if(deriv == 1) output[global_idx] += surrogate_deriv[global_idx] / value;
    else{ output[global_idx] = logf(value);}
}

__global__ void exponentiate(const float* __restrict__ data, float* __restrict__ output, const float* __restrict__ maxArr,
                             const int channels, const int row, const int col, const int type, const unsigned long long total_size)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_size) return;

    const unsigned long long rc = (unsigned long long)row * col;
    const unsigned long long bc = idx / rc;
    const unsigned long long r  = (idx % rc) / col;
    const unsigned long long c  = (idx % rc) % col;

    const unsigned long long arr_idx = (type == 0) ? bc * row + r : bc * col + c;
    const float value = data[idx] - maxArr[arr_idx];
    if(value > 88.72f) printf("Overflow about to occur in exponentiation kernel: %f", value);
    output[idx] = expf(value);
}

__global__ void exponentiateM(const float* __restrict__ data, float* __restrict__ output, const float* __restrict__ maxArr, const int channels, const int row, const int col, const int type, const unsigned long long total_size, const int kv_offset)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_size) return;

    const unsigned long long rc = (unsigned long long)row * col;
    const unsigned long long bc = idx / rc;
    const unsigned long long r  = (idx % rc) / col;
    const unsigned long long c  = (idx % rc) % col;

    if ((int)c > (int)r + kv_offset) { output[idx] = 0.0f; return; }

    const unsigned long long arr_idx = (type == 0) ? bc * row + r : bc * col + c;
    output[idx] = expf(data[idx] - maxArr[arr_idx]);
}

__global__ void deriv_softmax(const float* __restrict__ output, const float* __restrict__ grad, float* __restrict__ dinput, 
                              const int batch, const int channels, const int row, const int col, const int type)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long rc = (unsigned long long)row * col;

    if (type == 0) {
        if (global_idx >= (unsigned long long)batch * channels * row) return;
        const unsigned long long bc = global_idx / row, r = global_idx % row;

        float dot = 0.0f;
        for (int c = 0; c < col; ++c) {
            const unsigned long long idx = bc * rc + r * col + c;
            dot += grad[idx] * output[idx];
        }
        for (int c = 0; c < col; ++c) {
            const unsigned long long idx = bc * rc + r * col + c;
            dinput[idx] += output[idx] * (grad[idx] - dot);
        }
    } else {
        if (global_idx >= (unsigned long long)batch * channels * col) return;
        const unsigned long long bc = global_idx / col, c = global_idx % col;

        float dot = 0.0f;
        for (int r = 0; r < row; ++r) {
            const unsigned long long idx = bc * rc + (unsigned long long)r * col + c;
            dot += grad[idx] * output[idx];
        }
        for (int r = 0; r < row; ++r) {
            const unsigned long long idx = bc * rc + (unsigned long long)r * col + c;
            dinput[idx] += output[idx] * (grad[idx] - dot);
        }
    }
}

void SoftMax(const float* __restrict__ data, float* __restrict__ arr, float* __restrict__ output, float* __restrict__ maxArr,
             const int batch, const int channels, const int row, const int col, const int type)
{
    const unsigned long long tpb        = THREADSPERBLOCK;
    const unsigned long long total_size = (unsigned long long)batch * channels * row * col;
    const unsigned long long max_elems  = (type == 0) ? (unsigned long long)batch * channels * row
                                                      : (unsigned long long)batch * channels * col;

    FindMax<<<(max_elems+tpb-1) / tpb, tpb>>>(
        data, maxArr, batch, channels, row, col, type);

    exponentiate<<<(total_size + tpb - 1) / tpb, tpb>>>(
        data, output, maxArr, channels, row, col, type, total_size);

    if (type == 0) {
        SumCols<<<(max_elems + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col);
        Scale_arr<<<(total_size + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col, 1, 0);
    } else {
        SumRows<<<(max_elems + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col);
        Scale_arr<<<(total_size + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col, 1, 1);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) printf("SoftMax error: %s\n", cudaGetErrorString(err));
}

void SoftMask(const float* __restrict__ data, float* __restrict__ arr, float* __restrict__ output, float* __restrict__ maxArr,
              const int batch, const int channels, const int row, const int col, const int type, const int kv_offset)
{
    const unsigned long long tpb        = THREADSPERBLOCK;
    const unsigned long long total_size = (unsigned long long)batch * channels * row * col;
    const unsigned long long max_elems  = (type == 0) ? (unsigned long long)batch * channels * row
                                                      : (unsigned long long)batch * channels * col;

    FindMaxM<<<(max_elems + tpb - 1) / tpb, tpb>>>(
        data, maxArr, batch, channels, row, col, type, kv_offset);

    exponentiateM<<<(total_size + tpb - 1) / tpb, tpb>>>(
        data, output, maxArr, channels, row, col, type, total_size, kv_offset);

    if (type == 0) {
        SumCols<<<(max_elems + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col);
        Scale_arr<<<(total_size + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col, 1, 0);
    } else {
        SumRows<<<(max_elems + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col);
        Scale_arr<<<(total_size + tpb - 1) / tpb, tpb>>>(
            output, arr, batch, channels, row, col, 1, 1);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) printf("SoftMask error: %s\n", cudaGetErrorString(err));
}

void deriv_SoftMax(const float* __restrict__ output, const float* __restrict__ grad, float* __restrict__ dinput, const int batch, const int channels, const int row, const int col, const int type)
{
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long elems = (type == 0) ? (unsigned long long)batch * channels * row
                                                 : (unsigned long long)batch * channels * col;
    deriv_softmax<<<(elems + tpb - 1) / tpb, tpb>>>(
        output, grad, dinput, batch, channels, row, col, type);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) printf("deriv_SoftMax error: %s\n", cudaGetErrorString(err));
}

__global__ void SumSquaredSqrtRows(const float* __restrict__ data, float* __restrict__ arr, const int batch, const int channels, const int row, const int col) // Calculate the sum over rows per column
{
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (unsigned long long)batch * channels * col) return;

    const unsigned long long rc = (unsigned long long)row * col;
    const unsigned long long bc = gid / col, c = gid % col;
    float sum = 0.0f;
    for (int r = 0; r < row; ++r)
    {
        const float val = data[bc * rc + (unsigned long long)r * col + c];
        sum += val * val;
    } 

    arr[gid] = sqrtf(sum / row + 1e-6f); // RMS over rows
}

__global__ void SumSquaredSqrtCols(const float* __restrict__ data, float* __restrict__ arr,const int batch, const int channels, const int row, const int col) // Calculates the sum over cols per row
{
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (unsigned long long)batch * channels * row) return;
    const unsigned long long rc = (unsigned long long)row * col;
    const unsigned long long bc = gid / row, r = gid % row;
    float sum = 0.0f;
    for (int c = 0; c < col; ++c)
    {
        const float val = data[bc * rc + r * col + c];
        sum += val * val;
    }
    
    arr[gid] = sqrtf(sum / col + 1e-6f); // RMS over cols
}

__global__ void GatherEmbeddings(float* __restrict__ output,const float* __restrict__ EmbedSpace,const int* __restrict__ keys, int c, int max_c, const int embed_dim, const unsigned long long total, const int vocab)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total) return;
    
    const unsigned long long batch_idx = global_idx / ((unsigned long long)c * embed_dim);
    const unsigned long long key_row = global_idx % ((unsigned long long)c * embed_dim);
    const unsigned long long token_idx = key_row / embed_dim;
    const unsigned long long dim_idx = key_row  % embed_dim;
    const int key = keys[batch_idx * max_c + token_idx];
    
    // Out-of-range / unset (INT_MIN) keys output zero and never touch EmbedSpace
    const bool valid = (key >= 0 && key < vocab);
    output[global_idx] = valid ? EmbedSpace[(size_t)key * embed_dim + dim_idx] : 0.0f;
}

__global__ void GatherKeys(float* __restrict__ output, const int* __restrict__ keys, int c, int max_c, const unsigned long long total)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    const unsigned long long b_idx = idx / c;
    const unsigned long long c_idx = idx % c;
    output[idx] = keys[b_idx * max_c + c_idx];
}

__global__ void TopKSampleKernel(const float* __restrict__ arr, int* __restrict__ out_idx, const int size, const int k, const float rand_val)
{
    if (threadIdx.x > 0 || blockIdx.x > 0) return;
    const int eff_k = min(k, min(size, THREADSPERBLOCK));
    if (eff_k <= 0) { out_idx[0] = 0; return; }
    float top_vals[THREADSPERBLOCK];
    int   top_idxs[THREADSPERBLOCK];
    int   found = 0;

    for (int i = 0; i < size && found < eff_k; ++i)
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
    
    for (int i = eff_k; i < size; ++i)
    {
        if (arr[i] > top_vals[eff_k - 1])
        {
            top_vals[eff_k - 1] = arr[i];
            top_idxs[eff_k - 1] = i;
            int j = eff_k - 1;
            while (j > 0 && top_vals[j] > top_vals[j - 1])
            {
                float tv = top_vals[j];   top_vals[j]   = top_vals[j - 1]; top_vals[j - 1] = tv;
                int   ti = top_idxs[j];   top_idxs[j]   = top_idxs[j - 1]; top_idxs[j - 1] = ti;
                j--;
            }
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < eff_k; ++i) sum += top_vals[i];
    if (sum < 1e-8f) sum = 1.0f;
    for (int i = 0; i < eff_k; ++i) top_vals[i] /= sum;

    float cumulative = rand_val;
    int   chosen     = top_idxs[eff_k - 1];  
    for (int i = 0; i < eff_k; ++i)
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
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    const unsigned long long mat = (unsigned long long)R * R;
    const unsigned long long h_idx = (idx % mat) / R;
    const unsigned long long w_idx = (idx % R); 
    if(h_idx == w_idx) input[idx] = scale;
    else input[idx] = 0.f;
}

__global__ void identityRectKernel(float* __restrict__ input, const int B, const int C, const int H, const int W, const float scale)
{
    const unsigned long long mat = (unsigned long long)H * W;
    const unsigned long long total = (unsigned long long)B * C * mat;
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    const unsigned long long h_idx = (idx % mat) / W;
    const unsigned long long w_idx = (idx % mat) % W;
    input[idx] = (h_idx == w_idx) ? scale : 0.0f;
}

__global__ void clampKernel(const float* __restrict__ input, const float* __restrict__ grad, float* __restrict__ output, const float min, const float max, const unsigned long long total, const int deriv)
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(global_idx >= total) return;
    float val = input[global_idx];
    if(deriv == 1) output[global_idx] += (val > min && val < max) ? grad[global_idx] : 0.0f;
    else output[global_idx] = fminf(fmaxf(input[global_idx], min), max);
}

__global__ void minKernel(const float* __restrict__ inp_A, const float* __restrict__ inp_B, float* __restrict__ mask, 
                          float* __restrict__ grad_A, float* __restrict__ grad_B, float* __restrict__ output, const unsigned long long size, const int deriv)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= size) return;
    if(deriv == 1)
    {
        const float indicator = mask[idx]; // output is a place holder for node->grad
        if(indicator == 1.0f) grad_A[idx] += output[idx];
        if(indicator == -1.0f) grad_B[idx] += output[idx];
    }
    else
    {
        const float A = inp_A[idx], B = inp_B[idx]; // 1.0f A, -1.0f B;
        const float val = (A > B) ? B : A;
        mask[idx] = (val == A) ? 1.0f : -1.0f;
        output[idx] = val;
    }

}

__global__ void argmaxKernel(const float* __restrict__ inp, float* __restrict__ out, const int last_dim, const unsigned long long size, const int increment)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= size) return;
    unsigned int m_idx = 0;
    float max_val = inp[idx * last_dim];
    for(int i = 1; i < last_dim; ++i)
    {
        const float curr_val = inp[idx * last_dim + i];
        const bool condition = (curr_val > max_val);
        max_val = condition ? curr_val : max_val;
        m_idx = condition ? i : m_idx;  
    }
    out[idx] = static_cast<float>(m_idx + increment); 

}

__global__ void maxKernel(const float* __restrict__ inp_A, const float* __restrict__ inp_B, float* __restrict__ mask, 
                          float* __restrict__ grad_A, float* __restrict__ grad_B, float* __restrict__ output, const unsigned long long size, const int deriv)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= size) return;
    if(deriv == 1)
    {
        const float indicator = mask[idx]; 
        if(indicator == 1.0f) grad_A[idx] += output[idx];
        if(indicator == -1.0f) grad_B[idx] += output[idx];
    }
    else
    {
        const float A = inp_A[idx], B = inp_B[idx]; // 1.0f A, -1.0f B;
        const float val = (A < B) ? B : A;
        mask[idx] = (val == A) ? 1.0f : -1.0f;
        output[idx] = val;
    }

}

__global__ void getactionKernel(const float* __restrict__ input, const float* __restrict__ actions, float* __restrict__ output, const int action_dim, const unsigned long long total, const bool deriv)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= total) return;
    const float raw = actions[idx];
    if(!isfinite(raw) || raw < 0.0f || raw >= (float)action_dim) return;
    const int ac_id = (int)raw;
    if(ac_id < 0 || ac_id >= action_dim) return;
    if(deriv) output[idx * action_dim + ac_id] += input[idx];
    else output[idx] = input[idx * action_dim + ac_id];
}


__global__ void static_assign_values( const float* __restrict__ traj, const float* __restrict__ advantages, const float* __restrict__ returns, 
    const float* __restrict__ states, const int*   __restrict__ idx,   float* __restrict__ out_actions, float* __restrict__ out_logp, float* __restrict__ out_adv,
    float* __restrict__ out_ret, float* __restrict__ out_states, const int total, const int state_dim, const int mini_batch_offset)         
{
    const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= (unsigned long long)total * state_dim) return;

    const unsigned long long d = global_idx % state_dim;
    const unsigned long long i = global_idx / state_dim;
    const unsigned long long t = (unsigned long long)idx[mini_batch_offset + i];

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

__global__ void dqn_gather_batch(const float* __restrict__ state_replay, const float* __restrict__ next_state_replay, const float* __restrict__ replay_traj,
float* __restrict__ state, float* __restrict__ next_state, float* __restrict__ actions, const int* __restrict__ d_idx, const int state_total, const int batch)
{
        const unsigned long long global_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (global_idx >= (unsigned long long)batch * state_total) return;
        const unsigned long long d = global_idx % state_total;
        const unsigned long long i = global_idx / state_total;
        const unsigned long long t = (unsigned long long)d_idx[i];

        if (d == 0) actions[i] = replay_traj[t * 5 + 0];

        state[i * state_total + d]      = state_replay[t * state_total + d];
        next_state[i * state_total + d] = next_state_replay[t * state_total + d];
};

__global__ void dqn_targets(const float* __restrict__ q_next, const float* __restrict__ replay_traj, const int* __restrict__ d_idx,
float* __restrict__ target, const int batch, const int act_dim, const float gamma)
{
        const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= (unsigned long long)batch) return;
        float qmax = -FLT_MAX;
        for (int a = 0; a < act_dim; ++a) qmax = fmaxf(qmax, q_next[i * act_dim + a]);

        const unsigned long long t = (unsigned long long)d_idx[i];
        const float r    = replay_traj[t * 5 + 1];
        const float done = replay_traj[t * 5 + 4];
        target[i] = r + gamma * qmax * (1.f - done);
};

// ----------------- MNIST ----------- //

__global__ void scatter_images_kernel(const float* __restrict__ d_src, float* __restrict__ d_out, const int*   __restrict__ d_row_idx, int stride, int img_size)
{
    unsigned long long img = blockIdx.x;
    unsigned long long pix = (unsigned long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (pix >= (unsigned long long)img_size) return;

    unsigned long long src_base = (unsigned long long)d_row_idx[img] * stride + 1; 
    d_out[img * img_size + pix] = d_src[src_base + pix];
}

__global__ void onehot_kernel(float* __restrict__ labels, const int* __restrict__ row_idx, const float* __restrict__ src,int batch, int stride)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)batch) return;

    unsigned long long row = (unsigned long long)row_idx[i];
    int lbl = static_cast<int>(src[row * stride]);
    if (lbl < 0 || lbl >= 10) return;

    labels[i * 10 + lbl] = 1.0f;
}

__global__ void cl_scatter_kernel(const float* __restrict__ d_src, float* __restrict__ d_out, const int* __restrict__ d_src_rows, int stride, int img_size)
{
    unsigned long long sample = blockIdx.x;                    
    unsigned long long pix    = (unsigned long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (pix >= (unsigned long long)img_size) return;

    unsigned long long src_base = (unsigned long long)d_src_rows[sample] * stride + 1;
    d_out[sample * img_size + pix] = d_src[src_base + pix];
}

__global__ void cl_target(float* target, const int batch, const int total) //  assumes [B x 3 x 3]
{
    const unsigned long long id = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(id >= (unsigned long long)total) return;
    const unsigned long long mat = id % (total / batch);
    if(mat == 2 || mat == 5 || mat == 6 || mat == 7) target[id] = -1.f;
    else target[id] = 1.f;
};

__global__ void nceKernel(const float* __restrict__ X, float* __restrict__ Y, const int num_pos, const int num_neg, const int b)
{
    const unsigned long long w_in  = 1 + num_pos + num_neg;
    const unsigned long long w_out = num_pos;
    const unsigned long long idx   = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned long long)b * w_out) return;

    const unsigned long long b_idx = idx / w_out;
    const unsigned long long p_idx = idx % w_out;       
    const unsigned long long b_off = b_idx * w_in;

    const float x_pos = X[b_off + 1 + p_idx];
    float m = x_pos;
    for (int i = 0; i < num_neg; ++i) m = fmaxf(m, X[b_off + 1 + num_pos + i]);

    float sum_neg = 0.0f;
    for (int i = 0; i < num_neg; ++i) sum_neg += expf(X[b_off + 1 + num_pos + i] - m);
    const float pos = expf(x_pos - m);

    Y[idx] = -(x_pos - m - logf(pos + sum_neg));
}

__global__ void nceDerivKernel(const float* __restrict__ X, const float* __restrict__ grad, float* __restrict__ dX, const int num_pos, const int num_neg, const int b)
{
    const unsigned long long w_in  = 1 + num_pos + num_neg;
    const unsigned long long w_out = num_pos;
    const unsigned long long idx   = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned long long)b * w_in) return;

    const unsigned long long b_idx = idx / w_in;
    const unsigned long long w_idx = idx % w_in;

    if (w_idx == 0) return;                

    const unsigned long long b_offset = b_idx * w_in;
    float m_neg = -FLT_MAX;
    for (int i = 0; i < num_neg; ++i) m_neg = fmaxf(m_neg, X[b_offset + 1 + num_pos + i]);

    if (w_idx < (unsigned long long)(1 + num_pos))
    {
        // Positive: w_idx in [1, num_pos], maps to grad index p_idx = w_idx - 1
        const unsigned long long p_idx = w_idx - 1;
        const float g = grad[b_idx * w_out + p_idx];
        const float x_pos = X[b_offset + w_idx];
        const float m = fmaxf(x_pos, m_neg);
        float sum_neg = 0.0f;
        for (int i = 0; i < num_neg; ++i) sum_neg += expf(X[b_offset + 1 + num_pos + i] - m);
        const float pos = expf(x_pos - m);
        dX[idx] += g * (pos / (pos + sum_neg) - 1.0f);
    }
    else
    {
        const float x_neg = X[b_offset + w_idx];
        float d = 0.0f;
        for (int p = 0; p < num_pos; ++p)
        {
            const float g = grad[b_idx * w_out + p];
            const float x_pos = X[b_offset + 1 + p];
            const float m = fmaxf(x_pos, m_neg);
            float sum_neg = 0.0f;
            for (int i = 0; i < num_neg; ++i) sum_neg += expf(X[b_offset + 1 + num_pos + i] - m);
            const float pos = expf(x_pos - m);
            const float neg = expf(x_neg - m);
            d += g * neg / (pos + sum_neg);
        }

        dX[idx] += d;
    }
}

// ============= Linear Algebra Functions ============= //
__global__ void only_diagonal_kernel(const float* __restrict__ X, float* __restrict__ Y, const int B, const int C, const int H)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long mat_size = (unsigned long long)H * H;
    const unsigned long long total = (unsigned long long)B * C * mat_size;
    if (idx >= total) return;
    const unsigned long long h_id = (idx % mat_size) / H;
    const unsigned long long w_id = (idx % H); 
    if(h_id == w_id) Y[idx] = X[idx];
    else Y[idx] = 0.f;
}

__global__ void write_to_diagonal_kernel(const float* __restrict__ X, float* __restrict__ Y, const int B, const int C, const int H)
{
    // @brief: Writes the values from X to the diagonal of Y, assumes Y is already 0'd out to limit needed threads to only the diagonal elements
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)B * C * H;
    if (idx >= total) return;
    const unsigned long long bc_idx = idx / H;
    const unsigned long long bc_off = bc_idx * H * H;
    const unsigned long long h_id = idx % H;
    Y[bc_off + h_id * H + h_id] = X[idx];
}

__global__ void diagonalKernel(const float* __restrict__ X, float* __restrict__ output, const int B, const int C, const int H)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)B * C * H;
    if (idx >= total) return;
    const unsigned long long mat_size = (unsigned long long)H * H;
    const unsigned long long bc_idx = idx / H;
    const unsigned long long bc_off = bc_idx * mat_size;
    const unsigned long long h_id = idx % H;
    output[idx] = X[bc_off + h_id * H + h_id];
}

__global__ void scalar_diagonal_sum(const float* __restrict__ A, float* __restrict__ output, const int B, const int C, const int H)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)B * C;
    if (idx >= total) return;
    const unsigned long long mat_size = (unsigned long long)H * H;
    float val = 0.0f;
    for(int i = 0; i < H; ++i) val += A[idx * mat_size + (unsigned long long)i * H + i];
    output[idx] = val;
}

__global__ void scalar_diagonal_product(const float* __restrict__ A, float* __restrict__ output, const int B, const int C, const int H)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)B * C;
    if (idx >= total) return;
    const unsigned long long mat_size = (unsigned long long)H * H;
    float val = 1.0f;
    for(int i = 0; i < H; ++i) val *= A[idx * mat_size + (unsigned long long)i * H + i];
    output[idx] = val;
}

__global__ void upper_triangular_factorization(float* __restrict__ U, const int batch, const int channels, const int H, const int W)
{
    /*
    @brief: Before function call, L has to be the Identity and U has to have all the data of X
    */
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= (unsigned long long)batch * channels) return;
    const unsigned long long mat_size = (unsigned long long)H * W;
    float* U_mat = &U[idx * mat_size];
    const int k_max = (H < W) ? H : W;
    for (int k = 0; k < k_max; ++k) // O(n^2 per thread)
    {
        int piv = k;
        float max_v = fabsf(U_mat[k * W + k]);
        for (int i = k + 1; i < H; ++i)
        {
            float v = fabsf(U_mat[i * W + k]);
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (max_v == 0.0f) continue;
        if (piv != k)
        {
            for (int j = k; j < W; ++j)
            {
                float tmp = U_mat[k * W + j];
                U_mat[k * W + j] = U_mat[piv * W + j];
                U_mat[piv * W + j] = tmp;
            }
        }
        for (int i = k + 1; i < H; ++i)
        {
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
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= (unsigned long long)batch * channels) return;
    const int K = (H < W) ? H : W;
    const unsigned long long l_size = (unsigned long long)H * K;
    const unsigned long long u_size = (unsigned long long)K * W;
    float* L_mat = &L[idx * l_size];
    float* U_mat = &U[idx * u_size];

    for (int k = 0; k < K; ++k) // O(n^2 per thread)
    {
        float diag = U_mat[k * W + k];
        if (fabsf(diag) < 1e-12f) continue;
        for (int i = k + 1; i < H; ++i)
        {
            float factor = U_mat[i * W + k] / diag;
            L_mat[i * K + k] = factor;
            for (int j = k; j < W; ++j)
            {
                U_mat[i * W + j] -= factor * U_mat[k * W + j];
            }
        }
    }

}

__global__ void lu_factorization_pivoted(float* __restrict__ L, float* __restrict__ U, int* __restrict__ piv, float* __restrict__ det_sign, const int batch, const int channels, const int H, const int W)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= (unsigned long long)batch * channels) return;
    const int K = (H < W) ? H : W;
    const unsigned long long l_size = (unsigned long long)H * K;
    const unsigned long long u_size = (unsigned long long)H * W;
    float* L_mat = &L[idx * l_size];
    float* U_mat = &U[idx * u_size];
    int* P_arr = (piv != nullptr) ? &piv[idx * H] : nullptr;
    if (P_arr != nullptr) for (int i = 0; i < H; ++i) P_arr[i] = i;
    float sign = 1.0f;

    for (int k = 0; k < K; ++k)
    {
        int p = k;
        float max_v = fabsf(U_mat[k * W + k]);
        for (int i = k + 1; i < H; ++i)
        {
            float v = fabsf(U_mat[i * W + k]);
            if (v > max_v) { max_v = v; p = i; }
        }
        if (p != k)
        {
            sign = -sign;
            if (P_arr != nullptr) { int tmp = P_arr[k]; P_arr[k] = P_arr[p]; P_arr[p] = tmp; }
            for (int j = 0; j < W; ++j)
            {
                float tmp = U_mat[k * W + j];
                U_mat[k * W + j] = U_mat[p * W + j];
                U_mat[p * W + j] = tmp;
            }
            for (int j = 0; j < k; ++j)
            {
                float tmp = L_mat[k * K + j];
                L_mat[k * K + j] = L_mat[p * K + j];
                L_mat[p * K + j] = tmp;
            }
        }
        float diag = U_mat[k * W + k];
        if (fabsf(diag) < 1e-12f) continue;
        for (int i = k + 1; i < H; ++i)
        {
            float factor = U_mat[i * W + k] / diag;
            L_mat[i * K + k] = factor;
            for (int j = k; j < W; ++j)
                U_mat[i * W + j] -= factor * U_mat[k * W + j];
        }
    }
    if (det_sign != nullptr) det_sign[idx] = sign;
}

__global__ void tril_triu_combine_kernel(const float* __restrict__ Lt_dL, const float* __restrict__ dU_Ut, float* __restrict__ M, const int B, const int C, const int K)
{
    const unsigned long long mat = (unsigned long long)K * K;
    const unsigned long long total = (unsigned long long)B * C * mat;
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const unsigned long long r = (idx % mat) / K;
    const unsigned long long c = (idx % mat) % K;
    if (r > c) M[idx] = (Lt_dL != nullptr) ? Lt_dL[idx] : 0.0f;
    else       M[idx] = (dU_Ut != nullptr) ? dU_Ut[idx] : 0.0f;
}

__global__ void solveLX(const float* __restrict__ L, float* __restrict__ X, const int B, const int C, const int H, const int* __restrict__ piv)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= (unsigned long long)B * C * H) return;
    const unsigned long long bc_idx = idx / H;
    const unsigned long long mat_size = (unsigned long long)H * H;
    const unsigned long long h_id = idx % H;
    const unsigned long long bc_off = bc_idx * mat_size;
    const int* P_arr = (piv != nullptr) ? &piv[bc_idx * H] : nullptr;
    for(int i = 0; i < H; ++i)
    {
        float sum = 0.0f;
        for(int j = 0; j < i; ++j) sum += L[bc_off + (unsigned long long)i * H + j] * X[bc_off + (unsigned long long)j * H + h_id];
        float diag = L[bc_off + (unsigned long long)i * H + i];
        const int rhs_col = (P_arr != nullptr) ? P_arr[i] : i;
        X[bc_off + (unsigned long long)i * H + h_id] = (fabsf(diag) > 1e-12f) ? ((static_cast<float>(rhs_col == (int)h_id) - sum) / diag) : 0.0f;
    }

    return;
}

__global__ void permute_rows_add_kernel(const float* __restrict__ src, float* __restrict__ dst, const int* __restrict__ piv, const int B, const int C, const int H)
{
    const unsigned long long mat = (unsigned long long)H * H;
    const unsigned long long total = (unsigned long long)B * C * mat;
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const unsigned long long bc = idx / mat;
    const unsigned long long rem = idx % mat;
    const int r = (int)(rem / H);
    const int c = (int)(rem % H);
    const int dst_r = piv[bc * H + r];
    dst[bc * mat + (unsigned long long)dst_r * H + c] += src[idx];
}

__global__ void solveUy(const float* __restrict__ U, const float* __restrict__ Y, float* __restrict__ X, const int B, const int C, const int H)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned long long)B * C * H) return;
    const unsigned long long bc_idx   = idx / H;
    const unsigned long long h_id     = idx % H;
    const unsigned long long mat_size = (unsigned long long)H * H;
    const unsigned long long bc_off   = bc_idx * mat_size;
    for (int i = H - 1; i >= 0; --i)
    {        
        float sum = 0.0f;
        for (int j = i + 1; j < H; ++j) sum += U[bc_off + (unsigned long long)i * H + j] * X[bc_off + (unsigned long long)j * H + h_id];
        float diag = U[bc_off + (unsigned long long)i * H + i];
        X[bc_off + (unsigned long long)i * H + h_id] = (fabsf(diag) > 1e-12f) ? ((Y[bc_off + (unsigned long long)i * H + h_id] - sum) / diag) : 0.0f;
    }
}

__global__ void schur_backward_kernel(const float* __restrict__ P, const float* __restrict__ D, const float* __restrict__ P_inv,
                                      const float* __restrict__ dP, const float* __restrict__ dD, const float* __restrict__ dP_inv,
                                      float* __restrict__ M_buf, float* __restrict__ G_buf,
                                      float* __restrict__ dX, const int B, const int C, const int H)
{
    const unsigned long long bc = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bc >= (unsigned long long)B * C) return;
    const unsigned long long mat = (unsigned long long)H * H;
    const float* Pm   = P + bc * mat;
    const float* Dm   = D + bc * mat;
    const float* dPm  = (dP     != nullptr) ? (dP     + bc * mat) : nullptr;
    const float* dDm  = (dD     != nullptr) ? (dD     + bc * mat) : nullptr;
    const float* dPim = (dP_inv != nullptr) ? (dP_inv + bc * mat) : nullptr;
    float*       Mm   = M_buf + bc * mat;
    float*       Gm   = G_buf + bc * mat;
    float*       dXm  = dX    + bc * mat;

    for (int k = 0; k < H; ++k)
    {
        for (int l = 0; l < H; ++l)
        {
            float val = 0.0f;
            if (dPm != nullptr)
                for (int r = 0; r < H; ++r) val += Pm[r * H + k] * dPm[r * H + l];
            if (dPim != nullptr)
                for (int r = 0; r < H; ++r) val -= dPim[k * H + r] * Pm[r * H + l];
            if (dDm != nullptr)
            {
                const int r_lo = (k < l) ? k : l;
                for (int r = 0; r <= r_lo; ++r)
                    val += Dm[r * H + k] * dDm[r * H + l];
                const int r_hi = (k > l) ? k : l;
                for (int r = r_hi; r < H; ++r)
                    val -= dDm[k * H + r] * Dm[l * H + r];
            }
            Mm[k * H + l] = val;
        }
    }

    for (int k = 0; k < H; ++k)
    {
        for (int l = k; l < H; ++l) Gm[k * H + l] = (dDm != nullptr) ? dDm[k * H + l] : 0.0f;
        for (int l = 0; l < k; ++l) Gm[k * H + l] = 0.0f;
    }

    for (int dist = 1; dist < H; ++dist)
    {
        for (int l = 0; l + dist < H; ++l)
        {
            const int k = l + dist;
            float rhs = Mm[k * H + l] - Mm[l * H + k];
            for (int p = l + 1; p < k; ++p) rhs -= Gm[k * H + p] * Dm[l * H + p];
            for (int q = l + 1; q < k; ++q) rhs += Dm[q * H + k] * Gm[q * H + l];
            const float denom = Dm[l * H + l] - Dm[k * H + k];
            Gm[k * H + l] = (fabsf(denom) > 1e-7f) ? (rhs / denom) : 0.0f;
        }
    }

    for (int i = 0; i < H; ++i)
    {
        for (int l = 0; l < H; ++l)
        {
            float s = 0.0f;
            for (int k = 0; k < H; ++k) s += Pm[i * H + k] * Gm[k * H + l];
            Mm[i * H + l] = s;
        }
    }
    for (int i = 0; i < H; ++i)
    {
        for (int j = 0; j < H; ++j)
        {
            float s = 0.0f;
            for (int l = 0; l < H; ++l) s += Mm[i * H + l] * Pm[j * H + l];
            dXm[i * H + j] += s;
        }
    }
}

__global__ void augmentedRowReduction(float* __restrict__ X, float* __restrict__ Y, const int B, const int C, const int H)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned long long)B * C) return;

    const unsigned long long mat_size = (unsigned long long)H * H;
    const unsigned long long bc_off   = idx * mat_size;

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
    const unsigned long long bc = blockIdx.x;
    if (bc >= (unsigned long long)B * C) return;
    const unsigned long long mat = (unsigned long long)H * H;
    float* __restrict__ M  = Q + bc * mat; 
    float* __restrict__ Rm = R + bc * mat;
    __shared__ float s_row[THREADSPERBLOCK];
    const int tile = (blockDim.x <= THREADSPERBLOCK) ? (int)blockDim.x : THREADSPERBLOCK;
    for (int i = 0; i < H; ++i)
    {
        float uu = 0.0f;
        for (int t = 0; t < (H + tile - 1) / tile; ++t)
        {
            const int r = t * tile + threadIdx.x;
            if (threadIdx.x < tile) s_row[threadIdx.x] = (r < H) ? M[(unsigned long long)i * H + r] : 0.0f;
            __syncthreads();
            const int tile_end = min(tile, H - t * tile);
            for (int k = 0; k < tile_end; ++k) uu += s_row[k] * s_row[k];
            __syncthreads();
        }
        const float inv_norm = (uu > 1e-10f) ? rsqrtf(uu) : 0.0f;
        if (threadIdx.x == 0) Rm[(unsigned long long)i * H + i] = (uu > 1e-10f) ? sqrtf(uu) : 0.0f;

        for (int j = threadIdx.x; j < H; j += blockDim.x)
        {
            if (j < i) Rm[(unsigned long long)i * H + j] = 0.0f;
            else if (j > i)
            {
                float uv = 0.0f;
                for (int r = 0; r < H; ++r) uv += M[(unsigned long long)i * H + r] * M[(unsigned long long)j * H + r];
                Rm[(unsigned long long)i * H + j] = (uu > 1e-10f) ? (uv * inv_norm) : 0.0f;
                const float scale = (uu > 1e-10f) ? (uv / uu) : 0.0f;
                for (int r = 0; r < H; ++r) M[(unsigned long long)j * H + r] -= scale * M[(unsigned long long)i * H + r];
            }
        }
        __syncthreads();

        if (uu > 1e-10f)
        {
            for (int r = threadIdx.x; r < H; r += blockDim.x) M[(unsigned long long)i * H + r] *= inv_norm;
        }
        __syncthreads();
    }
}

__global__ void gram_schmidt_cols(float* __restrict__ Q, float* __restrict__ R, const int B, const int C, const int H)
{
    const unsigned long long bc = blockIdx.x;
    if (bc >= (unsigned long long)B * C) return;
    const unsigned long long mat = (unsigned long long)H * H;
    float* __restrict__ M  = Q + bc * mat;
    float* __restrict__ Rm = R + bc * mat;
    __shared__ float s_col[THREADSPERBLOCK];
    const int tile = (blockDim.x <= THREADSPERBLOCK) ? (int)blockDim.x : THREADSPERBLOCK;
    for (int i = 0; i < H; ++i)
    {
        float uu = 0.0f;
        for (int t = 0; t < (H + tile - 1) / tile; ++t)
        {
            const int r = t * tile + threadIdx.x;
            if (threadIdx.x < tile) s_col[threadIdx.x] = (r < H) ? M[(unsigned long long)r * H + i] : 0.0f;
            __syncthreads();
            const int tile_end = min(tile, H - t * tile);
            for (int k = 0; k < tile_end; ++k) uu += s_col[k] * s_col[k];
            __syncthreads();
        }
        const float inv_norm = (uu > 1e-10f) ? rsqrtf(uu) : 0.0f;
        if (threadIdx.x == 0) Rm[(unsigned long long)i * H + i] = (uu > 1e-10f) ? sqrtf(uu) : 0.0f;

        for (int j = threadIdx.x; j < H; j += blockDim.x)
        {
            if (j < i) Rm[(unsigned long long)i * H + j] = 0.0f;
            else if (j > i)
            {
                float uv = 0.0f;
                for (int r = 0; r < H; ++r) uv += M[(unsigned long long)r * H + i] * M[(unsigned long long)r * H + j];
                Rm[(unsigned long long)i * H + j] = (uu > 1e-10f) ? (uv * inv_norm) : 0.0f;
                const float scale = (uu > 1e-10f) ? (uv / uu) : 0.0f;
                for (int r = 0; r < H; ++r) M[(unsigned long long)r * H + j] -= scale * M[(unsigned long long)r * H + i];
            }
        }
        __syncthreads();

        if (uu > 1e-10f)
        {
            for (int r = threadIdx.x; r < H; r += blockDim.x) M[(unsigned long long)r * H + i] *= inv_norm;
        }
        __syncthreads();
    }
}

__global__ void frechet_preparation(const float* __restrict__ X, const float* __restrict__ dY, float* __restrict__ dX, const unsigned int B, const unsigned int C, const unsigned int H)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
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
        dX[idx] = X[base + (unsigned long long)w_idx*H + h_idx];
    }
    else if (h_idx >= H && w_idx >= H) {
        // A_11 = X^T
        dX[idx] = X[base + (unsigned long long)(w_idx-H)*H + (h_idx-H)];
    }
    else if (h_idx >= H && w_idx < H) {
        // A_10 = 0
        dX[idx] = 0.f;
    }
    else {
        // A_01 = dY (straight, no transpose — paired with X^T on diagonal)
        dX[idx] = dY[base + (unsigned long long)h_idx*H + (w_idx-H)];
    }
}

__global__ void collect_frechet(const float* __restrict__ dY, float* __restrict__ dX,  const unsigned int B, const unsigned int C, const unsigned int H)
{
    const unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long total = (unsigned long long)B*C*H*H;
    if(idx >= total) return;
    const unsigned long long mat_size = (unsigned long long)H*H;
    const unsigned int b_idx = idx / ((unsigned long long)C*H*H);
    const unsigned int c_idx = (idx / mat_size) % C;
    const unsigned int h_idx = (idx % mat_size) / H;
    const unsigned int w_idx = idx % H;
    const unsigned long long ndx = (unsigned long long)b_idx*4ULL*C*H*H + (unsigned long long)c_idx*4ULL*H*H + (unsigned long long)h_idx*(2ULL*H) + (H + w_idx);
    dX[idx] += dY[ndx];
}



// ================== Image Stuff ================== //

// ============================================================================
// GenerateGrid + GridSample
// Conventions matched to Channel_Concat/ColConcat:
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

