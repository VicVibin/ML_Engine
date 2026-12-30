#pragma once
#include "rtengine.h"

using Text = std::vector<str>;
using BatchText = std::vector<Text>;

static constexpr int WARPS_PER_BLOCK = 16;
static constexpr int MAX_D_PER_LANE = 32;

using FlashAttnKernelFn = void(*)(const float*, const float*, const float*, float*, float*,
                                   int, int, int, int, int, int, int, float, bool);
using FlashAttnBackwardKernelFn = void(*)(const float*, const float*, const float*, const float*, const float*, const float*,
float*, float*, float*, int, int, int, int, int, int, int, float, bool);

template <int D_PER_LANE>
__global__ void flash_attention_forward_kernel(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
float* __restrict__ O, float* __restrict__ L_out, int batch_size, int num_heads, int seq_len_q, int seq_len_kv, int kv_offset,
int head_dim, int Bc, float scale, bool mask)
{
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane     = threadIdx.x % WARP_SIZE;

    const int q_row = blockIdx.x * WARPS_PER_BLOCK + warp_id;   // index into Q's own seq dim
    const int head  = blockIdx.y;
    const int batch = blockIdx.z;
    const bool valid_row = (q_row < seq_len_q);

    extern __shared__ __align__(16) float smem[];
    float* Ks = smem;
    float* Vs = Ks + (size_t)Bc * head_dim;

    float q_reg[D_PER_LANE];
    float o_reg[D_PER_LANE];
    #pragma unroll
    for (int i = 0; i < D_PER_LANE; i++) o_reg[i] = 0.0f;

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const size_t q_bh_offset  = ((size_t)batch * num_heads + head) * (size_t)seq_len_q  * head_dim;
    const size_t kv_bh_offset = ((size_t)batch * num_heads + head) * (size_t)seq_len_kv * head_dim;

    const float* Q_base = Q + q_bh_offset;
    const float* K_base = K + kv_bh_offset;
    const float* V_base = V + kv_bh_offset;
    float*       O_base = O + q_bh_offset;

    if (valid_row) {
        const float* q_ptr = Q_base + (size_t)q_row * head_dim;
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; i++) {
            const int d = lane + i * WARP_SIZE;
            q_reg[i] = (d < head_dim) ? q_ptr[d] : 0.0f;
        }
    }

    const int block_row_lo = blockIdx.x * WARPS_PER_BLOCK;
    const bool block_has_valid_rows = block_row_lo < seq_len_q;
    const int block_row_hi = min(block_row_lo + WARPS_PER_BLOCK - 1, seq_len_q - 1);
    const int kv_limit = block_has_valid_rows ? (mask ? min(seq_len_kv, kv_offset + block_row_hi + 1) : seq_len_kv) : 0;

    const int num_kv_tiles = (kv_limit + Bc - 1) / Bc;
    const int threads_per_block = WARPS_PER_BLOCK * WARP_SIZE;

    const int q_abs = kv_offset + q_row;

    for (int j = 0; j < num_kv_tiles; j++) {
        const int kv_start = j * Bc;
        const int kv_size  = min(Bc, kv_limit - kv_start);
        const float* K_tile = K_base + (size_t)kv_start * head_dim;
        const float* V_tile = V_base + (size_t)kv_start * head_dim;
        const bool vec_ok = (head_dim % 4 == 0) &&
            (((reinterpret_cast<uintptr_t>(K_tile) | reinterpret_cast<uintptr_t>(V_tile) |
               reinterpret_cast<uintptr_t>(Ks) | reinterpret_cast<uintptr_t>(Vs)) & 15u) == 0u);

        if (vec_ok) {
            const int vec_count = (kv_size * head_dim) / 4;
            const float4* K4 = reinterpret_cast<const float4*>(K_tile);
            const float4* V4 = reinterpret_cast<const float4*>(V_tile);
            float4* Ks4 = reinterpret_cast<float4*>(Ks);
            float4* Vs4 = reinterpret_cast<float4*>(Vs);
            for (int idx = threadIdx.x; idx < vec_count; idx += threads_per_block) {
                Ks4[idx] = K4[idx];
                Vs4[idx] = V4[idx];
            }
        } else {
            for (int idx = threadIdx.x; idx < kv_size * head_dim; idx += threads_per_block) {
                Ks[idx] = K_tile[idx];
                Vs[idx] = V_tile[idx];
            }
        }
        __syncthreads();

        if (valid_row) {
            const int r_end = mask ? min(kv_size, max(0, q_abs - kv_start + 1)) : kv_size;
            for (int r = 0; r < r_end; r++) {
                const float* k_row = Ks + (size_t)r * head_dim;
                const float* v_row = Vs + (size_t)r * head_dim;

                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < D_PER_LANE; i++) {
                    const int d = lane + i * WARP_SIZE;
                    if (d < head_dim) partial += q_reg[i] * k_row[d];
                }
                #pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
                    partial += __shfl_xor_sync(0xffffffff, partial, offset);
                const float score = partial * scale;

                const float m_new = fmaxf(m_i, score);
                const float correction = expf(m_i - m_new);
                const float p = expf(score - m_new);

                l_i = l_i * correction + p;
                #pragma unroll
                for (int i = 0; i < D_PER_LANE; i++) {
                    const int d = lane + i * WARP_SIZE;
                    if (d < head_dim) o_reg[i] = o_reg[i] * correction + p * v_row[d];
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        float* o_ptr = O_base + (size_t)q_row * head_dim;
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; i++) {
            const int d = lane + i * WARP_SIZE;
            if (d < head_dim) o_ptr[d] = o_reg[i] * inv_l;
        }
        if (lane == 0 && L_out != nullptr) {
            const size_t row_stat_idx = ((size_t)batch * num_heads + head) * seq_len_q + q_row;
            L_out[row_stat_idx] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -INFINITY;
        }
    }
}

template <int D_PER_LANE>
__global__ void flash_attention_backward_kernel(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
const float* __restrict__ O, const float* __restrict__ dO, const float* __restrict__ L, float* __restrict__ dQ, float* __restrict__ dK,
float* __restrict__ dV, int batch_size, int num_heads, int seq_len_q, int seq_len_kv, int kv_offset, int head_dim, int Bc, float scale, bool mask)
{
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane     = threadIdx.x % WARP_SIZE;

    const int q_row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int head  = blockIdx.y;
    const int batch = blockIdx.z;
    const bool valid_row = (q_row < seq_len_q);

    extern __shared__ __align__(16) float smem[];
    float* Ks = smem;
    float* Vs = Ks + (size_t)Bc * head_dim;

    float q_reg[D_PER_LANE];
    float do_reg[D_PER_LANE];
    float o_reg[D_PER_LANE];
    float dq_reg[D_PER_LANE];
    #pragma unroll
    for (int i = 0; i < D_PER_LANE; i++) dq_reg[i] = 0.0f;

    const size_t q_bh_offset  = ((size_t)batch * num_heads + head) * (size_t)seq_len_q  * head_dim;
    const size_t kv_bh_offset = ((size_t)batch * num_heads + head) * (size_t)seq_len_kv * head_dim;
    const float* Q_base  = Q  + q_bh_offset;
    const float* K_base  = K  + kv_bh_offset;
    const float* V_base  = V  + kv_bh_offset;
    const float* O_base  = O  + q_bh_offset;
    const float* dO_base = dO + q_bh_offset;
    float* dQ_base = dQ + q_bh_offset;
    float* dK_base = dK + kv_bh_offset;
    float* dV_base = dV + kv_bh_offset;

    float L_i = 0.0f;
    float D_i = 0.0f;

    if (valid_row) {
        const float* q_ptr  = Q_base  + (size_t)q_row * head_dim;
        const float* do_ptr = dO_base + (size_t)q_row * head_dim;
        const float* o_ptr  = O_base  + (size_t)q_row * head_dim;

        float partial_D = 0.0f;
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; i++)
        {
            const int d = lane + i * WARP_SIZE;
            q_reg[i]  = (d < head_dim) ? q_ptr[d]  : 0.0f;
            do_reg[i] = (d < head_dim) ? do_ptr[d] : 0.0f;
            o_reg[i]  = (d < head_dim) ? o_ptr[d]  : 0.0f;
            partial_D += do_reg[i] * o_reg[i];
        }
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) partial_D += __shfl_xor_sync(0xffffffff, partial_D, offset);
        D_i = partial_D;

        const size_t row_stat_idx = ((size_t)batch * num_heads + head) * (size_t)seq_len_q + q_row;
        L_i = L[row_stat_idx];
    }

    const int block_row_lo = blockIdx.x * WARPS_PER_BLOCK;
    const bool block_has_valid_rows = block_row_lo < seq_len_q;
    const int block_row_hi = min(block_row_lo + WARPS_PER_BLOCK - 1, seq_len_q - 1);
    const int kv_limit = block_has_valid_rows ? (mask ? min(seq_len_kv, kv_offset + block_row_hi + 1) : seq_len_kv) : 0;

    const int num_kv_tiles = (kv_limit + Bc - 1) / Bc;
    const int threads_per_block = WARPS_PER_BLOCK * WARP_SIZE;
    const int q_abs = kv_offset + q_row;

    for (int j = 0; j < num_kv_tiles; j++) {
        const int kv_start = j * Bc;
        const int kv_size  = min(Bc, kv_limit - kv_start);
        const float* K_tile = K_base + (size_t)kv_start * head_dim;
        const float* V_tile = V_base + (size_t)kv_start * head_dim;
        const bool vec_ok = (head_dim % 4 == 0) &&
            (((reinterpret_cast<uintptr_t>(K_tile) | reinterpret_cast<uintptr_t>(V_tile) |
               reinterpret_cast<uintptr_t>(Ks) | reinterpret_cast<uintptr_t>(Vs)) & 15u) == 0u);

        if (vec_ok) {
            const int vec_count = (kv_size * head_dim) / 4;
            const float4* K4 = reinterpret_cast<const float4*>(K_tile);
            const float4* V4 = reinterpret_cast<const float4*>(V_tile);
            float4* Ks4 = reinterpret_cast<float4*>(Ks);
            float4* Vs4 = reinterpret_cast<float4*>(Vs);
            for (int idx = threadIdx.x; idx < vec_count; idx += threads_per_block) {
                Ks4[idx] = K4[idx];
                Vs4[idx] = V4[idx];
            }
        } else {
            for (int idx = threadIdx.x; idx < kv_size * head_dim; idx += threads_per_block) {
                Ks[idx] = K_tile[idx];
                Vs[idx] = V_tile[idx];
            }
        }
        __syncthreads();

        if (valid_row) {
            const int r_end = mask ? min(kv_size, max(0, q_abs - kv_start + 1)) : kv_size;
            for (int r = 0; r < r_end; r++) {
                const float* k_row = Ks + (size_t)r * head_dim;
                const float* v_row = Vs + (size_t)r * head_dim;

                float partial_s  = 0.0f;
                float partial_dp = 0.0f;
                #pragma unroll
                for (int i = 0; i < D_PER_LANE; i++) {
                    const int d = lane + i * WARP_SIZE;
                    if (d < head_dim) {
                        partial_s  += q_reg[i]  * k_row[d];
                        partial_dp += do_reg[i] * v_row[d];
                    }
                }
                #pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    partial_s  += __shfl_xor_sync(0xffffffff, partial_s, offset);
                    partial_dp += __shfl_xor_sync(0xffffffff, partial_dp, offset);
                }

                const float score = partial_s * scale;
                const int kv_row = kv_start + r;
                const float p_ij = expf(score - L_i);
                const float dscore = p_ij * (partial_dp - D_i) * scale;

                float* dK_row = dK_base + (size_t)kv_row * head_dim;
                float* dV_row = dV_base + (size_t)kv_row * head_dim;

                #pragma unroll
                for (int i = 0; i < D_PER_LANE; i++)
                {
                    const int d = lane + i * WARP_SIZE;
                    if (d < head_dim)
                    {
                        dq_reg[i] += dscore * k_row[d];
                        atomicAdd(&dK_row[d], dscore * q_reg[i]);
                        atomicAdd(&dV_row[d], p_ij   * do_reg[i]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        float* dq_ptr = dQ_base + (size_t)q_row * head_dim;
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; i++) {
            const int d = lane + i * WARP_SIZE;
            if (d < head_dim) atomicAdd(&dq_ptr[d], dq_reg[i]);
        }
    }
}

template <int N>
void dispatch_kernel(int d_per_lane, FlashAttnKernelFn& kernel)
{
    if (d_per_lane == N) { kernel = flash_attention_forward_kernel<N>; return; }
    if constexpr (N > 1) { dispatch_kernel<N - 1>(d_per_lane, kernel); }
}

template <int N>
void dispatch_backward_kernel(int d_per_lane, FlashAttnBackwardKernelFn& kernel)
{
    if (d_per_lane == N) { kernel = flash_attention_backward_kernel<N>; return; }
    if constexpr (N > 1) { dispatch_backward_kernel<N - 1>(d_per_lane, kernel); }
}

struct BatchTexts
{
    BatchText encoder;
    BatchText decoder;
    BatchText target;
    BatchTexts(int batch_size,int clen):encoder(batch_size,Text(clen+1)),decoder(batch_size,Text(clen+1)),target(batch_size,Text(clen+1)){}
};

struct KVCache 
{
    graph K;        // [max_len, hidden]
    graph V;        // [max_len, hidden]
    int max_len;
    int hidden;
    int pos = 1;    // 1-based RoPE offset of the next row written; advanced by the append lambda
    int kv_offset = 0;
    KVCache(int max_len, int hidden);
    ~KVCache();
    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;
    // Wires K_new/V_new into the cache graph. Q_new (the roped query) is taken as an input so the
    // query is rotated at the current pos before the append advances it.
    void append(const graph& K_new, const graph& V_new, const graph& Q_new = nullptr);
    int  len() const { return K ? K->dim[2] : 0; }
    void reset();
    void free();
};

class TextualEmbedding
{
public:
    std::random_device rd;
                   // GPU embedding memory space [MAX_VOCAB_SIZE x embed_dim]
    int* encoder_keys;                       // [MAX_BATCH_SIZE x MAX_CONTEXT_LEN], changes each batch
    int* decoder_keys;                       // [MAX_BATCH_SIZE x MAX_CONTEXT_LEN], changes each batch
    int* target_keys;                        // [MAX_BATCH_SIZE x MAX_CONTEXT_LEN], changes each batch
    Text input_text;
    std::unordered_map<str, int> WordSpace;
    std::unordered_map<int, str> KeySpace;
    std::unordered_set<str> Vocabulary;
    const int MAX_BATCH_SIZE, MAX_CONTEXT_LEN, MAX_VOCAB_SIZE;
    const int embed_dim;
    const int tpb = THREADSPERBLOCK;
    Parameter EmbedSpace; 

private:
    str preprocessWord(const str& word);
    int wordKey(const str& raw_word); // vocabulary index of a word (falls back to <unk>), INT_MIN for empty words

public:
    TextualEmbedding(const int embed_dim, const int batch_size = 128, const int max_c_len = 64, const int max_vocab_size = 10000, const bool for_LLM = false);
    ~TextualEmbedding();
    void updateVocabulary(const Text& texts);
    void encodeText(const Text& texts, const str key, const int batch_idx = 0);
    void rencodeText(const Text& texts, const str key, const int batch_idx = 0, const int start_idx = 0);
    void encodeBatch(const BatchText& batch_texts, const str key);
    void key_forward(const graph& X, const int clen, const str key);

    graph forward(std::shared_ptr<BatchText> data, const str key, const int batch = 0, const int C = 0);
    void rforward(const graph& X, const str key, const int start_idx = 0);
    Text cleanPrompt(const str& raw_text) const;
    void save(const str& filepath) const;
    void load(const str& filepath);
    void load_replace(const str& filepath);
};

class DataLoading
{
private:
    const Text& Database;
    std::mt19937 gen;
    std::uniform_int_distribution<int> dist;
    std::unordered_set<int> used_indices;
    const str START_TOKEN = "<START>";
    const str END_TOKEN   = "<END>";
    const str PAD_TOKEN   = "<PAD>";
    const str UNK_TOKEN   = "<UNK>";
    const str MASK_TOKEN  = "<MASK>";

public:
    TextualEmbedding& embedder;
    const int batch_size;
    const int context_len;

    DataLoading(TextualEmbedding& embed_ref, const Text& db, const int batch, const int context);
    BatchTexts load_data();
    BatchTexts load_lm_data();
    BatchText  pure_data();

    // Both overloads now just select/alias the right BatchText field and
    // delegate to embedder.forward(), which owns the full node lifecycle.
    graph forward(std::shared_ptr<BatchTexts> dataset, const str type = "E");
    graph forward(std::shared_ptr<BatchText> dataset);

    graph key_forward(std::shared_ptr<BatchText> dataset);
    graph mask_forward(const graph& encoder, const graph& mask);
};

class MultiHeadAttention
{
public:
    const int embed_dim;
    const int hidden;
    const int num_heads;
    int head_dim;
    str name;
    RTLinear q, k, v, o;

    MultiHeadAttention(const int embed_dim, const int hidden, const int num_heads, const str& name = "MultiHeadAttention"); 
    void save(std::ofstream& f) const;
    void load(std::ifstream& f);
    void old_save(std::ofstream& f) const;
    void old_load(std::ifstream& f);

    graph forward(const graph& X, const int* pos = nullptr, const bool mask = false); 
    graph cross_forward(const graph& X, const graph& Y, const int* pos = nullptr);
    graph cached_forward(const graph& X_new, KVCache& cache, bool mask = true); // RoPE position is read from cache.pos
    graph cached_cross_forward(const graph& X_new, KVCache& cache, const int* pos = nullptr);
};

class FlashAttention
{
public:
    const int embed_dim;
    const int hidden;
    const int num_heads;
    int head_dim;
    str name;
    bool per_head_rope = false; // true: RoPE frequencies restart per head instead of spanning the full hidden width
    RTLinear q, k, v, o;

    FlashAttention(const int embed_dim, const int hidden, const int num_heads, const str& name = "MultiHeadAttention"); 
    void save(std::ofstream& f) const;
    void load(std::ifstream& f);
    void old_save(std::ofstream& f) const;
    void old_load(std::ifstream& f);

    graph forward(const graph& X, const int* pos = nullptr, const bool mask = false); 
    graph flash(const graph& Q, const graph& K, const graph& V, const bool mask);
    graph rtflash(const graph& Q, const graph& K, const graph& V, const bool mask);
    graph rtflash_kv(const graph& Q, const graph& K, const graph& V, const bool mask, const int override = -1);
    graph cross_forward(const graph& X, const graph& Y, const int* pos = nullptr);
    graph cached_forward(const graph& X_new, KVCache& cache, bool mask = true); // RoPE position is read from cache.pos
    graph cached_cross_forward(const graph& X_new, KVCache& cache, const int* pos = nullptr);
};

class FixedFlashAttention
{
public:
    const int embed_dim;
    const int hidden;
    const int num_heads;
    int head_dim;
    str name;
    bool per_head_rope = false; // true: RoPE frequencies restart per head instead of spanning the full hidden width
    Linear q, k, v, o;

    FixedFlashAttention(const int embed_dim, const int hidden, const int num_heads, const str& name = "MultiHeadAttention"); 
    void save(std::ofstream& f) const;
    void load(std::ifstream& f);
    void old_save(std::ofstream& f) const;
    void old_load(std::ifstream& f);

    graph forward(const graph& X, const bool mask = false); 
    graph flash(const graph& Q, const graph& K, const graph& V, const bool mask);
};

