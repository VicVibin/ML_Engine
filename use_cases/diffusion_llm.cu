#include <transformer.h>
#include "text_loader.h"

struct GenState
{
    int*   finalized    = nullptr; // C
    float* confidence   = nullptr; // C
    int*   argmax_tok   = nullptr; // C
    int*   reveal_pos_d = nullptr; // <= C
    int*   reveal_tok_d = nullptr; // <= C
    int*   banned       = nullptr; // V
    int    capacity     = 0;

    void ensure(int total)
    {
        if (capacity >= total) return;
        if (finalized)
        {
            cudaFree(finalized); cudaFree(confidence); cudaFree(argmax_tok);
            cudaFree(reveal_pos_d); cudaFree(reveal_tok_d);
        }
        SafeCudaMalloc("Gen Finalized",  finalized,    total);
        SafeCudaMalloc("Gen Confidence", confidence,   total);
        SafeCudaMalloc("Gen ArgmaxTok",  argmax_tok,   total);
        SafeCudaMalloc("Gen RevealPos",  reveal_pos_d, total);
        SafeCudaMalloc("Gen RevealTok",  reveal_tok_d, total);
        capacity = total;
    }
    void ban(const std::vector<int>& flags)
    {
        if (banned) cudaFree(banned);
        SafeCudaMalloc("Gen Banned", banned, flags.size());
        cudaMemcpy(banned, flags.data(), flags.size() * sizeof(int), cudaMemcpyHostToDevice);
    }
    ~GenState(){
        if (banned) cudaFree(banned);
        if (finalized)
        {
            cudaFree(finalized); cudaFree(confidence); cudaFree(argmax_tok);
            cudaFree(reveal_pos_d); cudaFree(reveal_tok_d);
        }
    }
};

__global__ void SampleRowsKernel(const float* __restrict__ probs, const int*   __restrict__ finalized, const int* __restrict__ banned, float* __restrict__ out_conf,
int*   __restrict__ out_idx, const unsigned int V, const unsigned int rows, const float temperature, const uint64_t seed)
{
    const unsigned int row = blockIdx.x;
    if (row >= rows) return;
    if (finalized[row])
    {
        if (threadIdx.x == 0) out_conf[row] = -1.0f;
        return;
    }
    const float* row_ptr = probs + (size_t)row * V;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, (unsigned long long)row * blockDim.x + threadIdx.x, 0, &state);
    float best_val = -FLT_MAX;
    int   best_idx = 0;
    for (unsigned int v = threadIdx.x; v < V; v += blockDim.x)
    {
        const float gumbel = -logf(-logf(curand_uniform(&state) * 0.999999f));
        if (banned[v]) continue;
        const float val = logf(row_ptr[v] + 1e-30f) + temperature * gumbel;
        if (val > best_val) { best_val = val; best_idx = (int)v; }
    }

    extern __shared__ unsigned char smem_raw[];
    float* s_val = reinterpret_cast<float*>(smem_raw);
    int*   s_idx = reinterpret_cast<int*>(s_val + blockDim.x);
    s_val[threadIdx.x] = best_val;
    s_idx[threadIdx.x] = best_idx;
    __syncthreads();

    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride && s_val[threadIdx.x + stride] > s_val[threadIdx.x])
        {
            s_val[threadIdx.x] = s_val[threadIdx.x + stride];
            s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        out_conf[row] = row_ptr[s_idx[0]];
        out_idx[row]  = s_idx[0];
    }
}

__global__ void RevealKernel( int* __restrict__ keys, int* __restrict__ finalized, const int* __restrict__ reveal_positions, const int* __restrict__ reveal_tokens, const unsigned int k)
{
    const unsigned int t = threadIdx.x + blockIdx.x * blockDim.x;
    if (t >= k) return;
    const int pos = reveal_positions[t];
    keys[pos]      = reveal_tokens[t];
    finalized[pos] = 1;
}

__global__ void greaterthanbool(const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ Z, 
    const unsigned int last_dim, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(idx >= total) return;
    const unsigned int m_idx = idx / last_dim;
    Z[idx] = (X[idx] > Y[m_idx]) ? 1.0 : 0.0;
}

__global__ void lessthanbool(const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ Z,
    const unsigned int last_dim, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x + blockDim.x * blockIdx.x;
    if(idx >= total) return;
    const unsigned int m_idx = idx / last_dim;
    Z[idx] = (X[idx] < Y[m_idx]) ? 1.0 : 0.0;
}

inline graph operator >(const graph& X, const graph& scalar)
{
    if(scalar->dim[0] != X->dim[0] || scalar->total != X->dim[0])
    {
        printf("Operator > between %s and %s needs a (B,1,1,1) threshold\n", X->op_name.c_str(), scalar->op_name.c_str());
        Dimension(X); Dimension(scalar); 
        std::exit(1);
    }
    auto node = GraphOperations::like(X, X->op_name + " > " + scalar->op_name);
    node->inputs = {X, scalar};
    const unsigned int last_dim = node->total / node->dim[0];
    const unsigned int tpb = THREADSPERBLOCK;
    const unsigned int bpg = (node->total+tpb-1)/tpb;
    node->forward = [=](){greaterthanbool<<<bpg, tpb>>>(X->output, scalar->output, node->output, last_dim, node->total);};
    return node;
}

inline graph operator <(const graph& X, const graph& scalar)
{
    if(scalar->dim[0] != X->dim[0] || scalar->total != X->dim[0])
    {
        printf("Operator < between %s and %s needs a (B,1,1,1) threshold\n", X->op_name.c_str(), scalar->op_name.c_str());
        Dimension(X); Dimension(scalar);
        std::exit(1);
    }
    auto node = GraphOperations::like(X, X->op_name + " < " + scalar->op_name);
    node->inputs = {X, scalar};
    const unsigned int last_dim = node->total / node->dim[0];
    const unsigned int tpb = THREADSPERBLOCK;
    const unsigned int bpg = (node->total+tpb-1)/tpb;
    node->forward = [=](){lessthanbool<<<bpg, tpb>>>(X->output, scalar->output, node->output, last_dim, node->total);};
    return node;
}

__global__ void elbo_divisor_kernel(const float* __restrict__ T, float* __restrict__ out, const float seq_len, const unsigned int n)
{
    const unsigned int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n) return;
    out[i] = seq_len * (1.0f - T[i]); 
}

graph elbo_divisor(const graph& T, const int seq_len)
{
    auto node = GraphOperations::like(T, "ELBO Divisor");
    node->inputs = {T};
    const unsigned int n = node->total;
    const unsigned int tpb = THREADSPERBLOCK;
    const unsigned int bpg = (n + tpb - 1) / tpb;
    node->forward = [=](){ elbo_divisor_kernel<<<bpg, tpb>>>(T->output, node->output, (float)seq_len, n); };
    return node;
}

__global__ void key_mce_kernel(const float* __restrict__ X, const float* __restrict__ keys, const float* __restrict__ mask, const float* __restrict__ norm, 
    float* __restrict__ output, const unsigned int row, const unsigned int vocab, const float scale, const unsigned int total, const bool deriv)
{
    const unsigned int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= total) return;
    const float key = keys[idx];
    if (key < 0.0f || key >= vocab) return;
    const size_t t_idx = (size_t)idx * vocab + (unsigned int)key;
    const float weight = mask[idx] * scale / fmaxf(norm[idx / row], 1.0f);
    const float prob = fmaxf(X[t_idx], 1e-7f);
    if (deriv) output[t_idx] -= weight / prob;
    else atomicAdd(output, -weight * logf(prob));
}

graph KeyMaskCrossEntropy(const graph& prediction, const graph& mask, const graph& keys, const graph& norm)
{
    if (keys->total * prediction->dim[3] != prediction->total || mask->total != keys->total || norm->total != prediction->dim[0])
    {
        printf("KeyMaskCrossEntropy needs (B,1,C,V) predictions, B x C keys and mask, and B divisors \n");
        Dimension(prediction); Dimension(mask); Dimension(keys); Dimension(norm);
        std::exit(1);
    }
    auto node = GraphOperations::Make("Key Cross Entropy Loss", {1, 1, 1, 1});
    node->inputs = {prediction, mask, keys, norm};
    const unsigned int n = keys->total;
    const unsigned int tpb = THREADSPERBLOCK;
    const unsigned int bpg = (n + tpb - 1) / tpb;
    const unsigned int row = n / prediction->dim[0];
    const unsigned int vocab = prediction->dim[3];
    const float scale = 1.0f / prediction->dim[0];
    node->forward = [=]()
    {
        WriteValueAt(node, 0.0f);
        key_mce_kernel<<<bpg, tpb>>>(prediction->output, keys->output, mask->output, norm->output, node->output, row, vocab, scale, n, false);
    };
    node->backward = [=]()
    {
        key_mce_kernel<<<bpg, tpb>>>(prediction->output, keys->output, mask->output, norm->output, prediction->grad, row, vocab, scale, n, true);
    };
    return node;
}

class TransformerBlock
{
private:
    FlashAttention mha;
    TimeMLPBlock fc1, fc2;  
public:
    TransformerBlock(const int emb, const int hid, const int n_heads) :
    mha(emb, hid, n_heads, "MHA"), fc1(emb, 2*emb), fc2(2*emb, emb){mha.per_head_rope = true;}
    void save(std::ofstream &f) const{mha.save(f); fc1.save(f); fc2.save(f);}
    void load(std::ifstream &f) {mha.load(f); fc1.load(f); fc2.load(f);}
    
    graph forward(const graph& input)
    {
        // Pre-LN Attention
        auto norm_input = GraphOperations::VectorNorm(input);
        auto Att1       = mha.forward(norm_input);
        auto Res1       = input + Att1;  
    
        // Pre-LN MLP
        auto norm_res1  = GraphOperations::VectorNorm(Res1);
        auto F1         = fc1.forward(norm_res1);
        auto FN1        = GraphOperations::SILU(F1); 
        auto F2         = fc2.forward(FN1);
        auto Blk1       = Res1 + F2;   
        return Blk1;
    }


};

class DiffusionLLM
{
private:
    DataLoading& dl;
    const int batch, context_len;
    TransformerBlock T1, T2, T3;
    Linear P;
public:
    DiffusionLLM(DataLoading& dl,  const int b, const int c_len, const int embed, const int hidden) : dl(dl), batch(b), context_len(c_len),
    T1(embed,hidden, 8),T2(embed,hidden,8),T3(embed,hidden,8), P(embed, dl.embedder.Vocabulary.size()){} 

    graph forward(const graph& encoder)
    {
        auto t1 = T1.forward(encoder);
        auto t2 = T2.forward(t1);
        auto t3 = T3.forward(t2);
        auto normed = GraphOperations::VectorNorm(t3); // final per-token norm (pre-LN stack)
        auto proj = P.forward(normed);
        auto output = GraphOperations::SOFTMAX(proj);
        return output;
    }

    std::pair<std::shared_ptr<BatchText>, graph> loss_graph()
    {
        // Masking the data and the target
        auto data = std::make_shared<BatchText>(batch, Text(context_len));
        auto encoding = dl.forward(data);
        auto keys = dl.key_forward(data); // B x 1 x 1 x C
        keys->reshape({batch, 1, context_len, 1}); // B x 1 x C x 1
        auto key_noise = GraphOperations::UniformNoise_like(keys, 0.0, 1.0); key_noise->op_name = "Key Noise"; // B x 1 
        auto T = GraphOperations::UniformNoise_like(GraphOperations::Make("Mask Noise", {batch, 1, 1, 1}), 0.0, 1.0); // B x1
        T->op_name = "Noise";
        auto mask = (key_noise > T);  mask->op_name = "Mask"; // B x C > B x 1 = // B x C
        auto mask_encoder = dl.mask_forward(encoding, mask); mask_encoder->op_name = "Encoded Mask"; // fills every key with 1 mask with <MASK> embedding
        auto prediction = forward(mask_encoder); prediction->op_name = "Prediction";
        auto divisor = elbo_divisor(T, context_len); // B x 1 x 1 x 1
        auto loss = KeyMaskCrossEntropy(prediction, mask, keys, divisor); loss->op_name = "Loss";
        return {data, loss};
    }
    
    void train(const int num_batches, const int percent, const bool model_save, const str mod_path, const bool embed_save, const str embed_path, const int save_every = 500)
    {
        GraphOperations go;
        auto [batch_data, loss] = loss_graph(); 
        go.nodes = topological_sort(loss);
        go.ParamCount();
        for (int batch_idx = 0; batch_idx < num_batches; ++batch_idx)
        {
            *batch_data = dl.pure_data(); 
            go.zero_grad();
            if(!(batch_idx % percent))
            {  
                go.forward(nullptr, true);
                isNan(loss);
                const float new_loss = ReadValueAt(loss, 0); 
                printf("Loss: %f | Batch: %i \n", new_loss, batch_idx);
            } 
            else go.forward();
            go.backward();
            go.ParameterUpdate(nullptr, false, 1e-4f);
            if(!((batch_idx + 1) % save_every)) 
            {
                if(model_save) save(mod_path);
                if(embed_save) dl.embedder.save(embed_path);
            }
        }
        if(model_save) save(mod_path);
        if(embed_save) dl.embedder.save(embed_path);
        go.clear_graph();
    }

    void save(const str& filename) const
    {
        std::ofstream f(filename, std::ios::binary);
        if (!f) {
            std::cerr << "Error opening file for saving: " << filename << std::endl;
            std::exit(1);
        }
        T1.save(f); T2.save(f); T3.save(f); P.save(f);
        f.close();
        std::cout << "Model saved successfully to " << filename << "\n";
    }
    
    void load(const str& filename)
    {
        std::ifstream f(filename, std::ios::binary);
        if (!f) {
            std::cerr << "Error opening file for loading: " << filename << std::endl;
            std::exit(1);
        }
        T1.load(f); T2.load(f); T3.load(f); P.load(f);
        f.close();
        std::cout << "Model loaded successfully from " << filename << "\n";
    }

    Text generate(const int max_steps, const float temperature = 0.8f)
    {
        GraphOperations go;
        const int V         = dl.embedder.Vocabulary.size();
        const int num_steps = std::max(1, std::min(max_steps, context_len));
        const auto mask_it  = dl.embedder.WordSpace.find("<mask>");
        if (mask_it == dl.embedder.WordSpace.end())
        {
            printf("generate: <mask> token is missing from the vocabulary \n");
            std::exit(1);
        }
        const int mask_idx  = mask_it->second;
        std::vector<int> banned(V, 0);
        for (const str& token : {"<start>", "<end>", "<unk>", "<pad>", "<mask>"})
        {
            const auto it = dl.embedder.WordSpace.find(token);
            if (it != dl.embedder.WordSpace.end() && it->second < V) banned[it->second] = 1;
        }
        std::mt19937_64 rng(std::random_device{}());
        const unsigned int tpb = THREADSPERBLOCK;
        const unsigned int rows = (unsigned int)context_len; // batch = 1
        GenState gen_state; 
        gen_state.ensure(context_len);
        gen_state.ban(banned);

        fillKernel<<<(rows+tpb-1)/tpb, tpb>>>(dl.embedder.encoder_keys, mask_idx, rows);
        fillKernel<<<(rows+tpb-1)/tpb, tpb>>>(gen_state.finalized, 0, rows);
        auto encoding   = dl.embedder.forward(nullptr, "E", 1, rows); Dimension(encoding);
        auto prediction = forward(encoding);
        go.nodes = topological_sort(prediction);

        std::vector<float> host_conf(context_len);
        std::vector<int>   host_tok(context_len);
        std::vector<int>   reveal_pos_h, reveal_tok_h;
        reveal_pos_h.reserve(context_len);
        reveal_tok_h.reserve(context_len);

        int num_revealed = 0;

        for (int step = 0; step < num_steps; ++step)
        {
            go.forward();

            const unsigned int smem = tpb * (unsigned int)(sizeof(float) + sizeof(int));
            SampleRowsKernel<<<rows, tpb, smem>>>(prediction->output, gen_state.finalized, gen_state.banned, gen_state.confidence, gen_state.argmax_tok, V, rows, temperature, rng());
            cudaMemcpy(host_conf.data(), gen_state.confidence, rows * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(host_tok.data(),  gen_state.argmax_tok, rows * sizeof(int),   cudaMemcpyDeviceToHost);
            const bool last_step = (step == num_steps - 1);
            std::vector<std::pair<float,int>> candidates;
            candidates.reserve(context_len - num_revealed);
            for (int i = 0; i < context_len; ++i) if (host_conf[i] >= 0.0f) candidates.push_back({host_conf[i], i});

            reveal_pos_h.clear();
            reveal_tok_h.clear();

            if (last_step)
            {
                for (auto& [conf, i] : candidates)
                {
                    reveal_pos_h.push_back(i);
                    reveal_tok_h.push_back(host_tok[i]);
                }   
            }
            else
            {
                const int target_revealed = (int)std::round(context_len * (float)(step + 1) / num_steps);
                const int to_reveal_now = std::max(0, target_revealed - num_revealed);
                const int k = (int)std::min((size_t)to_reveal_now, candidates.size());

                std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end(),
                               [](const auto& a, const auto& b){ return a.first > b.first; });

                for (int t = 0; t < k; ++t)
                {
                    reveal_pos_h.push_back(candidates[t].second);
                    reveal_tok_h.push_back(host_tok[candidates[t].second]);
                }
                num_revealed += k;
            }

            if (!reveal_pos_h.empty())
            {
                const unsigned int k = (unsigned int)reveal_pos_h.size();
                cudaMemcpy(gen_state.reveal_pos_d, reveal_pos_h.data(), k * sizeof(int), cudaMemcpyHostToDevice);
                cudaMemcpy(gen_state.reveal_tok_d, reveal_tok_h.data(), k * sizeof(int), cudaMemcpyHostToDevice);
                RevealKernel<<<(k+tpb-1)/tpb, tpb>>>(dl.embedder.encoder_keys, gen_state.finalized,
                                                   gen_state.reveal_pos_d, gen_state.reveal_tok_d, k);
            }

            if (last_step) break;
            }   

            std::vector<int> final_keys(context_len);
            cudaMemcpy(final_keys.data(), dl.embedder.encoder_keys, context_len * sizeof(int), cudaMemcpyDeviceToHost);

            Text output(context_len);
            for (int i = 0; i < context_len; ++i) output[i] = dl.embedder.KeySpace.at(final_keys[i]);
            go.clear_graph();
            return output;
    }

};

int main()
{
    const int MAX_VOCAB_SIZE = 22600;
    const int MAX_BATCH_SIZE = 32;
    const int MAX_CONTEXT_LEN = 512;
    const int EMBED_DIM = 512;
    const int context_len = 256;
    const int HIDDEN_DIM = 1024;

    GraphOperations go;
    TextualEmbedding embedder(EMBED_DIM, MAX_BATCH_SIZE, MAX_CONTEXT_LEN, MAX_VOCAB_SIZE, true);
    Text Db = LoadStory("../sherlock");
    Text Database = read_words(Db, 0, Db.size());
    DataLoading dl(embedder, Database, MAX_BATCH_SIZE, context_len);
    //embedder.updateVocabulary(Database);
    const str embed_path = "../dl_embed.temp";
    embedder.load(embed_path);
    if(embedder.Vocabulary.size() <= 5)
    {
        printf("No vocabulary was loaded from %s \n", embed_path.c_str());
        std::exit(1);
    }
    DiffusionLLM dlm(dl,MAX_BATCH_SIZE, context_len, EMBED_DIM, HIDDEN_DIM);
    dlm.load("../dlm.bin");
    //dlm.train(100000, 1, true, "../dlm.bin", true, embed_path, 10);
    Text output = dlm.generate(context_len);

    Reading(output);

    return 0;
}



