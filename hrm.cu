#include <text_loader.h>
#include <transformer.h>
using str = std::string;
using vecf = std::vector<float>;
using Array = std::vector<int>;  
using BatchArray = std::vector<Array>;
static constexpr float DROP_PROB = 0.1;
static constexpr int ALL = 0;
static constexpr int SPLIT_SEED = 2024;

struct SudokuData
{
    std::vector<uint8_t> input, target; // [boards x 81]
    int boards = 0;
};

std::shared_ptr<SudokuData> ReadCSV(const str& filepath, const int num_rows = 0)
{
    std::ifstream file(filepath);
    if (!file.is_open()) { std::cerr << "Could not open file: " << filepath << "\n"; std::exit(1); }

    auto data = std::make_shared<SudokuData>();
    str line, id, clues, solution;
    while ((num_rows == 0 || data->boards < num_rows) && std::getline(file, line))
    {
        std::stringstream ss(line);
        if (!std::getline(ss, id, ',') || !std::getline(ss, clues, ',') || !std::getline(ss, solution, ',')) continue;
        if (clues.size() != 81 || solution.size() != 81) continue;
        for (const char c : clues)    data->input.push_back(c == '.' ? 0 : c - '0');
        for (const char c : solution) data->target.push_back(c - '0');
        ++data->boards;
    }
    if (data->boards == 0) { std::cerr << "No boards found in " << filepath << "\n"; std::exit(1); }
    printf("Loaded %i boards from %s \n", data->boards, filepath.c_str());
    return data;
}

std::pair<std::pair<graph, graph>, std::pair<graph, graph>> BatchLoader(const std::shared_ptr<SudokuData>& data, const int t_batch, const int val_batch, const float validation_split = 0.2f)
{
    const int B = data->boards;
    if (validation_split <= 0.0f || validation_split >= 1.0f){printf("validation_split must be between 0 and 1\n");exit(1);}
    std::vector<int> indices(B); std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 split_rng(SPLIT_SEED); std::shuffle(indices.begin(), indices.end(), split_rng);
    const int validation_size = static_cast<int>(B * validation_split);
    const int train_size = B - validation_size;
    if (t_batch > train_size || val_batch > validation_size)
    {
        printf("Cannot load more batch items than data: (%i or %i vs %i and %i)\n", t_batch, val_batch, train_size, validation_size);
        exit(1);
    }

    auto make_loader = [&](std::vector<int> rows, const int batch, const str name)-> std::pair<graph, graph>
    {
        if(batch < 1){printf("Batch must be >= 1, got (%i)", batch);exit(1);}
        auto input = GraphOperations::Make(name, {batch, 1, 9, 9});
        auto target = GraphOperations::Make(name + " Target", {batch, 1, 9, 9});
        target->inputs = {input};
        std::mt19937 rng(std::random_device{}());
        std::uniform_int_distribution<int> dist(0, static_cast<int>(rows.size()) - 1);
        vecf h_input(batch * 81), h_target(batch * 81);
        float* d_input = input->output;
        float* d_target = target->output;

        input->forward = [=]() mutable
        {
            for (int i = 0; i < batch; ++i)
            {
                const size_t offset = (size_t)rows[dist(rng)] * 81;
                std::copy_n(data->input.begin() + offset, 81, h_input.begin() + i * 81);
                std::copy_n(data->target.begin() + offset, 81, h_target.begin() + i * 81);
            }
            cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_target, h_target.data(), h_target.size() * sizeof(float), cudaMemcpyHostToDevice);
            CheckError(name);
        };

        input->serious_free = [=](){input->clear();};
        input->free = [=](){};
        target->serious_free = [=](){target->clear();};
        target->free = [=](){};
        return {input, target};
    };

    auto train = make_loader({indices.begin(), indices.begin() + train_size}, t_batch, "Train Input");
    auto validation = make_loader({indices.begin() + train_size, indices.end()}, val_batch, "Validation Input");
    return {train, validation};
}

__global__ void ohf(const float* __restrict__ input, float* __restrict__ output, const unsigned int B, const unsigned int H, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockDim.x * blockIdx.x;
    if (idx >= total) return;

    const unsigned long long mat = (unsigned long long)H * H * H;
    const unsigned int b = idx / mat;
    const unsigned long long rem = idx % mat;
    const unsigned int i = rem / ((unsigned long long)H * H);
    const unsigned int j = (rem / H) % H;
    const unsigned int k = rem % H;
    const unsigned long long input_idx = ((unsigned long long)b * H + i) * H + j;
    const unsigned int value = (unsigned int)input[input_idx];
    output[idx] = (k == value - 1) ? 1.0f : 0.0f;
}

__global__ void discretization(const float* __restrict__ start, const float* __restrict__ end, float* __restrict__ out, const unsigned int B, const unsigned int K)
{
    const unsigned int idx = threadIdx.x + (unsigned int)blockDim.x * blockIdx.x;
    if (idx >= B * K) return;
    const unsigned int b = idx / K;
    const unsigned int k = idx % K;
    const float diff = (end[b] - start[b]) / K;
    out[idx] = start[b] + (k + 1) * diff;
}

__global__ void select_step_kernel(const float* __restrict__ steps, float* __restrict__ out, const unsigned int B, const unsigned int K, const unsigned int step)
{
    const unsigned int b = threadIdx.x + (unsigned int)blockDim.x * blockIdx.x;
    if (b >= B) return;
    out[b] = steps[b * K + step];
}

graph select_step(const graph& steps, const int step)
{
    const int B = steps->dim[0];
    const int K = steps->dim[3];
    auto node = GraphOperations::Make("Select time step", {B, 1, 1, 1});
    node->inputs = {steps};
    const unsigned int tpb = THREADSPERBLOCK;
    const unsigned int bpg = (B + tpb - 1) / tpb;
    node->forward = [=]() { select_step_kernel<<<bpg, tpb>>>(steps->output, node->output, B, K, step); };
    node->backward = [=](){};
    return node;
}

graph one_hot_target(const graph& target)
{
    const int B = target->dim[0];
    const int C = target->dim[1];
    const int H = target->dim[2];
    const int W = target->dim[3];
    if (C != 1 || H != W)
    {
        printf("OHT has to have channel == 1 and H == W");
        Dimension(target);
    }
    auto one_hot = GraphOperations::Make("One hot Target", {B, C, H * H, 9});
    const unsigned int tpb = THREADSPERBLOCK;
    const unsigned int bpg = (one_hot->total + tpb - 1) / tpb;
    one_hot->inputs = {target};
    one_hot->forward = [=]() { ohf<<<bpg, tpb>>>(target->output, one_hot->output, B, H, one_hot->total); };
    one_hot->backward = [=](){};
    return one_hot;
}

graph discretize_t(const graph& start, const graph& end, const int steps)
{
    if (!dimequate(start, end) || start->dim[1] != 1 || start->dim[2] != 1 || start->dim[3] != 1)
    {
        printf("Error in discretization: Shapes must be equal and of shape {B,1,1,1} \n");
        Dimension(start); Dimension(end);
    }
    const int batch = start->dim[0];
    auto node = GraphOperations::Make("Discretization of t_start -> t_end", {batch, 1, 1, steps});
    node->inputs = {start, end};
    const unsigned int tpb = THREADSPERBLOCK;
    const unsigned int bpg = (node->total + tpb - 1) / tpb;
    node->forward = [=]() { discretization<<<bpg, tpb>>>(start->output, end->output, node->output, batch, steps); };
    node->backward = [=](){};
    return node;
}

class NumericEmbedding
{
private:
    const int MAX_BATCH_SIZE;
    const int MAX_CONTEXT_LEN;
    const int VOCAB_SIZE;
    const int embed_dim;
    const int tpb = THREADSPERBLOCK;
    Parameter EmbedSpace;   
    int*   keys       = nullptr;   // MAX_BATCH_SIZE x MAX_CONTEXT_LEN
    std::random_device rd;

public:
    NumericEmbedding(const int batch_size, const int embed_dim, const int max_context_len = 81, const int vocab_size = 10): 
    MAX_BATCH_SIZE(batch_size), MAX_CONTEXT_LEN(max_context_len), VOCAB_SIZE(vocab_size), embed_dim(embed_dim),
    EmbedSpace("Embed Space", 1,1, VOCAB_SIZE, embed_dim)
    {
        const uint64_t seed = ((uint64_t)rd() << 32) | rd();

        SafeCudaMalloc("NumericKeys", keys, MAX_BATCH_SIZE * MAX_CONTEXT_LEN);
        fillKernel<<<(MAX_BATCH_SIZE * MAX_CONTEXT_LEN + tpb - 1) / tpb, tpb>>>(keys, 0, MAX_BATCH_SIZE * MAX_CONTEXT_LEN);
    }

    ~NumericEmbedding()
    {
        EmbedSpace.clear();
        cudaFree(keys);
    }

    void encodeBatch(const BatchArray& batch_values)
    {
        const int batch_size = std::min((int)batch_values.size(), MAX_BATCH_SIZE);
        std::vector<int> h_keys((size_t)batch_size * MAX_CONTEXT_LEN, 0);
        for (int b = 0; b < batch_size; ++b)
        {
            const auto& seq = batch_values[b];
            const int num_tokens = std::min((int)seq.size(), MAX_CONTEXT_LEN);
            for (int i = 0; i < num_tokens; ++i)
            {
                int value = seq[i];
                if (value < 0 || value >= VOCAB_SIZE)
                {
                    std::cout << "Warning: value " << value << " out of range [0," << VOCAB_SIZE << "), clamping to 0\n";
                    value = 0;
                }
                h_keys[b * MAX_CONTEXT_LEN + i] = value;
            }
        }
        cudaMemcpy(keys, h_keys.data(), h_keys.size() * sizeof(int), cudaMemcpyHostToDevice);
    }

    graph max_forward(const graph& X)
    {
        const int B = X->dim[0], C = X->dim[1], H = X->dim[2], W = X->dim[3];
        if (B > MAX_BATCH_SIZE || H > MAX_CONTEXT_LEN)
        {
            printf("Dimension Mismatch... Received (Batch x Context): (%i, %i), Max: (%i, %i)", X->dim[0], X->dim[2], MAX_BATCH_SIZE, MAX_CONTEXT_LEN);
            std::exit(1);
        }

        if(H*W != MAX_CONTEXT_LEN || C != 1 || H != 9 || W != 9)
        {
            std::cout << "Maxed Forward requires shape {B,1,H,W} input where H*W = MAX_CONTEXT_LEN \n"; Dimension(X);exit(1);
        }

        auto node = GraphOperations::Make("Numeric Embedding Forward", {B, 1, 81, embed_dim});
        node->inputs = {X};
        const int bpg = (node->total+tpb-1)/tpb;
        const int msize = H*W;
        const int total = B*msize;
        const int npg = (total+tpb-1)/tpb;
        node->forward = [=]()
        {
            WriteConvert<<<npg,tpb>>>(X->output, keys, total);   
            GatherEmbeddings<<<bpg,tpb>>>(node->output, EmbedSpace.output, keys, msize, MAX_CONTEXT_LEN, embed_dim, node->total, 10);
        };

        node->backward = [=]()
        {
            KeyPrepareUpdate<<<bpg, tpb>>>(EmbedSpace.grad, node->grad, keys, msize, MAX_CONTEXT_LEN,VOCAB_SIZE,embed_dim, node->total); 
            // += incoming gradients from node>grad back to EmbedSpace.grad using keys
        };

        node->free = [=](){node->clear();};
        node->serious_free = [=](){EmbedSpace.clear();};
        node->zero_grad = [=](const bool also_params){Zerograd(node);if(also_params) Zerograd(EmbedSpace);};
        node->params.push_back(&EmbedSpace);
        node->accumulate = [=](double* global_scale){EmbedSpace.accumulate_grad(global_scale);};
        node->clipnorm = [=](const double* global_scale){EmbedSpace.gradnorm(global_scale);};
        node->updateParams = [=](const float lr, const OptimizerType optim, const bool show = false)
        {EmbedSpace.update(lr, optim); if(show) {printHeadGPU(EmbedSpace);}};
        node->param_count = [=](unsigned long long* num_params){*num_params += EmbedSpace.total;};
        node->printparams = [=](const bool full){if(!full)printHeadGPU(EmbedSpace); else printGPU(EmbedSpace);};

        return node;
}

    void save(const str& filepath) const
    {
        std::ofstream f(filepath, std::ios::binary);
        if (!f.is_open())
        {
            std::cerr << "NumericEmbedding::save — could not open '" << filepath << "' for writing\n";
            return;
        }
 
        const uint32_t MAGIC   = 0x4E554D42u;   // "NUMB"
        const uint32_t VERSION = 1u;
        f.write(reinterpret_cast<const char*>(&MAGIC),      sizeof(MAGIC));
        f.write(reinterpret_cast<const char*>(&VERSION),    sizeof(VERSION));
        f.write(reinterpret_cast<const char*>(&embed_dim),  sizeof(embed_dim));
        f.write(reinterpret_cast<const char*>(&VOCAB_SIZE), sizeof(VOCAB_SIZE));
 
        // ── embedding matrix ────────────────────────────────────
        const size_t embed_bytes = static_cast<size_t>(VOCAB_SIZE) * embed_dim * sizeof(float);
        std::vector<float> host_embed(static_cast<size_t>(VOCAB_SIZE) * embed_dim);
 
        cudaError_t err = cudaMemcpy(host_embed.data(), EmbedSpace.output,
                                     embed_bytes, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess)
        {
            std::cerr << "NumericEmbedding::save — cudaMemcpy D→H failed: "
                      << cudaGetErrorString(err) << "\n";
            return;
        }
 
        f.write(reinterpret_cast<const char*>(host_embed.data()),
                static_cast<std::streamsize>(embed_bytes));
 
        if (!f.good())
            std::cerr << "NumericEmbedding::save — write error on '" << filepath << "'\n";
        else
            std::cout << "NumericEmbedding saved: vocab=" << VOCAB_SIZE
                      << " embed_dim=" << embed_dim
                      << " → '" << filepath << "'\n";
    }
 
    void load(const str& filepath)
    {
        std::ifstream f(filepath, std::ios::binary);
        if (!f.is_open())
        {
            std::cerr << "NumericEmbedding::load — could not open '" << filepath << "'\n";
            return;
        }
 
        uint32_t magic = 0, version = 0;
        f.read(reinterpret_cast<char*>(&magic),   sizeof(magic));
        f.read(reinterpret_cast<char*>(&version), sizeof(version));
 
        if (magic != 0x4E554D42u)
        {
            std::cerr << "NumericEmbedding::load — bad magic number; not a NUMB file\n";
            return;
        }
        if (version != 1u)
        {
            std::cerr << "NumericEmbedding::load — unsupported version " << version << "\n";
            return;
        }
 
        int saved_dim = 0, saved_vocab = 0;
        f.read(reinterpret_cast<char*>(&saved_dim),   sizeof(saved_dim));
        f.read(reinterpret_cast<char*>(&saved_vocab), sizeof(saved_vocab));
 
        if (saved_dim != embed_dim)
        {
            std::cerr << "NumericEmbedding::load — embed_dim mismatch: "
                      << "file=" << saved_dim << " object=" << embed_dim << "\n";
            return;
        }
        if (saved_vocab != VOCAB_SIZE)
        {
            std::cerr << "NumericEmbedding::load — vocab_size mismatch: "
                      << "file=" << saved_vocab << " object=" << VOCAB_SIZE << "\n";
            return;
        }
 
        // ── embedding matrix ────────────────────────────────────
        const size_t embed_bytes = static_cast<size_t>(VOCAB_SIZE) * embed_dim * sizeof(float);
        std::vector<float> host_embed(static_cast<size_t>(VOCAB_SIZE) * embed_dim);
 
        f.read(reinterpret_cast<char*>(host_embed.data()),
               static_cast<std::streamsize>(embed_bytes));
 
        if (!f.good())
        {
            std::cerr << "NumericEmbedding::load — read error on '" << filepath << "'\n";
            return;
        }
 
        cudaError_t err = cudaMemcpy(EmbedSpace.output, host_embed.data(),
                                     embed_bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess)
        {
            std::cerr << "NumericEmbedding::load — cudaMemcpy H→D failed: "
                      << cudaGetErrorString(err) << "\n";
            return;
        }
 
        std::cout << "NumericEmbedding loaded: vocab=" << VOCAB_SIZE
                  << " embed_dim=" << embed_dim
                  << " ← '" << filepath << "'\n";
    }
};

class T_MLP
{
private:
    Linear L0, L1;
public:
    const int in, out;
    T_MLP(const int in_dim, const int hidden_dim) : 
    in(in_dim), out(hidden_dim),
    L0(in_dim, hidden_dim, "Time MLP L0"), 
    L1(hidden_dim, in_dim, "Time MLP L1"){} 
    graph forward(const graph& X, const graph& t = nullptr, const bool training = true)
    {
        auto h = L0.forward(X);
        if (t != nullptr) h = GraphOperations::Broadcast_Add(h, t); 
        auto activate = GraphOperations::SILU(h); 
        if(training) activate = GraphOperations::Dropout(activate, DROP_PROB, !training);
        return L1.forward(activate);
    }
    void save(std::ofstream& f) const {L0.save(f); L1.save(f);}
    void load(std::ifstream& f)       {L0.load(f); L1.load(f);}
    void old_save(std::ofstream& f) const {L0.old_save(f); L1.old_save(f);}
    void old_load(std::ifstream& f)       {L0.old_load(f); L1.old_load(f);}
};

class TransformerBlock
{
private:
    int embed_dim;
    FixedFlashAttention mha;
    T_MLP fc;  

public:
    TransformerBlock(const int emb, const int hid, const int n_heads) :
    mha(emb, hid, n_heads, "MHA"), fc(emb, 4*emb), embed_dim(emb){}
    void save(std::ofstream &f) const { mha.save(f); fc.save(f); }
    void load(std::ifstream &f)       { mha.load(f); fc.load(f); }
    void old_save(std::ofstream &f) const { mha.old_save(f); fc.old_save(f); }
    void old_load(std::ifstream &f)       { mha.old_load(f); fc.old_load(f); }
    
    graph forward(const graph& input, const graph& t_emb, const bool training = true)
    {
        // Pre-LN Attention
        auto norm_input = GraphOperations::VectorNorm(input);
        auto Att1       = mha.forward(norm_input);
        if(training) Att1 = GraphOperations::Dropout(Att1, DROP_PROB, !training);
        auto Res1       = GraphOperations::Add(input, Att1);

        // Pre-LN FFN
        auto norm_res1  = GraphOperations::VectorNorm(Res1);
        auto F1         = fc.forward(norm_res1, t_emb, training);
        if(training) F1 = GraphOperations::Dropout(F1, DROP_PROB, !training);

        auto Blk1       = GraphOperations::Add(Res1, F1);
        return Blk1;
    }
};

class FRM
{
private:
    const int embed_dim;
    TransformerBlock T1, T2, T3, T4, T5, T6, T7;
    Linear P1, P2;
    Linear input_proj; 
    Linear carry_proj;   
    
    unsigned int K;
    unsigned int D;
public:
    NumericEmbedding clue_embed;
    FRM(const int embed, const int hidden, const unsigned int desc_steps, const int batch_size, const int recurrent_depth) :
    embed_dim(embed), T1(embed, hidden, 8), T2(embed, hidden, 8), T3(embed, hidden, 8), T4(embed, hidden, 8), T5(embed, hidden, 8), 
    T6(embed, hidden, 8), T7(embed, hidden, 8), P1(embed, 512), P2(512, 9), input_proj(9, embed), 
    carry_proj(9, embed), clue_embed(batch_size, embed, 81, 10), K(desc_steps), D(recurrent_depth){}

    graph stopgrad(const graph& X)
    {
        auto node = GraphOperations::like(X, "StopGradient");
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        node->inputs = {X};
        node->forward = [=](){Write<<<bpg,tpb>>>(X->output, node->output, X->total);};
        node->backward = [=](){};
        return node;
    }
    
    graph embed_tokens(const graph& x, const graph& clues, const graph& carry)
    {
        auto tok = input_proj.forward(x); // {B,1,81,embed}
        auto c_emb = clue_embed.max_forward(clues);
        tok = GraphOperations::Add(tok, c_emb);
        auto carry_tok = carry_proj.forward(carry);
        tok = GraphOperations::Add(tok, carry_tok);
        auto pos = GraphOperations::MatrixPositionalEncoding(tok);
        return pos;
    }

    graph Denoiser(const graph& x, const graph& t, const graph& clues, const graph& carry, const bool training = true)
    {
        auto tok = embed_tokens(x, clues, carry);
        auto t_emb = GraphOperations::PositionalEncoding(t * 1000.0f, 4*embed_dim);

        tok = T1.forward(tok, t_emb, training);
        tok = T2.forward(tok, t_emb, training);
        tok = T3.forward(tok, t_emb, training);
        tok = T4.forward(tok, t_emb, training);
        tok = T5.forward(tok, t_emb, training);
        tok = T6.forward(tok, t_emb, training);
        tok = T7.forward(tok, t_emb, training);
        auto h = P1.forward(tok);  
        h = GraphOperations::SILU(h);
        auto logits = P2.forward(h); 
        return logits;
    }

    graph self_conditioned_rollout(const graph& start, const graph& t_start, const graph& t, const graph& clues) 
    {
        /*
        requires data to already be in start, t_start, t, and clues at call, guaranteed in toposort by forcing all thse to be in s->inputs();
        */
        auto s = GraphOperations::Make("Self Conditioned Rollout", {start->dim[0], start->dim[1], start->dim[2], start->dim[3]});
        s->inputs = {start, t_start, t, clues};
        const int tpb = THREADSPERBLOCK;
        const int spg = (s->total+tpb-1)/tpb;
        const int tpg = (t->total+tpb-1)/tpb;

        //Build
        auto steps = discretize_t(t_start, t, K);
        auto one = GraphOperations::Constant_like(t_start, 1);
        auto x = GraphOperations::Make("Self Conditioned X",{  start->dim[0],  start->dim[1],  start->dim[2],  start->dim[3]});
        auto current_t = GraphOperations::Make("Current T", {t_start->dim[0],t_start->dim[1],t_start->dim[2],t_start->dim[3]});
        // For looped val;
        auto next_t = GraphOperations::Make("Next T", {t_start->dim[0],t_start->dim[1],t_start->dim[2],t_start->dim[3]});
        auto dt = next_t - current_t;
        auto pred = GraphOperations::Make("Prediction", {start->dim[0], start->dim[1], start->dim[2], start->dim[3]}); 

        auto raw = Denoiser(x, current_t, clues, s, false);
        auto nodes = topological_sort_stop(raw, {x, current_t, clues, s}); // Sorts nodes excluding the given end_nodes;
    
        auto next_pred = GraphOperations::SOFTMAX(raw);
        auto sub1 = (pred - x);
        auto sub2 = (one - current_t);
        auto v =  sub1 / sub2;
        auto scalar_mul = v * dt;
        auto x_next = x + scalar_mul;

        s->forward = [=]()
        {
            // D recurrent refinements at the current (x, current_t), leaving the latest
            // prediction in both pred and the carry s.
            auto refine = [&]()
            {
                for(unsigned int m = 0; m < D; m++)
                {
                    for(const auto& node : nodes) node->forward(); // Denoiser->forward();
                    next_pred->forward(); // Softmax(raw)
                    Write<<<spg,tpb>>>(next_pred->output, pred->output, pred->total); // pred = Softmax(raw);
                    Write<<<spg,tpb>>>(pred->output, s->output, s->total); // s = pred;
                }
            };

            fillKernel<<<spg,tpb>>>(s->output, 0.0f, s->total);
            steps->forward(); 
            Write<<<spg, tpb>>>(start->output, x->output, x->total); // x = start
            Write<<<tpg, tpb>>>(t_start->output, current_t->output,t->total); // current_t = t_start
            for(unsigned int i = 0; i < K; i++)
            {
                select_step_kernel<<<tpg, tpb>>>(steps->output, next_t->output, start->dim[0], K, i); // select step
                dt->forward();

                refine(); // Euler needs the velocity at the source time, so refine before advancing

                sub1->forward();
                sub2->forward();
                v->forward();
                scalar_mul->forward();
                x_next->forward();
                Write<<<spg, tpb>>>(x_next->output, x->output, x->total); // x = x + v * dt;
                Write<<<tpg, tpb>>>(next_t->output, current_t->output, next_t->total);
            }

            // The integrator leaves x at the supervision time and current_t == t, but no
            // prediction has been made there yet: without this block s would hold the carry
            // from steps[K-2]. Fig. 4 requires the rollout's endpoint to be the supervision
            // time itself, so the loss-bearing pass conditions on a carry drawn at its own t.
            // No velocity is computed here, so 1 - current_t is never divided by.
            refine();
        };

        s->backward = [=](){}; // no backward pass;
        s->free = [=]()
        {
            // Freeing all untracked nodes
            for(const auto & node : nodes) node->free();
            steps->clear(); one->clear(); current_t->clear();
            next_t->clear(); dt->clear(); pred->clear();
            next_pred->free();
            sub1->free(); sub2->free(); v->free(); 
            scalar_mul->free(); 
            x->clear();
            x_next->free(); s->clear();
        };
        s->zero_grad = [=](const bool){Zerograd(s);};
        return s;
    }

    graph loss(const graph& X, const graph& Y, const bool is_stage_b = false)
    {
        constexpr float P_SELF_COND = 0.5f;
        constexpr float P_FPF       = 0.5f;

        auto target = one_hot_target(Y);
        auto shape  = GraphOperations::Make("Shape", {X->dim[0], 1, 1, 1}, false);
        auto one    = GraphOperations::Constant_like(shape, 1);
        auto t      = GraphOperations::UniformNoise_like(shape, 0, 1);
        auto noise  = GraphOperations::GaussianNoise_like(target, 0, 1);
        auto X_t    = (one - t) * noise + t * target;

        auto zero_carry = GraphOperations::Constant_like(target, 0.0f);
        auto one_pass_logits = Denoiser(X_t, t, X, zero_carry, true);
        for (auto& n : topological_sort_stop(one_pass_logits, {X_t, t, X, zero_carry}))
        {n->backward = nullptr; n->updateParams = nullptr; n->param_count = nullptr;}
        auto one_pass = stopgrad(GraphOperations::SOFTMAX(one_pass_logits));

        graph carry;
        if (is_stage_b)
        {
            // Fixed-Point Forcing: detached carry from a rollout starting at t_start ~ U(0, t)
            // and integrated up to the supervision time t. Shares the same noise as X_t.
            auto t_start = GraphOperations::UniformNoise_from(GraphOperations::Constant_like(shape, 0), t);
            auto X_start = (one - t_start) * noise + t_start * target;
            auto rollout = self_conditioned_rollout(X_start, t_start, t, X);

            // {rollout, one-pass, null}, sampled from a normalized categorical. Route needs the
            // weights as a {1,1,1,N} node; they are read straight through, not softmaxed.
            auto route_p = GraphOperations::Make("Carry Route Probs", {1, 1, 1, 3});
            const float p[3] = {P_SELF_COND * P_FPF, P_SELF_COND * (1.0f - P_FPF), 1.0f - P_SELF_COND};
            cudaMemcpy(route_p->output, p, sizeof(p), cudaMemcpyHostToDevice);
            CheckError("Carry route probability upload");
            carry = GraphOperations::Route({rollout, one_pass, zero_carry}, route_p);
        }
        // Two-way Route takes the probability of picking B, so pass the null-carry share.
        else carry = GraphOperations::Route(one_pass, zero_carry, 1.0f - P_SELF_COND);

        auto refined_preds = Denoiser(X_t, t, X, carry, true);
        auto probs = GraphOperations::SOFTMAX(refined_preds);
        return GraphOperations::CrossEntropy(probs, target, true);
    }
    
    std::pair<graph, graph> reason(const graph& clues, const int step = 0, const int dep = 0, const bool show = false, const bool time = false, const bool check_nan = false)
    {
        GraphOperations go;
        const int tpb = THREADSPERBLOCK;
        const int B = clues->dim[0];

        int steps = step;
        int depth = dep;
        if(steps == 0) steps = K;
        if(depth == 0) depth = D;
        
        // Building Reasoning Graph //
        auto shape = GraphOperations::Make("Reason Shape",{B, 1, 1, 1}, false);  
        auto one = GraphOperations::Constant_like(shape, 1.0f);
    
        auto noise_shape = GraphOperations::Make("Reason Noise Shape", {B, 1, 81, 9}, false);
        auto x = GraphOperations::Constant_like(noise_shape, 0.0f); Noise(x, 0.0f, 1.0f, "gaussian");
        graph carry = GraphOperations::like(x);
        Zerograd("Carry Output", carry->output, carry->total); 

        auto t = GraphOperations::Constant_like(shape, 0); t->op_name = "T Value";
        auto next_t = GraphOperations::Constant_like(shape,0); next_t->op_name = "Next T Value";
    
        auto logits = Denoiser(x, t, clues, carry, false); logits->op_name = "Denoiser Output";
        auto pred = GraphOperations::SOFTMAX(logits);
    
        auto v = (pred - x) / (one - t);
        auto dt = next_t - t;
        auto x_next = x + v * dt;
        auto values = GraphOperations::ArgMax(pred, 1);
        // ========================== //
    
        const int tpg = (t->total+tpb-1)/tpb;
        const int cpg = (carry->total+tpb-1)/tpb;
        const int xpg = (x->total+tpb-1)/tpb;
    
        // prevents X->forward() from being called, kinda useless though since GaussianNoise that changes each forward was replaced with a fixed fill Noise(x)
        go.nodes = topological_sort_stop(GraphOperations::track({x_next, values}), {x, clues}); 
        clues->forward();
        for(int k = 0; k < steps; ++k)
        {
            fillKernel<<<tpg,tpb>>>(t->output, static_cast<float>(k) / static_cast<float>(steps), t->total);
            fillKernel<<<tpg,tpb>>>(next_t->output, static_cast<float>(k + 1) / static_cast<float>(steps), t->total);
        
            // Inner loop: Recurrent refinement at fixed (x, t) recurrent reasoning at fixed x
            for (int m = 0; m < depth; ++m)
            {
                go.forward(nullptr, false, show, time, check_nan); 
                Write<<<cpg,tpb>>>(pred->output, carry->output, carry->total); // carry = pred; 
                CheckError("Post reasoning");
            }
        
            // Advance the continuous flow state only after M reasoning steps
            Write<<<xpg,tpb>>>(x_next->output, x->output, x->total);
        }
        carry->free = [=](){}; values->free = [=](){};
        go.clear_graph(); x->free(); // X not in topo sort
        carry->free = [=](){carry->clear();}; values->free = [=](){values->clear();};
        return {carry, values};
    }

    void save(const str& filename, const str& embed_path) const
    {
        const str temp_model = filename + ".tmp", temp_embed = embed_path + ".tmp";
        std::ofstream f(temp_model, std::ios::binary);
        if (!f) 
        {
            std::cerr << "Error opening file for saving: " << filename << std::endl;
            std::exit(1);
        }
        T1.save(f);T2.save(f);T3.save(f);T4.save(f);T5.save(f);
        T6.save(f);T7.save(f);P1.save(f);P2.save(f);input_proj.save(f);
        carry_proj.save(f); clue_embed.save(temp_embed); f.close();
        if (!f || std::rename(temp_model.c_str(), filename.c_str()) != 0 || std::rename(temp_embed.c_str(), embed_path.c_str()) != 0)
        {
            std::cerr << "Error writing checkpoint: " << filename << "\n";
            std::exit(1);
        }
        std::cout << "Model saved successfully to " << filename << "\n";
    }

    void load(const str& filename, const str& embed_path)
    {
        std::ifstream f(filename, std::ios::binary);
        if(!f.is_open())
        {
            std::cerr << "Failed to open: " << strerror(errno) << "\n";
            std::exit(1);
        }
        if (!f)
        {
            std::cerr << "Error opening file for loading: " << filename << "\n";
            std::exit(1);
        }

        std::cout << "Loading Model \n";
        T1.load(f);T2.load(f);T3.load(f);T4.load(f);T5.load(f);
        T6.load(f);T7.load(f);P1.load(f);P2.load(f);input_proj.load(f);
        carry_proj.load(f); clue_embed.load(embed_path); f.close();
        std::cout << "Model loaded successfully from " << filename << "\n";
    }

    void old_save(const str& filename, const str& embed_path) const
    {
        const str temp_model = filename + ".tmp", temp_embed = embed_path + ".tmp";
        std::ofstream f(temp_model, std::ios::binary);
        if (!f) 
        {
            std::cerr << "Error opening file for saving: " << filename << std::endl;
            std::exit(1);
        }
        T1.old_save(f);T2.old_save(f);T3.old_save(f);T4.old_save(f);T5.old_save(f);
        T6.old_save(f);T7.old_save(f);P1.old_save(f);P2.old_save(f);input_proj.old_save(f);
        carry_proj.old_save(f); clue_embed.save(temp_embed); f.close();
        if (!f || std::rename(temp_model.c_str(), filename.c_str()) != 0 || std::rename(temp_embed.c_str(), embed_path.c_str()) != 0)
        {
            std::cerr << "Error writing checkpoint: " << filename << "\n";
            std::exit(1);
        }
        std::cout << "Model saved successfully to " << filename << "\n";
    }

    void old_load(const str& filename, const str& embed_path)
    {
        std::ifstream f(filename, std::ios::binary);
        if(!f.is_open())
        {
            std::cerr << "Failed to open: " << strerror(errno) << "\n";
            std::exit(1);
        }
        if (!f)
        {
            std::cerr << "Error opening file for loading: " << filename << "\n";
            std::exit(1);
        }

        std::cout << "Loading Model \n";
        T1.old_load(f);T2.old_load(f);T3.old_load(f);T4.old_load(f);T5.old_load(f);
        T6.old_load(f);T7.old_load(f);P1.old_load(f);P2.old_load(f);input_proj.old_load(f);
        carry_proj.old_load(f); clue_embed.load(embed_path); f.close();
        std::cout << "Model loaded successfully from " << filename << "\n";
    }
};

void MetricResults(const graph& X, const graph& Y)
{
    if (X->total != Y->total)
    {
        printf("MetricResults Error: prediction and target have different sizes (%llu vs %llu)\n", X->total, Y->total);
        return;
    }

    const int total = X->total;
    std::vector<float> prediction(total);
    std::vector<float> target(total);

    cudaMemcpy(prediction.data(),X->output,sizeof(float)*total,cudaMemcpyDeviceToHost);
    cudaMemcpy(target.data(),Y->output,sizeof(float)*total, cudaMemcpyDeviceToHost);

    int correct = 0;
    for (int i = 0; i < total; ++i) correct += (prediction[i] == target[i]);

    const float accuracy =100.0f * static_cast<float>(correct) / static_cast<float>(total);
    constexpr int CELLS_PER_BOARD = 81;

    if (total % CELLS_PER_BOARD != 0){printf("MetricResults Error: total elements (%i) is not divisible by 81\n",total);return;}

    const int num_boards = total / CELLS_PER_BOARD;
    int solved = 0;
    for (int b = 0; b < num_boards; ++b)
    {
        bool board_correct = true;
        const int offset = b * CELLS_PER_BOARD;
        for (int i = 0; i < CELLS_PER_BOARD; ++i)
        {
            if (prediction[offset + i] != target[offset + i])
            {
                board_correct = false;
                break;
            }
        }
        solved += board_correct;
    }
    const float board_accuracy =100.0f * static_cast<float>(solved) / static_cast<float>(num_boards);
    printf("Validation Accuracy: %i / %i (%.2f%%)\n",correct,total,accuracy);
    printf("Solved Boards: %i / %i (%.2f%%)\n", solved, num_boards,board_accuracy);
}

class FRMTrainer
{
public:
    GraphOperations& go;
    FRM& model;
    float lr;
    const int batch;
    const int samples;

    FRMTrainer(GraphOperations& go_ref, FRM& model_ref, const int batch_, const int total_, const float lr_ = 3e-4f) : go(go_ref), model(model_ref), lr(lr_),
    batch(batch_), samples(total_) {}

    void train(const bool stageB, const int num_batches, const int log_every, const int save_every, const int val_every, const bool model_save, const str mod_path, const str embed_path)
    {
        //if(stageB) model.load(mod_path, embed_path); // loads params without tracking optimizer steps
        auto [train, validation] = BatchLoader(ReadCSV("../mnist/soduko.csv", samples), batch, std::min(batch, 32), 0.2f);
        auto [train_input, train_target] = train;
        auto [val_input, val_target] = validation;
        auto loss = model.loss(train_input, train_target, stageB);
        go.nodes = topological_sort(loss);
        go.ParamCount();
        for (int batch_idx = 0; batch_idx < num_batches; ++batch_idx)
        {
            const bool log = !(batch_idx % log_every);
            Timing R("Epoch: " + std::to_string(batch_idx));
            CheckError("R Start");
            if(log) R.start();
            go.forward(loss, log);
            go.zero_grad();
            go.backward();
            go.ParameterUpdate(nullptr, false, lr);
            if(log)
            {
                isNan(loss);
                printf("Loss: %f | Batch: %i \n", ReadValueAt(loss, 0), batch_idx);
                R.end();
            }
            if(model_save && !((batch_idx + 1) % save_every)) model.save(mod_path, embed_path);
            if(stageB && !((batch_idx + 1) % val_every))
            {
                printf("Running Validation Test \n");
                auto [carry, probs] = model.reason(val_input);
                MetricResults(probs, val_target); carry->free(); probs->free();
                CheckError("Validation Error End");
            }
        } 
        if(model_save) model.save(mod_path, embed_path);
        go.clear_graph(); 
        train_input->serious_free(); val_input->serious_free();
        train_target->serious_free(); val_target->serious_free();
        CheckError("Mem Frees");
    }
};

int main()
{
    GraphOperations go;
    const int EMBED_DIM = 256;
    const int HIDDEN_DIM = 256;
    const int K_STEPS = 4;
    const int RECURRENT_DEPTH = 8;
    const int BATCH_SIZE = 64;
    const int TOTAL_SAMPLES = ALL; // For all in file if 0
    const int EPOCHS = 100000;
    const int LOG_EVERY = 10;
    const int SAVE_EVERY = 500;
    const int VAL_EVERY = 500;
    FRM flow_reasoning(EMBED_DIM, HIDDEN_DIM, K_STEPS, BATCH_SIZE, RECURRENT_DEPTH);
    FRMTrainer trainer(go, flow_reasoning, BATCH_SIZE, TOTAL_SAMPLES);
    const str mod_path = "../best_models/frm.bin";
    const str emb_path = "../best_models/num_embed.bin";
    if(std::ifstream(mod_path).good() && std::ifstream(emb_path).good()) flow_reasoning.load(mod_path, emb_path);
    trainer.train(false, EPOCHS, LOG_EVERY, SAVE_EVERY, VAL_EVERY, true, mod_path, emb_path);
    trainer.train(true,  EPOCHS, LOG_EVERY, SAVE_EVERY, VAL_EVERY, true, "../frm.bin", "../num_embed.bin");
};
// Currently Stage 1 has trained for 33878/100K epochs in ~55hrs, 112 hrs left
// Ideal D = 32, K = 16


/*


*/