#include <text_loader.h>
#include <transformer.h>
#include <rl.h>
#include <thread>
#include <chrono>
#include <array>
#include "word500_env.cuh"

/*
Word500 transformer agent.

Game: guess a hidden 5-letter word in 9 guesses. Each guess returns only aggregate counts
[greens, yellows, greys], never which letters scored, so each hint carries at most log2(20) = 4.3 bits
against the 13.4 bits needed to pick one word out of ~10.6k.

Why supervised first, then RL:
  * The target word is the exact label for "which word is it" -> a belief head trained with cross-entropy
    against the true target. Its Bayes-optimal output is uniform over the words still consistent with the hints.
  * The target is NOT the label for "what to guess". Good early guesses are information probes, often words
    that cannot be the answer. The policy head instead imitates a greedy information-gain expert (soft targets
    softmax(H(g) / tau) over every guess), with DAgger so it learns from states its own guesses lead to.
    That expert alone wins 100% of the 10,657 targets (mean 5.39 guesses, worst case 9).
  * Stage B: PPO (rl.h PPOTrainer) fine-tuning from the Stage A weights with the value head as critic.
    Reward -1 per guess and FAIL_PENALTY for running out, so the return is minus the guesses used; the aim is
    to beat the expert's mean and push its worst case below 9.

Architecture (one forward per turn):
  tokens  [B x 55 x d] = TokEmb(letter-slot | hint code | PAD | QUERY) + TurnEmb(turn index / query-at-turn-t)
  carry   [B x 1 x V]  = previous belief distribution (self-conditioned rollout as in hrm.cu), folded into one
                          vector as carry @ E and broadcast-added to every token
  trunk   L pre-norm FixedFlashAttention blocks
  h       = norm(QUERY token)
  belief  = (W_b h) . E^T      policy = (W_p h) . E^T      value = MLP(h)
  E [V x d] = WordEmb[w] + sum_k LetterSlotEmb[slot k, letter w_k]   (output word table built from letters)

The carry flows across turns: the belief from turn t (detached) conditions turn t + 1, and is zeroed when a
game resets. During training it is randomly routed between {previous-turn belief, one refinement pass at the
current turn, null}, mirroring FRM's carry routes. At inference, D refinement passes per turn feed the belief
back in before guessing.
*/

namespace Config
{
    constexpr int   EMBED       = 256;
    constexpr int   HEADS       = 8;
    constexpr int   LAYERS      = 4;
    constexpr int   BATCH       = 128;
    constexpr int   EVAL_BATCH  = 256;
    constexpr float LR          = 3e-4f;
    constexpr float TAU         = 0.1f;   // expert softness in bits; lower = closer to argmax
    constexpr float BELIEF_W    = 1.0f;   // weight of the belief cross-entropy against the policy imitation loss
    constexpr float P_NULL      = 0.15f;  // carry dropped to zero
    constexpr float P_REFINE    = 0.25f;  // carry replaced by a one-pass belief at the current turn
    constexpr long  BETA_DECAY  = 20000;  // steps for DAgger's expert-action probability to go 1 -> BETA_MIN
    constexpr float BETA_MIN    = 0.0f;
    constexpr int   LOG_EVERY   = 200;
    constexpr int   EVAL_EVERY  = 2000;
    constexpr int   EVAL_GAMES  = 2048;
    constexpr int   EVAL_SEED   = 500;
    constexpr int   REFINE_D    = 2;      // belief refinement passes per turn at inference

    // Stage B (PPO)
    constexpr int   RL_GAMES     = 128;    // complete games per rollout
    constexpr int   PPO_EPOCHS   = 4;
    constexpr int   MINI_BATCH   = 64;
    constexpr float RL_LR        = 2e-5f;  // small: fine-tuning a cloned policy, not learning from scratch
    constexpr float GAMMA        = 1.0f;   // episodic, at most 9 steps
    constexpr float LAMBDA       = 0.95f;
    constexpr float CLIP         = 0.2f;
    constexpr float VF_COEF      = 0.25f;  // value head starts untrained; keep its gradient from swamping the trunk
    constexpr float ENT_COEF     = 1e-3f;  // per-sample entropy weight
    constexpr float BELIEF_COEF  = 0.1f;   // keeps the belief head in step with the trunk while PPO changes it
    constexpr float STEP_REWARD  = -1.0f;
    constexpr float FAIL_PENALTY = -10.0f;
    constexpr int   RL_LOG_EVERY = 5;      // updates
    constexpr int   RL_EVAL_EVERY = 50;    // updates

    constexpr int   WATCH_DELAY_MS = 500;
}

// Packed PPO state row: [token ids (SEQ) | turn ids (SEQ) | carry (V) | target word]
inline int state_dim(const int V) { return 2 * W500::SEQ + V + 1; }

Text ReadCSV(const str& filepath, const int num_rows = 0)
{
    std::ifstream file(filepath);
    if(!file) { std::cerr << "Could not initialize file opening stream.. Wrong filepath\n"; std::exit(1); }
    if (!file.is_open()) { std::cerr << "Could not open file\n"; std::exit(1); }
    std::string line;
    Text words;
    std::getline(file, line);
    while ((num_rows == 0 || (int)words.size() < num_rows) && std::getline(file, line))
    {
        const size_t start = line.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) continue;
        const size_t end = line.find_last_not_of(" \t\r\n");
        str word = line.substr(start, end - start + 1);
        if (word.size() == W500::LEN) words.push_back(word);
    }
    file.close();
    return words;
}

// =========================== Kernels =========================== //

__global__ void word_table_forward(const float* __restrict__ W, const float* __restrict__ LS, const int* __restrict__ keys,
float* __restrict__ E, const int V, const int d)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)V * d) return;
    const int w = idx / d, j = idx % d;
    float s = W[idx];
    for (int k = 0; k < W500::LEN; ++k) s += LS[(size_t)keys[w * W500::LEN + k] * d + j];
    E[idx] = s;
}

__global__ void word_table_backward(const float* __restrict__ gE, float* __restrict__ gW, float* __restrict__ gLS,
const int* __restrict__ keys, const int V, const int d)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)V * d) return;
    const int w = idx / d, j = idx % d;
    const float g = gE[idx];
    gW[idx] += g;
    for (int k = 0; k < W500::LEN; ++k) atomicAdd(&gLS[(size_t)keys[w * W500::LEN + k] * d + j], g);
}

// carry[b] = belief[b] if keep[b] else 0
__global__ void w500_carry_update(const float* __restrict__ belief, float* __restrict__ carry, const int* __restrict__ keep, const int B, const int V)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)B * V) return;
    carry[idx] = keep[idx / V] ? belief[idx] : 0.0f;
}

/*
One block per slot. Takes the expert's action where use_expert[b] (DAgger mixing), else the policy argmax.
safe: on the final guess only words still consistent with the hints are allowed, since any other word loses.
*/

__global__ void w500_select_actions(const float* __restrict__ probs, const uint8_t* __restrict__ alive, const int* __restrict__ turn,
const int* __restrict__ use_expert, const int* __restrict__ expert_action, int* __restrict__ actions, const int V, const bool safe)
{
    __shared__ float s_val[THREADSPERBLOCK];
    __shared__ int   s_idx[THREADSPERBLOCK];
    const int b = blockIdx.x;
    if (use_expert && use_expert[b]) { if (threadIdx.x == 0) actions[b] = expert_action[b]; return; }
    const bool restrict_alive = safe && turn[b] == W500::MAX_TURNS - 1;
    const float* row = probs + (size_t)b * V;
    const uint8_t* ok = alive + (size_t)b * V;
    float best = -FLT_MAX; int arg = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x)
    {
        if (restrict_alive && !ok[i]) continue;
        if (row[i] > best) { best = row[i]; arg = i; }
    }
    s_val[threadIdx.x] = best; s_idx[threadIdx.x] = arg;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x])
        { s_val[threadIdx.x] = s_val[threadIdx.x + s]; s_idx[threadIdx.x] = s_idx[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) actions[b] = s_idx[0];
}

__global__ void w500_pack_state(const int* __restrict__ tok, const int* __restrict__ turn_key, const float* __restrict__ carry,
const int* __restrict__ target, float* __restrict__ rows, const int step, const int B, const int V)
{
    const int S = 2 * W500::SEQ + V + 1;
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)B * S) return;
    const int b = idx / S, k = idx % S;
    float* row = rows + ((size_t)b * W500::MAX_TURNS + step) * S;
    if (k < W500::SEQ)          row[k] = (float)tok[b * W500::SEQ + k];
    else if (k < 2 * W500::SEQ) row[k] = (float)turn_key[b * W500::SEQ + k - W500::SEQ];
    else if (k < S - 1)         row[k] = carry[(size_t)b * V + k - 2 * W500::SEQ];
    else                        row[k] = (float)target[b];
}

__global__ void w500_unpack_state(const float* __restrict__ states, int* __restrict__ tok, int* __restrict__ turn_key,
float* __restrict__ carry, int* __restrict__ target, const int B, const int V)
{
    const int S = 2 * W500::SEQ + V + 1;
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)B * S) return;
    const int b = idx / S, k = idx % S;
    const float v = states[idx];
    if (k < W500::SEQ)          tok[b * W500::SEQ + k] = __float2int_rn(v);
    else if (k < 2 * W500::SEQ) turn_key[b * W500::SEQ + k - W500::SEQ] = __float2int_rn(v);
    else if (k < S - 1)         carry[(size_t)b * V + k - 2 * W500::SEQ] = v;
    else                        target[b] = __float2int_rn(v);
}

// One block per slot: inverse-CDF sample a ~ probs[b] with u[b] ~ U(0,1); logp matches PPOTrainer's Log(probs)
__global__ void w500_sample_actions(const float* __restrict__ probs, const float* __restrict__ u, int* __restrict__ actions,
float* __restrict__ logp, const int V)
{
    if (threadIdx.x != 0) return;
    const int b = blockIdx.x;
    const float* row = probs + (size_t)b * V;
    float acc = 0.0f; int a = -1, last_nonzero = 0;
    for (int i = 0; i < V; ++i)
    {
        if (row[i] > 0.0f) last_nonzero = i;
        acc += row[i];
        if (a < 0 && acc > u[b]) a = i;
    }
    if (a < 0) a = last_nonzero; // rounding left the CDF just short of u
    actions[b] = a;
    logp[b] = logf(row[a] + 1e-27f);
}

// =========================== Graph helpers =========================== //

// Reinterprets X's memory with new dims (no copy). Gradients land directly in X->grad.
graph View(const graph& X, const std::vector<int>& dims, const str& name = "View")
{
    auto node = GraphOperations::Make(name, dims, false);
    if (node->total != X->total) { printf("View: element count mismatch\n"); Dimension(X); std::exit(1); }
    node->inputs = {X};
    node->output = X->output; node->grad = X->grad;
    node->free = [=](){ node->output = nullptr; node->grad = nullptr; node->freed = true; };
    node->zero_grad = [=](const bool){};
    return node;
}

// Output-only node: computed in forward, never sends gradient back
graph NoGrad(const graph& X)
{
    X->backward = [=](){};
    return X;
}

// Splits packed states [B x 1 x 1 x state_dim] into device key buffers and a carry graph [B x 1 x 1 x V].
// The carry node runs the unpack, so anything reading the keys must list it as an input.
struct UnpackedState { graph carry; int* tok; int* turn_key; int* target; };

UnpackedState UnpackState(const graph& S, const int V)
{
    const int B = S->dim[0];
    if (S->dim[3] != state_dim(V)) { printf("UnpackState: expected state dim %d\n", state_dim(V)); Dimension(S); std::exit(1); }
    UnpackedState out;
    SafeCudaMalloc("Unpacked tokens", out.tok, B * W500::SEQ);
    SafeCudaMalloc("Unpacked turn keys", out.turn_key, B * W500::SEQ);
    SafeCudaMalloc("Unpacked targets", out.target, B);
    auto carry = GraphOperations::Make("Unpacked Carry", {B, 1, 1, V});
    carry->inputs = {S};
    int* tok = out.tok; int* turn_key = out.turn_key; int* target = out.target;
    const unsigned long long total = (unsigned long long)B * state_dim(V);
    const int tpb = THREADSPERBLOCK, bpg = (total + tpb - 1) / tpb;
    carry->forward = [=](){ w500_unpack_state<<<bpg, tpb>>>(S->output, tok, turn_key, carry->output, target, B, V); };
    carry->free = [=](){ cudaFree(tok); cudaFree(turn_key); cudaFree(target); carry->clear(); };
    out.carry = carry;
    return out;
}

// =========================== Modules =========================== //

// Learned lookup table gathered by integer keys that live on the device (e.g. the env's token buffers)
class KeyedEmbedding
{
public:
    const int vocab, embed_dim;
    const int tpb = THREADSPERBLOCK;
    Parameter table;

    KeyedEmbedding(const int vocab_size, const int dim, const str& name) : vocab(vocab_size), embed_dim(dim), table(name, 1, 1, vocab_size, dim) {}

    // after: optional node that must run first (e.g. the one writing `keys`)
    graph forward(const int* keys, const int B, const int L, const graph& after = nullptr)
    {
        auto node = GraphOperations::Make(table.op_name + " Gather", {B, 1, L, embed_dim});
        if (after) node->inputs = {after};
        const unsigned long long total = node->total;
        const int bpg = (total + tpb - 1) / tpb;
        node->forward  = [=](){ GatherEmbeddings<<<bpg, tpb>>>(node->output, table.output, keys, L, L, embed_dim, total, vocab); };
        node->backward = [=](){ KeyPrepareUpdate<<<bpg, tpb>>>(table.grad, node->grad, keys, L, L, vocab, embed_dim, total); };
        node->zero_grad    = [=](const bool also_params){ Zerograd(node); if (also_params) Zerograd(table); };
        node->params.push_back(&table);
        node->accumulate   = [=](double* s){ table.accumulate_grad(s); };
        node->clipnorm     = [=](const double* s){ table.gradnorm(s); };
        node->updateParams = [=](const float lr, const OptimizerType optim, const bool){ table.update(lr, optim); };
        node->param_count  = [=](unsigned long long* n){ *n += table.total; };
        node->printparams  = [=](const bool full){ if (!full) printHeadGPU(table); else printGPU(table); };
        return node;
    }

    void save(std::ofstream& f) const { table.save(f); }
    void load(std::ifstream& f)       { table.load(f); }
    void old_save(std::ofstream& f) const { table.old_save(f); }
    void old_load(std::ifstream& f)       { table.old_load(f); }
};

// E[w] = WordEmb[w] + sum_k LetterSlot[slot k, letter of w at k]: words sharing letters in place share structure
class WordTable
{
public:
    const int V, embed_dim;
    const int* keys; // [V x 5] device, slot * 26 + letter
    const int tpb = THREADSPERBLOCK;
    Parameter word, letter_slot;

    WordTable(const int vocab, const int dim, const int* word_keys) : V(vocab), embed_dim(dim), keys(word_keys),
    word("Word Embedding", 1, 1, vocab, dim), letter_slot("Letter Slot Embedding", 1, 1, W500::LETTER_VOCAB, dim) {}

    graph forward()
    {
        auto node = GraphOperations::Make("Word Table E", {1, 1, V, embed_dim});
        const unsigned long long total = node->total;
        const int bpg = (total + tpb - 1) / tpb;
        node->forward  = [=](){ word_table_forward<<<bpg, tpb>>>(word.output, letter_slot.output, keys, node->output, V, embed_dim); };
        node->backward = [=](){ word_table_backward<<<bpg, tpb>>>(node->grad, word.grad, letter_slot.grad, keys, V, embed_dim); };
        node->zero_grad    = [=](const bool also_params){ Zerograd(node); if (also_params) { Zerograd(word); Zerograd(letter_slot); } };
        node->params = {&word, &letter_slot};
        node->accumulate   = [=](double* s){ word.accumulate_grad(s); letter_slot.accumulate_grad(s); };
        node->clipnorm     = [=](const double* s){ word.gradnorm(s); letter_slot.gradnorm(s); };
        node->updateParams = [=](const float lr, const OptimizerType optim, const bool){ word.update(lr, optim); letter_slot.update(lr, optim); };
        node->param_count  = [=](unsigned long long* n){ *n += word.total + letter_slot.total; };
        return node;
    }

    void save(std::ofstream& f) const { word.save(f); letter_slot.save(f); }
    void load(std::ifstream& f)       { word.load(f); letter_slot.load(f); }
    void old_save(std::ofstream& f) const { word.old_save(f); letter_slot.old_save(f); }
    void old_load(std::ifstream& f)       { word.old_load(f); letter_slot.old_load(f); }
};

class Block
{
private:
    FixedFlashAttention attn;
    Linear ff0, ff1;
public:
    Block(const int d, const int heads, const str& name) :
    attn(d, d, heads, name + " Attn"), ff0(d, 4 * d, name + " FF0"), ff1(4 * d, d, name + " FF1") {}

    graph forward(const graph& x)
    {
        const int B = x->dim[0], L = x->dim[2], d = x->dim[3];
        auto a = attn.forward(GraphOperations::VectorNorm(x));
        auto r = GraphOperations::Add(x, a);
        // The FFN is per token, so batch is folded into rows: one dense matmul and no cross-batch atomics on W.grad
        auto rows = View(GraphOperations::VectorNorm(r), {1, 1, B * L, d}, "FFN Rows");
        auto f = View(ff1.forward(GraphOperations::SILU(ff0.forward(rows))), {B, 1, L, d}, "FFN Out");
        return GraphOperations::Add(r, f);
    }
    void save(std::ofstream& f) const { attn.save(f); ff0.save(f); ff1.save(f); }
    void load(std::ifstream& f)       { attn.load(f); ff0.load(f); ff1.load(f); }
    void old_save(std::ofstream& f) const { attn.old_save(f); ff0.old_save(f); ff1.old_save(f); }
    void old_load(std::ifstream& f)       { attn.old_load(f); ff0.old_load(f); ff1.old_load(f); }
};

struct Heads { graph belief_logits, policy_logits, value; };

class Word500Net
{
public:
    const int V, d;
    KeyedEmbedding tok_embed, turn_embed;
    WordTable table;
    Linear carry_proj, belief_head, policy_head, value0, value1;
    std::vector<std::unique_ptr<Block>> blocks;

    Word500Net(const int vocab, const int dim, const int heads, const int layers, const int* word_keys) :
    V(vocab), d(dim), tok_embed(W500::TOK_VOCAB, dim, "Token Embedding"), turn_embed(W500::TURN_VOCAB, dim, "Turn Embedding"),
    table(vocab, dim, word_keys), carry_proj(dim, dim, "Carry Proj"), belief_head(dim, dim, "Belief Head"),
    policy_head(dim, dim, "Policy Head"), value0(dim, dim, "Value L0"), value1(dim, 1, "Value L1")
    {
        for (int l = 0; l < layers; ++l) blocks.push_back(std::make_unique<Block>(dim, heads, "Block " + std::to_string(l)));
    }

    /*
    tok / turn_key: device [B x SEQ] keys, carry: [B x 1 x 1 x V] distribution (or zeros).
    Heads that are not requested are not built: an unused branch would never be freed by clear_graph.
    keys_after: node that writes tok / turn_key during forward (PPO's unpacked state), if any.
    */
    Heads build(const int* tok, const int* turn_key, const graph& carry, const int B, const bool with_belief = true,
                const bool with_value = false, const graph& keys_after = nullptr)
    {
        auto E = table.forward();                                                             // [1 x 1 x V x d]
        auto x = GraphOperations::Add(tok_embed.forward(tok, B, W500::SEQ, keys_after), turn_embed.forward(turn_key, B, W500::SEQ, keys_after)); // [B x 1 x SEQ x d]
        auto c = View(GraphOperations::BMM(View(carry, {1, 1, B, V}, "Carry Rows"), E), {B, 1, 1, d}, "Carry Vec");
        c = carry_proj.forward(c);                                                           // [B x 1 x 1 x d]
        x = GraphOperations::Broadcast_Add(x, c);
        for (auto& blk : blocks) x = blk->forward(x);
        auto h = GraphOperations::VectorNorm(GraphOperations::NthRow(x, W500::SEQ));          // QUERY token [B x 1 x 1 x d]

        // Batch folded into rows so the [B x d] x [d x V] product runs as one dense matmul
        auto word_logits = [&](Linear& head, const str& name)
        {
            auto q = View(head.forward(h), {1, 1, B, d}, name + " Rows");
            return View(GraphOperations::BMMABT(q, E), {B, 1, 1, V}, name + " Logits");     // [B x 1 x 1 x V]
        };
        Heads out;
        out.belief_logits = with_belief ? word_logits(belief_head, "Belief") : nullptr;
        out.policy_logits = word_logits(policy_head, "Policy");
        out.value = with_value ? value1.forward(GraphOperations::SILU(value0.forward(h))) : nullptr;
        return out;
    }

    void save(const str& path) const
    {
        std::ofstream f(path, std::ios::binary);
        if (!f) { std::cerr << "Word500Net: could not open " << path << " for writing\n"; return; }
        tok_embed.save(f); turn_embed.save(f); table.save(f);
        carry_proj.save(f); belief_head.save(f); policy_head.save(f); value0.save(f); value1.save(f);
        for (const auto& blk : blocks) blk->save(f);
        std::cout << "Model saved to " << path << "\n";
    }

    bool load(const str& path)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) { std::cout << "No checkpoint at " << path << " -> starting fresh\n"; return false; }
        tok_embed.load(f); turn_embed.load(f); table.load(f);
        carry_proj.load(f); belief_head.load(f); policy_head.load(f); value0.load(f); value1.load(f);
        for (auto& blk : blocks) blk->load(f);
        std::cout << "Model loaded from " << path << "\n";
        return true;
    }

    void old_save(const str& path) const
    {
        std::ofstream f(path, std::ios::binary);
        if (!f) { std::cerr << "Word500Net: could not open " << path << " for writing\n"; return; }
        tok_embed.old_save(f); turn_embed.old_save(f); table.old_save(f);
        carry_proj.old_save(f); belief_head.old_save(f); policy_head.old_save(f); value0.old_save(f); value1.old_save(f);
        for (const auto& blk : blocks) blk->old_save(f);
        std::cout << "Model saved to " << path << "\n";
    }

    bool old_load(const str& path)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) { std::cout << "No checkpoint at " << path << " -> starting fresh\n"; return false; }
        tok_embed.old_load(f); turn_embed.old_load(f); table.old_load(f);
        carry_proj.old_load(f); belief_head.old_load(f); policy_head.old_load(f); value0.old_load(f); value1.old_load(f);
        for (auto& blk : blocks) blk->old_load(f);
        std::cout << "Model loaded from " << path << "\n";
        return true;
    }
};

// rl.h PPOTrainer's actor-critic interface: build_train(packed states) -> {π(a|s) [B x 1 x 1 x V], V(s) [B x 1 x 1 x 1]}, aux_loss() -> belief CE
class Word500AC
{
public:
    Word500Net& net;
    graph belief_loss;
    float pi_loss = 0.0f, v_loss = 0.0f, entropy = 0.0f; // written by PPOTrainer after each update

    explicit Word500AC(Word500Net& model) : net(model) {}

    std::pair<graph, graph> build_train(const graph& S)
    {
        auto st = UnpackState(S, net.V);
        auto heads = net.build(st.tok, st.turn_key, st.carry, S->dim[0], true, true, st.carry);
        const int B = S->dim[0], V = net.V, tpb = THREADSPERBLOCK;
        const int bpg = ((unsigned long long)B * V + tpb - 1) / tpb;
        int* target = st.target;
        auto onehot = GraphOperations::Make("PPO Target One Hot", {B, 1, 1, V});
        onehot->inputs = {st.carry};
        onehot->forward = [=](){ w500_onehot<<<bpg, tpb>>>(target, onehot->output, B, V); };
        belief_loss = GraphOperations::Scale(GraphOperations::SoftMaxCrossEntropy(heads.belief_logits, onehot, false), Config::BELIEF_COEF);
        auto probs = GraphOperations::SOFTMAX(heads.policy_logits); probs->op_name = "π(a|s)";
        heads.value->op_name = "V(s)";
        return {probs, heads.value};
    }

    graph aux_loss() { return std::exchange(belief_loss, nullptr); }
};

static str upper(str w) { for (auto& c : w) c = (char)std::toupper(c); return w; }

static std::vector<int> top_k(const std::vector<float>& p, const int k)
{
    std::vector<int> idx(p.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b){ return p[a] > p[b]; });
    idx.resize(k);
    return idx;
}

// =========================== Training / evaluation =========================== //

class Word500Trainer
{
public:
    const Text& words;
    Word500Net& model;
    std::mt19937 rng{std::random_device{}()};
    std::uniform_real_distribution<float> unif{0.0f, 1.0f};
    const int tpb = THREADSPERBLOCK;

    Word500Trainer(const Text& dictionary, Word500Net& net) : words(dictionary), model(net) {}

    // The same words for every call with the same count, so evaluations can be compared
    std::vector<int> sample_targets(const int games) const
    {
        std::vector<int> targets(words.size());
        std::iota(targets.begin(), targets.end(), 0);
        std::mt19937 order(Config::EVAL_SEED);
        std::shuffle(targets.begin(), targets.end(), order);
        targets.resize(std::min((size_t)std::max(games, 1), targets.size()));
        return targets;
    }

    // Plays the expert alone: validates the environment and gives the baseline to beat
    void expert_benchmark(const int games)
    {
        Word500Env env(words, Config::EVAL_BATCH);
        float* soft; SafeCudaMalloc("Expert soft", soft, (size_t)env.B * env.V);
        Timing t("Expert benchmark"); t.start();
        env.play_targets(sample_targets(games));
        while (!env.finished()) { env.expert(soft, Config::TAU); env.step(env.expert_action); }
        t.end();
        env.stats.print("expert");
        cudaFree(soft);
    }

    /*
    Stage A: belief cross-entropy against the true target + policy imitation of the expert's soft scores,
    on states visited by a DAgger mixture of expert and model actions.
    */
    void stage_a(const long steps, const str& path, const long start = 0)
    {
        const int B = Config::BATCH;
        Word500Env env(words, B);
        const int V = env.V;
        GraphOperations go;

        auto carry  = GraphOperations::Make("Carry", {B, 1, 1, V});
        auto onehot = GraphOperations::Make("Target One Hot", {B, 1, 1, V});
        auto expert = GraphOperations::Make("Expert Soft Policy", {B, 1, 1, V});
        Fill(carry, 0.0f);

        auto heads = model.build(env.tok, env.turn_key, carry, B);
        auto Lb = GraphOperations::SoftMaxCrossEntropy(heads.belief_logits, onehot, false);
        auto Lp = GraphOperations::SoftMaxCrossEntropy(heads.policy_logits, expert, false);
        auto loss = GraphOperations::Add(GraphOperations::Scale(Lb, Config::BELIEF_W), Lp, true);
        auto belief = NoGrad(GraphOperations::SOFTMAX(heads.belief_logits));
        auto policy = NoGrad(GraphOperations::SOFTMAX(heads.policy_logits));
        auto root = GraphOperations::track({loss, belief, policy});
        go.nodes = topological_sort(root);
        go.ParamCount();
        CheckError("Stage A build");
        printf("Graph memory: %.2f GB\n", GraphOperations::GB);

        int *actions, *use_expert, *keep, *model_actions;
        SafeCudaMalloc("Actions", actions, B); SafeCudaMalloc("Use expert", use_expert, B);
        SafeCudaMalloc("Keep carry", keep, B); SafeCudaMalloc("Model actions", model_actions, B);
        std::vector<int> h_flags(B, 1), h_model(B), h_expert(B);
        const unsigned long long BV = (unsigned long long)B * V;
        const int bv_pg = (BV + tpb - 1) / tpb;

        double sum_lb = 0, sum_lp = 0; long agree = 0, compared = 0;
        Timing timer("Stage A block");
        timer.start();
        for (long step = start + 1; step <= start + steps; ++step)
        {
            env.expert(expert->output, Config::TAU);
            env.write_onehot(onehot->output);

            if (unif(rng) < Config::P_REFINE) // one-pass self-conditioning at the current turn
            {
                go.forward();
                std::fill(h_flags.begin(), h_flags.end(), 1);
                cudaMemcpy(keep, h_flags.data(), B * sizeof(int), cudaMemcpyHostToDevice);
                w500_carry_update<<<bv_pg, tpb>>>(belief->output, carry->output, keep, B, V);
            }

            go.forward();
            go.zero_grad();
            go.backward();
            go.ParameterUpdate(nullptr, false, Config::LR);

            // DAgger: each slot follows the expert with probability beta, else the model's own guess
            const float beta = std::max(Config::BETA_MIN, 1.0f - (float)step / (float)Config::BETA_DECAY);
            for (int b = 0; b < B; ++b) h_flags[b] = unif(rng) < beta;
            cudaMemcpy(use_expert, h_flags.data(), B * sizeof(int), cudaMemcpyHostToDevice);
            w500_select_actions<<<B, tpb>>>(policy->output, env.alive, env.turn, use_expert, env.expert_action, actions, V, false);

            sum_lb += ReadValueAt(Lb); sum_lp += ReadValueAt(Lp); // per-sample cross-entropies
            if (step % Config::LOG_EVERY == 0)
            {
                w500_select_actions<<<B, tpb>>>(policy->output, env.alive, env.turn, nullptr, env.expert_action, model_actions, V, false);
                cudaMemcpy(h_model.data(), model_actions, B * sizeof(int), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_expert.data(), env.expert_action, B * sizeof(int), cudaMemcpyDeviceToHost);
                for (int b = 0; b < B; ++b) agree += (h_model[b] == h_expert[b]);
                compared += B;
            }

            env.step(actions);

            // Carry the belief into the next turn; reset slots start from a null carry, plus random null drops
            for (int b = 0; b < B; ++b) h_flags[b] = !env.h_done[b] && unif(rng) >= Config::P_NULL;
            cudaMemcpy(keep, h_flags.data(), B * sizeof(int), cudaMemcpyHostToDevice);
            w500_carry_update<<<bv_pg, tpb>>>(belief->output, carry->output, keep, B, V);
            CheckError("Stage A step");

            if (step % Config::LOG_EVERY == 0)
            {
                timer.end();
                printf("step %ld | belief CE %.4f | policy CE %.4f | agree w/ expert %.1f%% | beta %.3f\n",
                       step, sum_lb / Config::LOG_EVERY, sum_lp / Config::LOG_EVERY, 100.0 * agree / std::max(1L, compared), beta);
                env.stats.print("behaviour");
                env.stats.clear(); sum_lb = sum_lp = 0; agree = compared = 0;
                timer.start();
            }
            if (step % Config::EVAL_EVERY == 0)
            {
                model.save(path); save_step(path, step);
                evaluate(Config::EVAL_GAMES, Config::REFINE_D, true);
            }
        }
        model.save(path); save_step(path, start + steps);
        go.clear_graph(root);
        carry->clear(); onehot->clear(); expert->clear();
        cudaFree(actions); cudaFree(use_expert); cudaFree(keep); cudaFree(model_actions);
    }

    static void save_step(const str& path, const long step) { std::ofstream(path + ".step") << step; }

    static long load_step(const str& path)
    {
        long step = 0;
        std::ifstream f(path + ".step");
        f >> step;
        return f ? step : 0;
    }

    // D forward passes at a fixed state, feeding the belief back in as the carry between passes (hrm-style refinement).
    // The carry left in place afterwards is the one the final pass (and so the policy) was conditioned on.
    void refine(GraphOperations& go, const graph& belief, const graph& carry, int* keep, const int B, const int V, const int D)
    {
        const unsigned long long BV = (unsigned long long)B * V;
        for (int r = 0; r < D; ++r)
        {
            go.forward();
            if (r + 1 == D) break;
            fillKernel<<<(B + tpb - 1) / tpb, tpb>>>(keep, 1, B);
            w500_carry_update<<<(BV + tpb - 1) / tpb, tpb>>>(belief->output, carry->output, keep, B, V);
        }
    }

    // Next turn's carry is this turn's belief; slots whose game just ended start the next one from a null carry
    void advance_carry(const Word500Env& env, const graph& belief, const graph& carry, int* keep, std::vector<int>& h_keep)
    {
        const unsigned long long BV = (unsigned long long)env.B * env.V;
        for (int b = 0; b < env.B; ++b) h_keep[b] = !env.h_done[b];
        cudaMemcpy(keep, h_keep.data(), env.B * sizeof(int), cudaMemcpyHostToDevice);
        w500_carry_update<<<(BV + tpb - 1) / tpb, tpb>>>(belief->output, carry->output, keep, env.B, env.V);
    }

    // Greedy play by the model alone, with D belief refinements per turn
    GameStats evaluate(const int games, const int D, const bool safe)
    {
        const int B = Config::EVAL_BATCH;
        Word500Env env(words, B);
        const int V = env.V;
        GraphOperations go;
        auto carry = GraphOperations::Make("Eval Carry", {B, 1, 1, V});
        Fill(carry, 0.0f);
        auto heads  = model.build(env.tok, env.turn_key, carry, B);
        auto belief = NoGrad(GraphOperations::SOFTMAX(heads.belief_logits));
        auto policy = NoGrad(GraphOperations::SOFTMAX(heads.policy_logits));
        auto root = GraphOperations::track({belief, policy});
        go.nodes = topological_sort(root);

        int *actions, *keep;
        SafeCudaMalloc("Eval actions", actions, B); SafeCudaMalloc("Eval keep", keep, B);
        std::vector<int> h_keep(B, 1);

        env.play_targets(sample_targets(games));
        while (!env.finished())
        {
            refine(go, belief, carry, keep, B, V, D);
            w500_select_actions<<<B, tpb>>>(policy->output, env.alive, env.turn, nullptr, nullptr, actions, V, safe);
            env.step(actions);
            advance_carry(env, belief, carry, keep, h_keep);
            CheckError("Evaluate step");
        }
        env.stats.print(safe ? "eval safe" : "eval");
        go.clear_graph(root);
        carry->clear();
        cudaFree(actions); cudaFree(keep);
        return env.stats;
    }

    /*
    Stage B: PPO (rl.h PPOTrainer) from the Stage A weights.
    Each rollout plays RL_GAMES fresh games to the end with actions sampled from π. Episodes are stored whole and
    back to back, so PPOTrainer's GAE sees a done flag at every boundary and needs no bootstrap value.
    A stored state is the packed model input [tokens | turn ids | carry], so PPO re-evaluates π(a|s) on exactly
    what the policy saw, including the belief carry.
    */
    void stage_b(const long updates, const str& path)
    {
        const int B = Config::RL_GAMES;
        Word500Env env(words, B);
        const int V = env.V, S = state_dim(V), cap = B * W500::MAX_TURNS;

        Word500AC ac(model);
        RL_Replay rep(cap, S);
        PPOTrainer<Word500AC> ppo(ac, rep, false, Config::PPO_EPOCHS, Config::MINI_BATCH, Config::RL_LR, Config::VF_COEF, Config::ENT_COEF, Config::CLIP);
        // Built without a free hook, so PPOTrainer's clear_graph keeps this minibatch buffer alive across updates
        auto train_state = std::make_shared<NodeBackProp>("PPO State", Config::MINI_BATCH, 1, 1, S, 1);

        // Rollout graph reads the env's token buffers directly
        GraphOperations go;
        auto carry  = GraphOperations::Make("Rollout Carry", {B, 1, 1, V});
        auto heads  = model.build(env.tok, env.turn_key, carry, B, true, true);
        auto belief = GraphOperations::SOFTMAX(heads.belief_logits);
        auto policy = GraphOperations::SOFTMAX(heads.policy_logits);
        auto root   = GraphOperations::track({belief, policy, heads.value});
        go.nodes = topological_sort(root);

        float *staging, *u, *logp; int *actions, *keep;
        SafeCudaMalloc("Rollout states", staging, (size_t)cap * S);
        SafeCudaMalloc("Uniforms", u, B); SafeCudaMalloc("Log probs", logp, B);
        SafeCudaMalloc("Rollout actions", actions, B); SafeCudaMalloc("Rollout keep", keep, B);
        std::vector<std::array<float, 5>> traj(cap), flat(cap);
        std::vector<int> len(B), h_act(B), h_keep(B);
        std::vector<float> h_u(B), h_logp(B), h_val(B);
        const unsigned long long packed = (unsigned long long)B * S;

        GameStats stats; double sum_pi = 0, sum_v = 0, sum_ent = 0;
        Timing timer("Stage B block");
        timer.start();
        for (long update = 1; update <= updates; ++update)
        {
            env.reset_all();
            Fill(carry, 0.0f);
            std::fill(len.begin(), len.end(), 0);
            int finished = 0;
            for (int step = 0; step < W500::MAX_TURNS && finished < B; ++step)
            {
                refine(go, belief, carry, keep, B, V, Config::REFINE_D);
                w500_pack_state<<<(packed + tpb - 1) / tpb, tpb>>>(env.tok, env.turn_key, carry->output, env.target, staging, step, B, V);

                for (int b = 0; b < B; ++b) h_u[b] = unif(rng);
                cudaMemcpy(u, h_u.data(), B * sizeof(float), cudaMemcpyHostToDevice);
                w500_sample_actions<<<B, 1>>>(policy->output, u, actions, logp, V);
                cudaMemcpy(h_act.data(), actions, B * sizeof(int), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_logp.data(), logp, B * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_val.data(), heads.value->output, B * sizeof(float), cudaMemcpyDeviceToHost);

                env.step(actions);
                for (int b = 0; b < B; ++b)
                {
                    if (len[b]) continue; // this slot's episode already ended; later games in it are ignored
                    const int done = env.h_done[b];
                    const float reward = Config::STEP_REWARD + (done == 2 ? Config::FAIL_PENALTY : 0.0f);
                    traj[b * W500::MAX_TURNS + step] = {(float)h_act[b], reward, h_logp[b], h_val[b], done ? 1.0f : 0.0f};
                    if (done) { len[b] = step + 1; ++finished; stats.add(step + 1, done == 1); }
                }
                advance_carry(env, belief, carry, keep, h_keep);
                CheckError("Stage B rollout");
            }

            // Episodes back to back: slot b's rows [0, len[b]) of the staging area
            int n = 0;
            for (int b = 0; b < B; ++b)
            {
                cudaMemcpy(rep.state + (size_t)n * S, staging + (size_t)b * W500::MAX_TURNS * S,
                           (size_t)len[b] * S * sizeof(float), cudaMemcpyDeviceToDevice);
                for (int t = 0; t < len[b]; ++t) flat[n + t] = traj[b * W500::MAX_TURNS + t];
                n += len[b];
            }
            cudaMemcpy(rep.traj, flat.data(), (size_t)n * 5 * sizeof(float), cudaMemcpyHostToDevice);
            rep.total = n;
            ppo.update(train_state, 0.0f, Config::GAMMA, Config::LAMBDA);
            CheckError("Stage B update");
            sum_pi += ac.pi_loss; sum_v += ac.v_loss; sum_ent += ac.entropy;

            if (update % Config::RL_LOG_EVERY == 0)
            {
                timer.end();
                printf("update %ld | pi loss %.4f | value MSE %.4f | policy entropy %.3f nats\n", update,
                       sum_pi / Config::RL_LOG_EVERY, sum_v / Config::RL_LOG_EVERY, sum_ent / Config::RL_LOG_EVERY);
                stats.print("rollout");
                stats.clear(); sum_pi = sum_v = sum_ent = 0;
                timer.start();
            }
            if (update % Config::RL_EVAL_EVERY == 0)
            {
                model.save(path);
                evaluate(Config::EVAL_GAMES, Config::REFINE_D, false);
                evaluate(Config::EVAL_GAMES, Config::REFINE_D, true);
            }
        }
        model.save(path);
        go.clear_graph(root);
        carry->clear(); train_state->clear();
        cudaFree(staging); cudaFree(u); cudaFree(logp); cudaFree(actions); cudaFree(keep);
    }

    /*
    Plays games one at a time and prints every turn: the guess, its hint, how many words were still possible,
    what the expert would have guessed, and the model's top policy / belief words.
    Guesses are greedy with the safe rule (the last guess must be a possible answer).
    */
    void watch(const int games, const str& target_word, const int D, const int delay_ms)
    {
        Word500Env env(words, 1);
        const int V = env.V;
        int fixed = -1;
        if (!target_word.empty())
        {
            str w = target_word; for (auto& c : w) c = (char)std::tolower(c);
            fixed = env.index_of(w);
            if (fixed < 0) { printf("'%s' is not in the dictionary\n", target_word.c_str()); return; }
        }

        GraphOperations go;
        auto carry  = GraphOperations::Make("Watch Carry", {1, 1, 1, V});
        auto heads  = model.build(env.tok, env.turn_key, carry, 1, true, true);
        auto belief = GraphOperations::SOFTMAX(heads.belief_logits);
        auto policy = GraphOperations::SOFTMAX(heads.policy_logits);
        auto root   = GraphOperations::track({belief, policy, heads.value});
        go.nodes = topological_sort(root);

        float* soft; int *actions, *keep;
        SafeCudaMalloc("Watch expert", soft, V); SafeCudaMalloc("Watch action", actions, 1); SafeCudaMalloc("Watch keep", keep, 1);
        std::vector<float> h_pol(V), h_bel(V);
        std::vector<int> h_keep(1);

        GameStats stats;
        for (int g = 0; g < games; ++g)
        {
            const int target = fixed >= 0 ? fixed : env.pick(env.rng);
            env.set_targets({target});
            Fill(carry, 0.0f);
            printf("\n=== Game %d | target %s ===\n", g + 1, upper(env.word(target)).c_str());
            printf(" #  guess   [G Y -]  pool   V(s)  expert |  policy top-3                      |  belief top-3\n");
            for (int t = 0; t < W500::MAX_TURNS; ++t)
            {
                const int pool = env.read_count(0);
                refine(go, belief, carry, keep, 1, V, D);
                w500_select_actions<<<1, tpb>>>(policy->output, env.alive, env.turn, nullptr, nullptr, actions, V, true);
                env.expert(soft, Config::TAU);
                int a = 0, ex = 0; uint8_t possible = 0;
                cudaMemcpy(&a, actions, sizeof(int), cudaMemcpyDeviceToHost);
                cudaMemcpy(&ex, env.expert_action, sizeof(int), cudaMemcpyDeviceToHost);
                cudaMemcpy(&possible, env.alive + a, 1, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_pol.data(), policy->output, V * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_bel.data(), belief->output, V * sizeof(float), cudaMemcpyDeviceToHost);
                const float v = ReadValueAt(heads.value);

                env.step(actions);
                const int code = env.read_hint(0, t), gr = code / 6, ye = code % 6;
                printf("%2d  %s%c  [%d %d %d]  %5d  %5.2f  %s  |", t + 1, upper(env.word(a)).c_str(), possible ? '*' : ' ',
                       gr, ye, W500::LEN - gr - ye, pool, v, upper(env.word(ex)).c_str());
                for (int i : top_k(h_pol, 3)) printf("  %s %5.1f%%", upper(env.word(i)).c_str(), 100.0f * h_pol[i]);
                printf("  |");
                for (int i : top_k(h_bel, 3)) printf("  %s %5.1f%%", upper(env.word(i)).c_str(), 100.0f * h_bel[i]);
                printf("\n");
                fflush(stdout);

                advance_carry(env, belief, carry, keep, h_keep);
                CheckError("Watch step");
                if (delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
                if (env.h_done[0])
                {
                    stats.add(t + 1, env.h_done[0] == 1);
                    printf("%s in %d guesses\n", env.h_done[0] == 1 ? "SOLVED" : "FAILED", t + 1);
                    break;
                }
            }
        }
        printf("\n(* = guess was still a possible answer; pool = words consistent with the hints before guessing)\n");
        stats.print("watch");
        go.clear_graph(root);
        carry->clear();
        cudaFree(soft); cudaFree(actions); cudaFree(keep);
    }

    /*
    Helper for a real game. It recommends a guess; you play it and type the hint as three digits,
    greens-yellows-greys (e.g. 014). Several hints can go on one line ("014, 302, 401"): each applies to the word
    recommended after the previous one. Put a word before a hint if you played something else ("slate 014").
    expert_only: recommend with the greedy information-gain solver instead of the model.
    */
    void assist(const int D, const bool expert_only)
    {
        Word500Env env(words, 1);
        const int V = env.V;
        GraphOperations go;
        auto carry  = GraphOperations::Make("Assist Carry", {1, 1, 1, V});
        auto heads  = model.build(env.tok, env.turn_key, carry, 1);
        auto belief = GraphOperations::SOFTMAX(heads.belief_logits);
        auto policy = GraphOperations::SOFTMAX(heads.policy_logits);
        auto root   = GraphOperations::track({belief, policy});
        go.nodes = topological_sort(root);

        float* soft; int *actions, *keep;
        SafeCudaMalloc("Assist expert", soft, V); SafeCudaMalloc("Assist action", actions, 1); SafeCudaMalloc("Assist keep", keep, 1);
        std::vector<float> h_pol(V);

        // Replays the model over the recorded turns so its carry matches what it would have built up live
        // (this also makes undo and played-a-different-word corrections exact)
        auto replay = [&]()
        {
            const int T = env.h_turn[0];
            Fill(carry, 0.0f);
            for (int t = 0; t <= T; ++t)
            {
                env.set_turn(0, t);
                refine(go, belief, carry, keep, 1, V, D);
                if (t == T) break;
                fillKernel<<<1, 1>>>(keep, 1, 1);
                w500_carry_update<<<(V + tpb - 1) / tpb, tpb>>>(belief->output, carry->output, keep, 1, V);
            }
        };

        struct Rec { int word = 0, expert = 0, pool = 0; };
        auto recommend = [&]()
        {
            Rec r;
            r.pool = env.read_count(0);
            env.expert(soft, Config::TAU);
            cudaMemcpy(&r.expert, env.expert_action, sizeof(int), cudaMemcpyDeviceToHost);
            r.word = r.expert;
            if (!expert_only)
            {
                replay();
                w500_select_actions<<<1, tpb>>>(policy->output, env.alive, env.turn, nullptr, nullptr, actions, V, true);
                cudaMemcpy(&r.word, actions, sizeof(int), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_pol.data(), policy->output, V * sizeof(float), cudaMemcpyDeviceToHost);
            }
            if (r.pool == 1) r.word = env.candidates(0, 1)[0]; // nothing left to learn: play the answer
            CheckError("Assist recommend");
            return r;
        };

        auto list_candidates = [&](const int max_n)
        {
            const auto list = env.candidates(0, max_n);
            for (size_t i = 0; i < list.size(); ++i) printf("%s%s", i ? " " : "    ", upper(env.word(list[i])).c_str());
            if (env.read_count(0) > max_n) printf(" ... (+%d more)", env.read_count(0) - max_n);
            printf("\n");
        };

        auto show = [&](const Rec& r)
        {
            printf("\nGuess %d of %d | %d word%s still possible\n", env.h_turn[0] + 1, W500::MAX_TURNS, r.pool, r.pool == 1 ? "" : "s");
            printf("  Play: %s", upper(env.word(r.word)).c_str());
            if (!expert_only && r.expert != r.word) printf("   (expert solver would play %s)", upper(env.word(r.expert)).c_str());
            printf("\n");
            if (!expert_only && r.pool > 1)
            {
                printf("  Model's next choices:");
                int shown = 0;
                for (int i : top_k(h_pol, 4)) if (i != r.word && shown < 3) { printf("  %s %.1f%%", upper(env.word(i)).c_str(), 100.0f * h_pol[i]); ++shown; }
                printf("\n");
            }
            if (r.pool > 1 && r.pool <= 12) { printf("  Possible answers:\n"); list_candidates(12); }
            printf("  Type the hint for %s as greens-yellows-greys (e.g. 014):\n", upper(env.word(r.word)).c_str());
        };

        int games = 1;
        auto new_game = [&]()
        {
            env.set_turn(0, 0);
            printf("\n=== Game %d ===\n", ++games);
        };

        printf("\nWord500 assistant (%s). Commands: <hints> | <word> <hint> | undo | list | new | help | quit\n",
               expert_only ? "expert solver" : "model");
        printf("\n=== Game 1 ===\n");
        Rec rec = recommend();
        show(rec);

        // Applies one hint triple to `guess`. Returns false if the line should stop being processed.
        auto apply = [&](const str& triple, const int guess) -> bool
        {
            const int g = triple[0] - '0', y = triple[1] - '0', r = triple[2] - '0';
            if (g + y + r != W500::LEN || (g == 4 && y == 1))
            {
                printf("  '%s' is not a valid hint: greens + yellows + greys must add to 5 (and 4 greens + 1 yellow can't happen)\n", triple.c_str());
                return false;
            }
            env.push_turn(0, guess, g * 6 + y);
            printf("  %s -> [%d %d %d]\n", upper(env.word(guess)).c_str(), g, y, r);
            if (g == W500::LEN)
            {
                printf("  Solved in %d guess%s!\n", env.h_turn[0], env.h_turn[0] == 1 ? "" : "es");
                new_game(); rec = recommend(); show(rec);
                return false; // anything after a solve on the same line is ambiguous, so stop here
            }
            if (env.read_count(0) == 0)
            {
                printf("  No word in the dictionary fits every hint so far, so that hint was probably mistyped (or the answer\n"
                       "  isn't in the word list). Undoing it.\n");
                env.set_turn(0, env.h_turn[0] - 1);
                rec = recommend(); show(rec);
                return false;
            }
            if (env.h_turn[0] == W500::MAX_TURNS)
            {
                printf("  Out of guesses. Words that still fit:\n");
                list_candidates(40);
                new_game(); rec = recommend(); show(rec);
                return false;
            }
            rec = recommend(); show(rec);
            return true;
        };

        str line;
        while (true)
        {
            printf("> ");
            fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            for (auto& c : line) c = (char)std::tolower(c);
            for (auto& c : line) if (c == ',' || c == ';' || c == '[' || c == ']') c = ' ';
            std::istringstream ss(line);
            std::vector<str> tokens; str tok;
            while (ss >> tok) tokens.push_back(tok);
            if (tokens.empty()) continue;

            const str& cmd = tokens[0];
            if (cmd == "q" || cmd == "quit" || cmd == "exit") break;
            if (cmd == "help")
            {
                printf("  014            hint for the recommended word: 0 greens, 1 yellow, 4 greys\n"
                       "  014 302 401    several hints in a row, each for the word recommended after the previous one\n"
                       "  slate 014      you played SLATE instead and got 014\n"
                       "  undo           take back the last hint      list   show the words that still fit\n"
                       "  new            start a new game             quit   exit\n");
                continue;
            }
            if (cmd == "new") { new_game(); rec = recommend(); show(rec); continue; }
            if (cmd == "list") { list_candidates(200); continue; }
            if (cmd == "undo")
            {
                if (env.h_turn[0] == 0) printf("  Nothing to undo\n");
                else { env.set_turn(0, env.h_turn[0] - 1); rec = recommend(); show(rec); }
                continue;
            }

            str digits; int override_word = -1; bool ok = true;
            for (const auto& t : tokens)
            {
                if (std::all_of(t.begin(), t.end(), ::isalpha))
                {
                    override_word = env.index_of(t);
                    if (t.size() != W500::LEN || override_word < 0) { printf("  '%s' is not a word in the dictionary\n", t.c_str()); ok = false; break; }
                    continue;
                }
                if (!std::all_of(t.begin(), t.end(), ::isdigit)) { printf("  Didn't understand '%s' (type help)\n", t.c_str()); ok = false; break; }
                digits += t;
                while (ok && digits.size() >= 3)
                {
                    const str triple = digits.substr(0, 3);
                    digits.erase(0, 3);
                    ok = apply(triple, override_word >= 0 ? override_word : rec.word);
                    override_word = -1;
                }
                if (!ok) break;
            }
            if (ok && !digits.empty()) printf("  Ignored '%s': a hint needs three digits\n", digits.c_str());
            if (ok && override_word >= 0) printf("  Got a word but no hint for it\n");
        }
        go.clear_graph(root);
        carry->clear();
        cudaFree(soft); cudaFree(actions); cudaFree(keep);
    }
};

int main(int argc, char** argv)
{
    /*
    usage: ./word500 expert                 greedy information-gain expert on every target (baseline)
           ./word500 train [steps]          Stage A: belief + imitation (DAgger)           -> word500.bin
           ./word500 rl [updates]           Stage B: PPO from the Stage A weights          -> word500_rl.bin
           ./word500 eval                   greedy model play, plain and safe
           ./word500 play [games | WORD]    watch the model play (latest checkpoint)
           ./word500 assist [expert]        play a real game: it recommends words, you type the hints (e.g. 014)
    */
    const str mode = argc > 1 ? argv[1] : "train";
    const str sl_path = "../best_models/word500.bin";
    const str rl_path = "../best_models/word500_rl.bin";
    Text words = ReadCSV("../mnist/wordle.csv");

    // The word table needs the env's letter keys, so a small env provides them for the model's lifetime
    Word500Env keys_env(words, 1);
    Word500Net model((int)words.size(), Config::EMBED, Config::HEADS, Config::LAYERS, keys_env.word_keys);
    Word500Trainer trainer(words, model);
    auto exists = [](const str& p){ return std::ifstream(p).good(); };
    auto load_latest = [&](){ model.load(exists(rl_path) ? rl_path : sl_path); };

    if (mode == "expert") { trainer.expert_benchmark((int)words.size()); return 0; }
    if (mode == "train")
    {
        const long start = model.load(sl_path) ? Word500Trainer::load_step(sl_path) : 0;
        trainer.stage_a(argc > 2 ? std::atol(argv[2]) : 100000, sl_path, start);
        return 0;
    }
    if (mode == "rl")
    {
        if (!exists(rl_path) && !exists(sl_path)) printf("Warning: no Stage A checkpoint; PPO over %zu actions from scratch is unlikely to learn. Run ./word500 train first.\n", words.size());
        load_latest();
        trainer.stage_b(argc > 2 ? std::atol(argv[2]) : 2000, rl_path);
        return 0;
    }
    if (mode == "assist")
    {
        const bool have_model = exists(rl_path) || exists(sl_path);
        const bool expert_only = (argc > 2 && str(argv[2]) == "expert") || !have_model;
        if (!have_model) printf("No trained checkpoint yet -> recommending with the expert solver\n");
        if (!expert_only) load_latest();
        trainer.assist(Config::REFINE_D, expert_only);
        return 0;
    }
    load_latest();
    if (mode == "eval")
    {
        trainer.evaluate(Config::EVAL_GAMES, Config::REFINE_D, false);
        trainer.evaluate(Config::EVAL_GAMES, Config::REFINE_D, true);
        return 0;
    }
    if (mode == "play")
    {
        const str arg = argc > 2 ? argv[2] : "5";
        const bool is_count = std::all_of(arg.begin(), arg.end(), ::isdigit);
        trainer.watch(is_count ? std::atoi(arg.c_str()) : 1, is_count ? "" : arg, Config::REFINE_D, Config::WATCH_DELAY_MS);
        return 0;
    }
    printf("Unknown mode '%s' (expert | train | rl | eval | play | assist)\n", mode.c_str());
    return 1;
}
