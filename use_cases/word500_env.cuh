#pragma once
#include <engine.h>
#include <vector>
#include <random>
#include <cmath>
#include <cfloat>

/*
Word500 GPU environment.

Feedback for guess g against target t is a single code = greens * 6 + yellows, where
greens  = letters matching in position, and
yellows = (multiset letter intersection of g and t) - greens. Greys are implied: 5 - greens - yellows.
e.g. WAQFS vs AGENT -> greens 0, yellows 1 -> [0, 1, 4] -> code 1. Five greens (code 30) is a win.
Feedback is symmetric, F[g][t] == F[t][g], which the expert kernel relies on for coalesced reads.

All B games run in lockstep on the GPU. A finished game is immediately reset with a fresh target, so every
slot is always live and every step yields B training states. The consistent-candidate set is recomputed each
step from the (guess, hint) history, so the environment state is just {target, turn, history}.

Model input per slot is a fixed SEQ = 9 * 6 + 1 = 55 token sequence:
  turn i (0..8): 5 letter tokens (slot * 26 + letter), then 1 hint token (HINT_BASE + code)
  unplayed turns: PAD tokens
  final token:    QUERY, whose turn key encodes the current turn so the model knows how many guesses remain
*/

namespace W500
{
    constexpr int LEN          = 5;
    constexpr int MAX_TURNS    = 9;
    constexpr int NUM_CODES    = 31;                    // greens * 6 + yellows <= 30
    constexpr int WIN_CODE     = 30;                    // five greens
    constexpr int TOK_PER_TURN = LEN + 1;
    constexpr int SEQ          = MAX_TURNS * TOK_PER_TURN + 1;

    constexpr int LETTER_VOCAB = LEN * 26;              // slot-letter ids 0..129
    constexpr int HINT_BASE    = LETTER_VOCAB;          // hint ids 130..160
    constexpr int PAD_TOK      = HINT_BASE + NUM_CODES;
    constexpr int QUERY_TOK    = PAD_TOK + 1;
    constexpr int TOK_VOCAB    = QUERY_TOK + 1;

    constexpr int TURN_PAD     = 2 * MAX_TURNS;         // 0..8 played turn, 9..17 query at turn t, 18 pad
    constexpr int TURN_VOCAB   = TURN_PAD + 1;

    constexpr int EXPERT_TPB   = 256;
}

// =========================== Kernels =========================== //

__global__ void w500_feedback_table(const int8_t* __restrict__ letters, uint8_t* __restrict__ F, const int V)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)V * V) return;
    const int g = idx / V, t = idx % V;
    const int8_t* a = letters + g * W500::LEN;
    const int8_t* b = letters + t * W500::LEN;
    int greens = 0, common = 0;
    bool used[W500::LEN] = {false, false, false, false, false};
    for (int i = 0; i < W500::LEN; ++i) greens += (a[i] == b[i]);
    for (int i = 0; i < W500::LEN; ++i)
        for (int j = 0; j < W500::LEN; ++j)
            if (!used[j] && a[i] == b[j]) { used[j] = true; ++common; break; }
    F[idx] = (uint8_t)(greens * 6 + (common - greens));
}

// Applies one guess per slot: records history, advances the turn, flags wins / exhausted games.
__global__ void w500_step(const uint8_t* __restrict__ F, const int* __restrict__ actions, const int* __restrict__ target,
int* __restrict__ turn, int* __restrict__ guess_hist, int* __restrict__ hint_hist, int* __restrict__ done, const int B, const int V)
{
    const int b = threadIdx.x + blockIdx.x * blockDim.x;
    if (b >= B) return;
    const int g = actions[b];
    const int code = F[(size_t)g * V + target[b]];
    const int t = turn[b];
    guess_hist[b * W500::MAX_TURNS + t] = g;
    hint_hist [b * W500::MAX_TURNS + t] = code;
    turn[b] = t + 1;
    // done: 1 = won on this guess, 2 = lost (ran out of guesses), 0 = ongoing
    done[b] = (code == W500::WIN_CODE) ? 1 : ((t + 1 == W500::MAX_TURNS) ? 2 : 0);
}

// alive[b, w] = 1 iff w is consistent with every (guess, hint) played so far in slot b
__global__ void w500_alive(const uint8_t* __restrict__ F, const int* __restrict__ turn, const int* __restrict__ guess_hist,
const int* __restrict__ hint_hist, uint8_t* __restrict__ alive, const int B, const int V)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)B * V) return;
    const int b = idx / V, w = idx % V;
    const int T = turn[b];
    uint8_t ok = 1;
    for (int i = 0; i < T && ok; ++i)
        ok = (F[(size_t)guess_hist[b * W500::MAX_TURNS + i] * V + w] == hint_hist[b * W500::MAX_TURNS + i]);
    alive[idx] = ok;
}

// Unordered compaction of alive words into cand[b, 0..count[b]); count must be zeroed first
__global__ void w500_compact(const uint8_t* __restrict__ alive, int* __restrict__ cand, int* __restrict__ count, const int B, const int V)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)B * V) return;
    if (!alive[idx]) return;
    const int b = idx / V;
    const int slot = atomicAdd(&count[b], 1);
    cand[(size_t)b * V + slot] = idx % V;
}

__global__ void w500_tokens(const int8_t* __restrict__ letters, const int* __restrict__ turn, const int* __restrict__ guess_hist,
const int* __restrict__ hint_hist, int* __restrict__ tok, int* __restrict__ turn_key, const int B)
{
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= B * W500::SEQ) return;
    const int b = idx / W500::SEQ, p = idx % W500::SEQ;
    const int T = turn[b];
    if (p == W500::SEQ - 1)
    {
        tok[idx] = W500::QUERY_TOK;
        turn_key[idx] = W500::MAX_TURNS + min(T, W500::MAX_TURNS - 1);
        return;
    }
    const int i = p / W500::TOK_PER_TURN, k = p % W500::TOK_PER_TURN;
    if (i >= T) { tok[idx] = W500::PAD_TOK; turn_key[idx] = W500::TURN_PAD; return; }
    turn_key[idx] = i;
    if (k < W500::LEN) tok[idx] = k * 26 + letters[guess_hist[b * W500::MAX_TURNS + i] * W500::LEN + k];
    else               tok[idx] = W500::HINT_BASE + hint_hist[b * W500::MAX_TURNS + i];
}

/*
Greedy information-gain expert. grid = (ceil(V / EXPERT_TPB), B), one thread per candidate guess g.
Each thread histograms F[s][g] over the slot's candidate list (coalesced across g since F is symmetric)
and scores the expected information H(g) in bits. Candidates get a 1e-3 tie-break toward guessing a
possible answer, and with <= 2 candidates left only candidates are allowed.
Slots whose candidate set is still the full dictionary (turn 0) copy the precomputed opener scores instead.
*/
__global__ void w500_expert_scores(const uint8_t* __restrict__ F, const int* __restrict__ cand, const int* __restrict__ count,
const uint8_t* __restrict__ alive, const float* __restrict__ opener, float* __restrict__ scores, const int V, const bool use_opener)
{
    __shared__ uint16_t hist[W500::NUM_CODES][W500::EXPERT_TPB];
    const int b = blockIdx.y;
    const int g = threadIdx.x + blockIdx.x * blockDim.x;
    const int n = count[b];
    const bool valid = g < V;
    float* out = scores + (size_t)b * V;

    if (use_opener && n == V) { if (valid) out[g] = opener[g]; return; } // whole block exits together

    for (int c = 0; c < W500::NUM_CODES; ++c) hist[c][threadIdx.x] = 0;
    const int* list = cand + (size_t)b * V;
    if (valid) for (int i = 0; i < n; ++i) ++hist[F[(size_t)list[i] * V + g]][threadIdx.x];
    if (!valid) return;

    const bool is_cand = alive[(size_t)b * V + g];
    if (n <= 2) { out[g] = is_cand ? 1.0f : -FLT_MAX; return; }
    float sum = 0.0f;
    for (int c = 0; c < W500::NUM_CODES; ++c) { const float k = hist[c][threadIdx.x]; if (k > 0.0f) sum += k * log2f(k); }
    out[g] = log2f((float)n) - sum / (float)n + (is_cand ? 1e-3f : 0.0f);
}

// One block per slot: soft target = softmax(scores / tau) and the argmax expert action
__global__ void w500_expert_soft(const float* __restrict__ scores, float* __restrict__ soft, int* __restrict__ action, const int V, const float tau)
{
    __shared__ float s_val[THREADSPERBLOCK];
    __shared__ int   s_idx[THREADSPERBLOCK];
    const int b = blockIdx.x;
    const float* row = scores + (size_t)b * V;
    float best = -FLT_MAX; int arg = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) if (row[i] > best) { best = row[i]; arg = i; }
    s_val[threadIdx.x] = best; s_idx[threadIdx.x] = arg;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s && (s_val[threadIdx.x + s] > s_val[threadIdx.x] ||
           (s_val[threadIdx.x + s] == s_val[threadIdx.x] && s_idx[threadIdx.x + s] < s_idx[threadIdx.x])))
        { s_val[threadIdx.x] = s_val[threadIdx.x + s]; s_idx[threadIdx.x] = s_idx[threadIdx.x + s]; }
        __syncthreads();
    }
    const float mx = s_val[0];
    if (threadIdx.x == 0) action[b] = s_idx[0];
    __syncthreads();

    float local = 0.0f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) local += (row[i] == -FLT_MAX) ? 0.0f : expf((row[i] - mx) / tau);
    s_val[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (threadIdx.x < s) s_val[threadIdx.x] += s_val[threadIdx.x + s]; __syncthreads(); }
    const float inv = 1.0f / s_val[0];
    float* out = soft + (size_t)b * V;
    for (int i = threadIdx.x; i < V; i += blockDim.x) out[i] = (row[i] == -FLT_MAX) ? 0.0f : expf((row[i] - mx) / tau) * inv;
}

__global__ void w500_onehot(const int* __restrict__ target, float* __restrict__ out, const int B, const int V)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)B * V) return;
    out[idx] = ((int)(idx % V) == target[idx / V]) ? 1.0f : 0.0f;
}

// =========================== Host environment =========================== //

struct GameStats
{
    long long games = 0, wins = 0, guesses = 0;
    long long hist[W500::MAX_TURNS + 2] = {0}; // hist[k] = wins in k guesses, hist[MAX_TURNS + 1] = losses
    void add(const int guesses_used, const bool won)
    {
        ++games; wins += won; guesses += guesses_used;
        ++hist[won ? guesses_used : W500::MAX_TURNS + 1];
    }
    void clear() { *this = GameStats(); }
    float win_rate()  const { return games ? 100.0f * wins / games : 0.0f; }
    float mean_wins() const { return wins ? (float)(guesses - (games - wins) * W500::MAX_TURNS) / wins : 0.0f; }
    void print(const str& tag) const
    {
        printf("[%s] games %lld | win %.2f%% | mean guesses (wins) %.3f | dist:", tag.c_str(), games, win_rate(), mean_wins());
        for (int k = 1; k <= W500::MAX_TURNS; ++k) printf(" %d:%lld", k, hist[k]);
        printf(" fail:%lld\n", hist[W500::MAX_TURNS + 1]);
    }
};

// Letters, keys, feedback table and opener scores depend only on the dictionary, so every env shares them
struct WordTables
{
    const Text* words;
    int8_t*  letters = nullptr;  // [V x 5]
    int*     word_keys = nullptr;// [V x 5] slot * 26 + letter, for the output word table
    uint8_t* F = nullptr;        // [V x V] feedback codes
    float*   opener = nullptr;   // [V]
    bool     opener_ready = false;

    WordTables(const Text& dictionary) : words(&dictionary)
    {
        const int V = (int)dictionary.size(), tpb = THREADSPERBLOCK;
        std::vector<int8_t> h_letters((size_t)V * W500::LEN);
        std::vector<int>    h_keys((size_t)V * W500::LEN);
        for (int w = 0; w < V; ++w)
        {
            const str& word = dictionary[w];
            if ((int)word.size() != W500::LEN) { printf("WordTables: '%s' is not %d letters\n", word.c_str(), W500::LEN); std::exit(1); }
            for (int k = 0; k < W500::LEN; ++k)
            {
                const char c = (char)std::tolower(word[k]);
                if (c < 'a' || c > 'z') { printf("WordTables: '%s' has a non a-z letter\n", word.c_str()); std::exit(1); }
                h_letters[w * W500::LEN + k] = c - 'a';
                h_keys[w * W500::LEN + k] = k * 26 + (c - 'a');
            }
        }
        SafeCudaMalloc("W500 letters", letters, (size_t)V * W500::LEN);
        SafeCudaMalloc("W500 word keys", word_keys, (size_t)V * W500::LEN);
        SafeCudaMalloc("W500 feedback", F, (size_t)V * V);
        SafeCudaMalloc("W500 opener", opener, V);
        cudaMemcpy(letters, h_letters.data(), h_letters.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(word_keys, h_keys.data(), h_keys.size() * sizeof(int), cudaMemcpyHostToDevice);
        const unsigned long long VV = (unsigned long long)V * V;
        w500_feedback_table<<<(VV + tpb - 1) / tpb, tpb>>>(letters, F, V);
        CheckError("W500 feedback table");
    }
    WordTables(const WordTables&) = delete;
    WordTables& operator=(const WordTables&) = delete;
    ~WordTables() { cudaFree(letters); cudaFree(word_keys); cudaFree(F); cudaFree(opener); }

    static std::shared_ptr<WordTables> shared(const Text& dictionary)
    {
        static std::weak_ptr<WordTables> cache;
        auto tables = cache.lock();
        if (!tables || tables->words != &dictionary) cache = tables = std::make_shared<WordTables>(dictionary);
        return tables;
    }
};

class Word500Env
{
public:
    const Text& words;
    const std::shared_ptr<WordTables> tables;
    const int V, B;
    const int tpb = THREADSPERBLOCK;

    // device state
    int8_t*  letters = nullptr;
    int*     word_keys = nullptr;
    uint8_t* F = nullptr;
    int *target = nullptr, *turn = nullptr, *guess_hist = nullptr, *hint_hist = nullptr, *done = nullptr;
    uint8_t* alive = nullptr;    // [B x V]
    int *cand = nullptr, *count = nullptr;
    int *tok = nullptr, *turn_key = nullptr; // [B x SEQ]
    float *scores = nullptr, *opener = nullptr;
    int* expert_action = nullptr;

    // host mirrors, refreshed by step()
    std::vector<int> h_done, h_turn, h_target;
    std::vector<int> queue;   // targets still to be played, empty for endless random games
    std::vector<char> playing;
    size_t next_target = 0;
    GameStats stats;
    std::mt19937 rng;
    std::uniform_int_distribution<int> pick;

    Word500Env(const Text& dictionary, const int batch, const uint64_t seed = std::random_device{}()) :
    words(dictionary), tables(WordTables::shared(dictionary)), V((int)dictionary.size()), B(batch), h_done(batch, 0), h_turn(batch, 0), h_target(batch, 0), playing(batch, 1), rng(seed), pick(0, (int)dictionary.size() - 1)
    {
        letters = tables->letters; word_keys = tables->word_keys; F = tables->F; opener = tables->opener;
        SafeCudaMalloc("W500 target", target, B);
        SafeCudaMalloc("W500 turn", turn, B);
        SafeCudaMalloc("W500 guesses", guess_hist, B * W500::MAX_TURNS);
        SafeCudaMalloc("W500 hints", hint_hist, B * W500::MAX_TURNS);
        SafeCudaMalloc("W500 done", done, B);
        SafeCudaMalloc("W500 alive", alive, (size_t)B * V);
        SafeCudaMalloc("W500 cand", cand, (size_t)B * V);
        SafeCudaMalloc("W500 count", count, B);
        SafeCudaMalloc("W500 tokens", tok, B * W500::SEQ);
        SafeCudaMalloc("W500 turn keys", turn_key, B * W500::SEQ);
        SafeCudaMalloc("W500 scores", scores, (size_t)B * V);
        SafeCudaMalloc("W500 expert action", expert_action, B);
        if (!tables->opener_ready) compute_opener();
        reset_all();
    }

    ~Word500Env()
    {
        cudaFree(target); cudaFree(turn); cudaFree(guess_hist);
        cudaFree(hint_hist); cudaFree(done); cudaFree(alive); cudaFree(cand); cudaFree(count); cudaFree(tok);
        cudaFree(turn_key); cudaFree(scores); cudaFree(expert_action);
    }

    void reset_all()
    {
        queue.clear(); next_target = 0;
        std::fill(playing.begin(), playing.end(), 1);
        for (int b = 0; b < B; ++b) { h_target[b] = pick(rng); h_turn[b] = 0; h_done[b] = 0; }
        cudaMemcpy(target, h_target.data(), B * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(turn, h_turn.data(), B * sizeof(int), cudaMemcpyHostToDevice);
        observe();
    }

    // Recomputes candidate sets and model tokens from the current history
    void observe()
    {
        const unsigned long long BV = (unsigned long long)B * V;
        w500_alive<<<(BV + tpb - 1) / tpb, tpb>>>(F, turn, guess_hist, hint_hist, alive, B, V);
        fillKernel<<<(B + tpb - 1) / tpb, tpb>>>(count, 0, B);
        w500_compact<<<(BV + tpb - 1) / tpb, tpb>>>(alive, cand, count, B, V);
        w500_tokens<<<(B * W500::SEQ + tpb - 1) / tpb, tpb>>>(letters, turn, guess_hist, hint_hist, tok, turn_key, B);
        CheckError("W500 observe");
    }

    // Expert soft targets [B x V] (device) and argmax actions (expert_action)
    void expert(float* soft, const float tau = 0.1f)
    {
        dim3 grid((V + W500::EXPERT_TPB - 1) / W500::EXPERT_TPB, B);
        w500_expert_scores<<<grid, W500::EXPERT_TPB>>>(F, cand, count, alive, opener, scores, V, true);
        w500_expert_soft<<<B, tpb>>>(scores, soft, expert_action, V, tau);
        CheckError("W500 expert");
    }

    void write_onehot(float* out) const
    {
        const unsigned long long BV = (unsigned long long)B * V;
        w500_onehot<<<(BV + tpb - 1) / tpb, tpb>>>(target, out, B, V);
    }

    /*
    Plays one guess per slot. Finished games are recorded in stats and reset with a new target.
    Afterwards h_done[b] holds 1 (won) / 2 (lost) / 0 for the step just taken, so callers can clear
    per-game recurrent state (the carry) for those slots.
    */
    void step(const int* d_actions)
    {
        w500_step<<<(B + tpb - 1) / tpb, tpb>>>(F, d_actions, target, turn, guess_hist, hint_hist, done, B, V);
        cudaMemcpy(h_done.data(), done, B * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_turn.data(), turn, B * sizeof(int), cudaMemcpyDeviceToHost);
        bool any = false;
        for (int b = 0; b < B; ++b) if (h_done[b])
        {
            if (playing[b]) stats.add(h_turn[b], h_done[b] == 1);
            if (!queue.empty()) playing[b] = next_target < queue.size();
            h_target[b] = (!queue.empty() && playing[b]) ? queue[next_target++] : pick(rng);
            h_turn[b] = 0; any = true;
        }
        if (any)
        {
            cudaMemcpy(target, h_target.data(), B * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(turn, h_turn.data(), B * sizeof(int), cudaMemcpyHostToDevice);
        }
        observe();
    }

    // Plays every target exactly once across the slots; finished() turns true when the last of those games ends
    void play_targets(const std::vector<int>& targets)
    {
        std::vector<int> first(B);
        for (int b = 0; b < B; ++b) first[b] = b < (int)targets.size() ? targets[b] : pick(rng);
        set_targets(first);
        queue = targets;
        next_target = std::min(targets.size(), (size_t)B);
        for (int b = 0; b < B; ++b) playing[b] = b < (int)targets.size();
        stats.clear();
    }

    bool finished() const { return std::none_of(playing.begin(), playing.end(), [](const char p){ return p; }); }

    // Starts fresh games with the given target word indices (one per slot)
    void set_targets(const std::vector<int>& targets)
    {
        queue.clear(); next_target = 0;
        std::fill(playing.begin(), playing.end(), 1);
        for (int b = 0; b < B; ++b) { h_target[b] = targets[b]; h_turn[b] = 0; h_done[b] = 0; }
        cudaMemcpy(target, h_target.data(), B * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(turn, h_turn.data(), B * sizeof(int), cudaMemcpyHostToDevice);
        observe();
    }

    // Hint code of slot b's guess at turn t (history survives the auto-reset until overwritten)
    int read_hint(const int b, const int t) const
    {
        int code = 0;
        cudaMemcpy(&code, hint_hist + b * W500::MAX_TURNS + t, sizeof(int), cudaMemcpyDeviceToHost);
        return code;
    }

    int read_count(const int b) const
    {
        int n = 0;
        cudaMemcpy(&n, count + b, sizeof(int), cudaMemcpyDeviceToHost);
        return n;
    }

    // Interactive play: records a guess and the hint the real game gave for it at slot b's current turn
    void push_turn(const int b, const int guess, const int code)
    {
        const int t = h_turn[b];
        cudaMemcpy(guess_hist + b * W500::MAX_TURNS + t, &guess, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(hint_hist  + b * W500::MAX_TURNS + t, &code,  sizeof(int), cudaMemcpyHostToDevice);
        set_turn(b, t + 1);
    }

    // Moves slot b to turn t of its recorded history (rewinding keeps the later entries until overwritten)
    void set_turn(const int b, const int t)
    {
        h_turn[b] = t;
        cudaMemcpy(turn + b, &t, sizeof(int), cudaMemcpyHostToDevice);
        observe();
    }

    // Words still consistent with slot b's hints, at most max_n of them, in dictionary order
    std::vector<int> candidates(const int b, const int max_n) const
    {
        const int n = read_count(b);
        std::vector<int> list(n);
        if (n) cudaMemcpy(list.data(), cand + (size_t)b * V, n * sizeof(int), cudaMemcpyDeviceToHost);
        std::sort(list.begin(), list.end());
        if ((int)list.size() > max_n) list.resize(max_n);
        return list;
    }

    int index_of(const str& w) const
    {
        for (int i = 0; i < V; ++i) if (words[i] == w) return i;
        return -1;
    }

    str word(const int idx) const { return words[idx]; }

private:
    // Turn-0 scores are identical for every game, so they are computed once over the full dictionary
    void compute_opener()
    {
        const unsigned long long BV = (unsigned long long)B * V;
        fillKernel<<<(B + tpb - 1) / tpb, tpb>>>(turn, 0, B);
        w500_alive<<<(BV + tpb - 1) / tpb, tpb>>>(F, turn, guess_hist, hint_hist, alive, B, V);
        fillKernel<<<(B + tpb - 1) / tpb, tpb>>>(count, 0, B);
        w500_compact<<<(BV + tpb - 1) / tpb, tpb>>>(alive, cand, count, B, V);
        dim3 grid((V + W500::EXPERT_TPB - 1) / W500::EXPERT_TPB, 1); // slot 0 only
        w500_expert_scores<<<grid, W500::EXPERT_TPB>>>(F, cand, count, alive, opener, scores, V, false);
        cudaMemcpy(opener, scores, V * sizeof(float), cudaMemcpyDeviceToDevice);
        tables->opener_ready = true;
        CheckError("W500 opener");
        int best = 0; std::vector<float> h(V);
        cudaMemcpy(h.data(), opener, V * sizeof(float), cudaMemcpyDeviceToHost);
        for (int i = 1; i < V; ++i) if (h[i] > h[best]) best = i;
        printf("Word500Env: %d words, best opener '%s' (%.3f bits)\n", V, words[best].c_str(), h[best]);
    }
};
