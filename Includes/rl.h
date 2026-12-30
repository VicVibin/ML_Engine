#pragma once
#include "rtengine.h"
#include <numeric>
#include <tuple>
#include <cmath>
#include <algorithm>
#include <memory>
#include <type_traits>
#include <deque>
#include <random>
#include <unordered_map>
#include <climits>

/*
@brief: Reinforcement learning replay buffer and training utilities for DQN and PPO variants.
Features:
 - DQNTrainer: Implements a DQN training loop with a target network, optional double Q targets and Huber loss.
 - PPOTrainer: Implements a PPO training loop with clipping, value function loss, and entropy regularization.
 - CurvatureGate: Implements a curvature-based gate for policy gradient methods, allowing for adaptive learning 
   rate adjustments based on the curvature of the loss landscape.
 - TPPOTrainer: Implements a trajectory based PPO training loop with curvature gate for stable updates on varying trajectory lengths.
 - GSPOTrainer: Implements a generalized stochastic policy optimization training loop with curvature gate for stable updates on varying trajectory lengths.
 - GRPOTrainer: Implements  group relative proximal policy optimization training loop with curvature gate for stable updates on varying trajectory lengths.
*/

template<class T, class = void> struct has_policy_head : std::false_type {};
template<class T> struct has_policy_head<T, std::void_t<decltype(std::declval<T&>().policy_head())>> : std::true_type {};

template<class T, class = void> struct has_aux_loss : std::false_type {};
template<class T> struct has_aux_loss<T, std::void_t<decltype(std::declval<T&>().aux_loss())>> : std::true_type {};

template<class T, class = void> struct has_value_head : std::false_type {};
template<class T> struct has_value_head<T, std::void_t<decltype(std::declval<T&>().value_head())>> : std::true_type {};

namespace REPLAY {constexpr int ACTION=0; constexpr int REWARD=1; constexpr int LOGPROB=2; constexpr int VALUE=3; constexpr int DONE=4;};

struct RL_Replay
{  
/**
 * @brief PPO replay/training tensor layout documentation.
 *
 * @details
 * Trajectory sizes are inconsistent because episodes may terminate
 * early or continue much longer depending on gameplay.
 *
 * V can represent any N-dimensional state space (currently limited
 * to 3 dimensions because NodeBackProp only supports up to 4D tensors, B x 3D).
 *
 * Tensor Layouts:
 *
 * Model.Q:
 *   [T x 1 x 1 x V] -> [T x 1 x 1 x A]
 *   Produces action logits/values used for PPO action selection.
 *
 * Model.V:
 *   [T x 1 x 1 x V] -> [T x 1 x 1 x 1]
 *   Produces state value estimates.
 *
 * State:
 *   [T x 1 x 1 x V]
 *   Batched state tensor across trajectory timesteps.
 *
 * Traj:
 *   [T x 1 x 1 x 5]
 *   Stores:
 *     [action, reward, log_prob_old, value_old, done]
 *
 * Trajectory indexing:
 *   trajectories[a_off + REPLAY::ACTION]   -> action
 *   trajectories[a_off + REPLAY::REWARD]   -> reward
 *   trajectories[a_off + REPLAY::LOGPROB]  -> old log probability
 *   trajectories[a_off + REPLAY::VALUE]    -> old value estimate
 *   trajectories[a_off + REPLAY::DONE]     -> done flag
 *
 * Advantage:
 *   [T x 1 x 1 x 1]
 *   Monte-Carlo / GAE advantage estimates.
 *
 * Returns:
 *   [T x 1 x 1 x 1]
 *   Monte-Carlo discounted returns.
 */
    int total, state_total;
    float *state, *next_state, *traj, *advantages, *returns;
    RL_Replay(const int total, const int state_total);
    RL_Replay(const int total, const int total_state, const bool isDQN);
    RL_Replay(const RL_Replay&) = delete;
    RL_Replay& operator=(const RL_Replay&) = delete;
    ~RL_Replay();
};

namespace CAPO
{
// u = e_{a_t} - π_t, one thread per (t, k). actions are stored as floats like the rest of the replay.
static __global__ void policy_error_kernel(const float* __restrict__ pi, const float* __restrict__ actions, float* __restrict__ u, const int T, const int K)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)T * K) return;
    const int t = idx / K;
    const int k = idx % K;
    u[idx] = (k == (int)actions[t] ? 1.0f : 0.0f) - pi[idx];
}

static __global__ void last_layer_curvature_kernel(const float* __restrict__ h, const float* __restrict__ u, const float* __restrict__ pi,
                                                   const float* __restrict__ adv, float* __restrict__ out, const int T, const int d, const int K)
{
    const unsigned long long Kd  = (unsigned long long)K * d;
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= Kd * Kd) return;
    const int row = idx / Kd, col = idx % Kd;
    const int j = row / K, k = row % K;
    const int l = col / K, m = col % K;
    float sum = 0.0f;
    for (int t = 0; t < T; ++t)
    {
        const float hh = h[t * d + j] * h[t * d + l];
        const float pk = pi[t * K + k], pm = pi[t * K + m];
        const float Ft = (k == m ? pk : 0.0f) - pk * pm;
        if (adv) sum += adv[t] * hh * (u[t * K + k] * u[t * K + m] - Ft);
        else     sum += hh * Ft;
    }
    out[idx] = sum / (float)T;
}

static __global__ void adam_proposed_step_kernel(const float* __restrict__ W, const float* __restrict__ grad, const float* __restrict__ m, const float* __restrict__ v,
float* __restrict__ step, const int total, const int t, const float b1, const float b2, const float epsilon, const float weight_decay, const float lr, const bool adamw)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= total) return;
    const float g = grad[idx];
    const float m_new = b1 * m[idx] + (1.0f - b1) * g;
    const float v_new = b2 * v[idx] + (1.0f - b2) * g * g;
    const float m_hat = m_new / (1.0f - powf(b1, t));
    const float v_hat = v_new / (1.0f - powf(b2, t));
    float s = -lr * m_hat / (sqrtf(v_hat) + epsilon);
    if (adamw) s -= lr * weight_decay * W[idx];
    step[idx] = s;
}

static __global__ void add_row_bias_kernel(float* __restrict__ v, const float* __restrict__ db, const int T, const int K)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= (unsigned long long)T * K) return;
    v[idx] += db[idx % K];
}

constexpr int TERMS = 6;

static __global__ void directional_terms_kernel(const float* __restrict__ v, const float* __restrict__ pi, const float* __restrict__ actions,
const float* __restrict__ adv, const float* __restrict__ log_old, float* __restrict__ terms,
const int T, const int K, const float clip_eps)
{
    const int lane = threadIdx.x & 31;
    const int t = (int)(((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (t >= T) return; // t is warp-uniform, so the whole warp leaves together
    const float* vt = v  + (unsigned long long)t * K;
    const float* pt = pi + (unsigned long long)t * K;
    float pv = 0.0f, pv2 = 0.0f;
    for (int k = lane; k < K; k += 32)
    {
        const float p = pt[k], x = vt[k];
        pv  += p * x;
        pv2 += p * x * x;
    }
    for (int o = 16; o > 0; o >>= 1)
    {
        pv  += __shfl_xor_sync(0xffffffff, pv,  o);
        pv2 += __shfl_xor_sync(0xffffffff, pv2, o);
    }
    if (lane == 0)
    {
        const int   a     = (int)actions[t];
        const float A     = adv[t];
        const float s     = vt[a] - pv;
        const float vFv   = fmaxf(pv2 - pv * pv, 0.0f); // ≥ 0 exactly, clamp the float cancellation
        const float log_r = log_old ? logf(pt[a] + 1e-27f) - log_old[t] : 0.0f; // same 1e-27 as GraphOperations::Log
        const float r     = expf(log_r);
        const bool clipped = clip_eps > 0.0f && ((A > 0.0f && r > 1.0f + clip_eps) || (A < 0.0f && r < 1.0f - clip_eps));
        const float w     = clipped ? 0.0f : r * A;
        float* row = terms + (unsigned long long)t * TERMS;
        row[0] = w * s;               // token slope
        row[1] = w * (s * s - vFv);   // token curvature
        row[2] = vFv;                 // KL curvature
        row[3] = s;                   // sequence: Σ s_t
        row[4] = log_r;               // sequence: Σ log r_t
        row[5] = A;                   // sequence: Σ A_t
    }
}

static __global__ void reduce_shifts_kernel(const float* __restrict__ terms, float* __restrict__ shifts, const int T, const float clip_eps, const bool sequence)
{
    __shared__ float s_sum[TERMS][THREADSPERBLOCK];
    const int tid = threadIdx.x;
    float acc[TERMS] = {};
    for (int t = tid; t < T; t += blockDim.x)
        for (int c = 0; c < TERMS; ++c) acc[c] += terms[(unsigned long long)t * TERMS + c];
    for (int c = 0; c < TERMS; ++c) s_sum[c][tid] = acc[c];
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1)
    {
        if (tid < o) for (int c = 0; c < TERMS; ++c) s_sum[c][tid] += s_sum[c][tid + o];
        __syncthreads();
    }
    if (tid == 0)
    {
        const float inv = 1.0f / (float)T;
        const float vFv = s_sum[2][0] * inv;
        if (!sequence) shifts[0] = (s_sum[0][0] + 0.5f * s_sum[1][0]) * inv;
        else
        {
            const float s_bar = s_sum[3][0] * inv;
            const float S     = expf(s_sum[4][0] * inv);
            const float A     = s_sum[5][0] * inv;
            const bool clipped = clip_eps > 0.0f && ((A > 0.0f && S > 1.0f + clip_eps) || (A < 0.0f && S < 1.0f - clip_eps));
            shifts[0] = clipped ? 0.0f : A * S * (s_bar + 0.5f * (s_bar * s_bar - vFv));
        }
        shifts[1] = 0.5f * vFv;
    }
}

inline long long rows(const graph& X) { return (long long)X->dim[0] * X->dim[1] * X->dim[2]; }

inline void check_shapes(const str& who, const graph& h0, const graph& policy, const graph& actions, const graph& advantages, int& T, int& d, int& K)
{
    K = policy->dim[3];
    d = h0->dim[3];
    T = (int)rows(policy);
    if (rows(h0) != T || rows(actions) != T || (advantages && rows(advantages) != T))
    {
        printf("%s: row mismatch | h0 rows %lld, policy rows %d, actions %lld, advantages %lld\n", who.c_str(),
               rows(h0), T, rows(actions), advantages ? rows(advantages) : -1LL);
        std::exit(1);
    }
}

inline graph last_layer_curvature(const str& name, const graph& h0, const graph& policy, const graph& actions, const graph& advantages)
{
    int cap, d, K;
    check_shapes(name, h0, policy, actions, advantages, cap, d, K); // build-time rows are the capacity, T is re-read every forward
    const unsigned long long Kd = (unsigned long long)K * d;
    size_t free_bytes = 0, total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    if (Kd > (unsigned long long)INT_MAX / Kd || 2 * Kd * Kd * sizeof(float) > free_bytes)
    {
        printf("%s: a (%llu x %llu) curvature matrix does not fit, use CurvatureGate for K %d and d %d\n", name.c_str(), Kd, Kd, K, d);
        std::exit(1);
    }
    auto node = GraphOperations::Make(name, {1, 1, (int)Kd, (int)Kd});
    node->inputs = {h0, policy, actions};
    if (advantages) node->inputs.push_back(advantages);
    const int tpb = THREADSPERBLOCK;
    const int cpg = (Kd * Kd + tpb - 1) / tpb;
    float* u;
    SafeCudaMalloc("e_at - π_t", u, (size_t)cap * K);

    node->forward = [=]()
    {
        int T, d_, K_;
        check_shapes(name, h0, policy, actions, advantages, T, d_, K_);
        if (T > cap || d_ != d || K_ != K)
        {
            printf("%s: runtime shape (T %d, d %d, K %d) exceeds build shape (T %d, d %d, K %d)\n", name.c_str(), T, d_, K_, cap, d, K);
            std::exit(1);
        }
        const int upg = ((unsigned long long)T * K + tpb - 1) / tpb;
        policy_error_kernel<<<upg, tpb>>>(policy->output, actions->output, u, T, K);
        last_layer_curvature_kernel<<<cpg, tpb>>>(h0->output, u, policy->output, advantages ? advantages->output : nullptr, node->output, T, d, K);
        CheckError(name + " forward");
    };
    node->free = [=]()
    {
        cudaFree(u);
        node->clear();
    };
    return node;
}

inline graph F_psi(const graph& h0, const graph& policy, const graph& actions)
{
    return CAPO::last_layer_curvature("F(ψ)", h0, policy, actions, nullptr);
}

inline graph H_psi(const graph& h0, const graph& policy, const graph& actions, const graph& advantages)
{
    return CAPO::last_layer_curvature("H(ψ)", h0, policy, actions, advantages);
}

// policy = SOFTMAX(head.forward(h0)) and both record their input, so h0 sits two nodes up from the policy
template<class Head>
inline graph head_input(const graph& policy, const Head& head)
{
    const graph logits = (policy && !policy->inputs.empty()) ? policy->inputs[0] : nullptr;
    const graph h0     = (logits && !logits->inputs.empty()) ? logits->inputs[0] : nullptr;
    if (!h0 || logits->dim[3] != head.W1.dim[3] || h0->dim[3] != head.W1.dim[2])
    {
        printf("CAPO: policy must be SOFTMAX(policy_head().forward(h0)) to find h0 (policy %s)\n", policy ? policy->op_name.c_str() : "null");
        std::exit(1);
    }
    return h0;
}
}

struct CurvatureGate
{
    float dH_low, dH_high, dF;
    float m_H = 0.0f, m_F = 0.0f;
    bool sequence = false;      // GSPO: one sequence ratio per trajectory instead of one ratio per token
    int T = 0, d = 0, K = 0;   // current call
    int cap = 0;                // rows the buffers are allocated for
    int capacity_hint = 0;      // e.g. max_buff, so variable-length trajectories never reallocate
    float *dW = nullptr, *dB = nullptr, *v = nullptr, *terms = nullptr, *shifts = nullptr;

    CurvatureGate(const float dH_low_, const float dH_high_, const float dF_, const int capacity = 0)
    : dH_low(dH_low_), dH_high(dH_high_), dF(dF_), capacity_hint(capacity) {};
    CurvatureGate(const CurvatureGate&) = delete;
    CurvatureGate& operator=(const CurvatureGate&) = delete;
    ~CurvatureGate() { release(); };

    void set_limits(const float low, const float high, const float kl) {dH_low = low; dH_high = high; dF = kl;}

    void release()
    {
        cudaFree(dW); cudaFree(dB); cudaFree(v); cudaFree(terms); cudaFree(shifts);
        dW = dB = v = terms = shifts = nullptr;
        T = d = K = cap = 0;
    };

    // Grow-only: reallocates only when d/K change or a trajectory is longer than the current capacity
    void reserve(const int T_, const int d_, const int K_)
    {
        if (d_ != d || K_ != K || T_ > cap)
        {
            release();
            d = d_; K = K_;
            cap = std::max(T_, capacity_hint);
            SafeCudaMalloc("CAPO ΔW", dW, (size_t)d * K);
            SafeCudaMalloc("CAPO Δb", dB, (size_t)K);
            SafeCudaMalloc("CAPO v = h @ ΔW", v, (size_t)cap * K);
            SafeCudaMalloc("CAPO terms", terms, (size_t)cap * CAPO::TERMS);
            SafeCudaMalloc("CAPO shifts", shifts, 2);
        }
        T = T_;
    };

    // log_prob_old / clip_eps: the surrogate's π_old and clip range, so the model follows r_t and clipping after the first update.
    // Without log_prob_old the model is the on-policy one (r = 1, nothing clipped).
    bool check(const graph& h0, const graph& policy, const graph& actions, const graph& advantages,
    const Parameter& W, const Parameter* B, const float lr, const OptimizerType optim, const graph& log_prob_old = nullptr, const float clip_eps = 0.0f)
    {
        int T_, d_, K_;
        if (!h0 || !policy || !actions || !advantages || !W.output)
        {
            std::cout << "CurvatureGate: missing required inputs (h0, policy, actions, advantages, W), defaulting true \n";
            return true;
        }
        CAPO::check_shapes("CurvatureGate", h0, policy, actions, advantages, T_, d_, K_);
        if (T_ <= 0) { m_H = m_F = 0.0f; return true; }
        if (log_prob_old && CAPO::rows(log_prob_old) != T_)
        {
            printf("CurvatureGate: log_prob_old rows %lld, policy rows %d\n", CAPO::rows(log_prob_old), T_);
            std::exit(1);
        }
        if (W.dim[2] != d_ || W.dim[3] != K_ || (B && B->total != K_))
        {
            printf("CurvatureGate: W is (%d x %d) but h0/policy give (%d x %d)\n", W.dim[2], W.dim[3], d_, K_);
            std::exit(1);
        }
        reserve(T_, d_, K_);
        const int tpb = THREADSPERBLOCK;
        const int wpg = (d * K + tpb - 1) / tpb;
        const int bpg = (K + tpb - 1) / tpb;
        const int vpg = ((unsigned long long)T * K + tpb - 1) / tpb;
        const int rpg = ((unsigned long long)T * 32 + tpb - 1) / tpb; // one warp per row

        CAPO::adam_proposed_step_kernel<<<wpg, tpb>>>(W.output, W.grad, W.m, W.v, dW, d * K, W.t, W.b1, W.b2, W.epsilon, W.weight_decay, lr, optim == OptimizerType::AdamW);
        if (B) CAPO::adam_proposed_step_kernel<<<bpg, tpb>>>(B->output, B->grad, B->m, B->v, dB, K, B->t, B->b1, B->b2, B->epsilon, B->weight_decay, lr, optim == OptimizerType::AdamW);
        // v = h0 [T x d] @ ΔW [d x K]
        const dim3 block(BLOCK_SIZE, BLOCK_SIZE);
        const dim3 grid((K + BLOCK_SIZE - 1) / BLOCK_SIZE, (T + BLOCK_SIZE - 1) / BLOCK_SIZE, 1);
        bcmm<<<grid, block>>>(h0->output, dW, v, 1, 1, T, d, K);
        if (B) CAPO::add_row_bias_kernel<<<vpg, tpb>>>(v, dB, T, K);

        CAPO::directional_terms_kernel<<<rpg, tpb>>>(v, policy->output, actions->output, advantages->output,
                                                     log_prob_old ? log_prob_old->output : nullptr, terms, T, K, clip_eps);
        CAPO::reduce_shifts_kernel<<<1, tpb>>>(terms, shifts, T, clip_eps, sequence);
        CheckError("CurvatureGate check");

        float h_shifts[2];
        cudaMemcpy(h_shifts, shifts, 2 * sizeof(float), cudaMemcpyDeviceToHost);
        m_H = h_shifts[0];
        m_F = h_shifts[1];
        return dH_low <= m_H && m_H <= dH_high && m_F <= dF;
    };

};

inline void resize_rows(const graph& X, const int T)
{
    X->dim[2] = T;
    X->total  = (long long)X->dim[0] * X->dim[1] * T * X->dim[3];
}

inline double inverse_std(const double mean, const double var)
{
    const double sd = std::sqrt(std::max(var, 0.0));
    return sd > 1e-6 * std::max(1.0, std::abs(mean)) ? 1.0 / sd : 0.0;
}

inline void normalize(std::vector<float>& X)
{
    double mean = 0.0, var = 0.0;
    for (const float &x : X) mean += x;
    mean /= (double)X.size();
    for (const float &x : X) var += (x - mean) * (x - mean);
    const double inv_std = inverse_std(mean, var / (double)X.size());
    for (float &x : X) x = (float)((x - mean) * inv_std);
}

inline void gae(const std::vector<float>& traj, std::vector<float>& advantages, std::vector<float>& returns, const int start, const int T,
const float next_val, const float gamma, const float lam, const float v_scale = 1.0f)
{
    float acc = 0.f, next_value = next_val * v_scale;
    for (int t = start + T - 1; t >= start; --t)
    {
        const float* row  = traj.data() + (size_t)t * 5;
        const float value = row[REPLAY::VALUE] * v_scale;
        const float mask  = 1.f - row[REPLAY::DONE];
        const float delta = row[REPLAY::REWARD] + gamma * next_value * mask - value;
        acc           = delta + gamma * lam * mask * acc;
        advantages[t] = acc;
        returns[t]    = acc + value;
        next_value    = value;
    }
}

inline void check_finite(const str& who, const float loss)
{
    if (std::isfinite(loss)) return;
    printf("%s: policy loss is %f, set debug_nan = true to find the node\n", who.c_str(), loss);
    std::exit(1);
}

inline void check_trajectories(const str& who, const std::vector<std::pair<int,int>>& trajectories, const int max_buff, const int total)
{
    if (trajectories.empty()) { printf("%s: update() needs at least one trajectory\n", who.c_str()); std::exit(1); }
    for (const auto& [start, T] : trajectories) if (T < 1 || T > max_buff || start < 0 || start > total - T)
    {
        printf("%s: trajectory (start %d, T %d) does not fit max_buff %d and replay size %d\n", who.c_str(), start, T, max_buff, total);
        std::exit(1);
    }
}

inline std::vector<Parameter*> unique_parameters(const graph_tree& nodes)
{
    std::vector<Parameter*> params;
    std::unordered_set<Parameter*> seen;
    for (const auto& node : nodes) for (Parameter* p : node->params) if (seen.insert(p).second) params.push_back(p);
    return params;
}

template<class AC>
inline void check_policy_head(const str& who)
{
    if (has_policy_head<AC>::value) return;
    printf("%s: curvature gate requested but the actor-critic has no policy_head()\n", who.c_str());
    std::exit(1);
}

// Value based optimization methods
static __global__ void double_dqn_targets(const float* __restrict__ q_online, const float* __restrict__ q_next, const float* __restrict__ replay_traj,
const int* __restrict__ d_idx, float* __restrict__ target, const int batch, const int action_dim, const float gamma)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    const float* q = q_online + (size_t)b * action_dim;
    int best = 0;
    for (int a = 1; a < action_dim; ++a) if (q[a] > q[best]) best = a;
    const float* row = replay_traj + (size_t)d_idx[b] * 5;
    target[b] = row[REPLAY::REWARD] + gamma * (1.f - row[REPLAY::DONE]) * q_next[(size_t)b * action_dim + best];
}

template<class DQN>
struct DQNTrainer
{
    /*
        @brief:
        One gradient step per call on a minibatch sampled uniformly from the filled part of the replay buffer.
        Targets r + γ(1-done)·max_a Q_target(s',a) are computed from the target network at training time,
        so they always reflect the current target weights. Loss is Huber on the taken action only.
        double_q picks a with the online network and evaluates it with the target network.
    */
    DQN &Q, &Q_target; RL_Replay &rep;
    std::mt19937 rng{std::random_device{}()};
    int batch; float gamma, lr, delta; bool double_q;
    bool  clip_grad = false;
    float max_norm  = 1.0f;

    GraphOperations go_q, go_t, go_o;
    graph S, S_next, q_pred, q_next, q_online, loss;
    float *target, *actions; int *d_idx;
    std::vector<int> h_idx;

    DQNTrainer(DQN& Q_on, DQN& Q_tgt, RL_Replay& replay, const int b, const float gamma_ = 0.99f, const float lr_ = LEARNING_RATE, const float delta_ = 1.0f, const bool double_q_ = false)
    : Q(Q_on), Q_target(Q_tgt), rep(replay), batch(b), gamma(gamma_), lr(lr_), delta(delta_), double_q(double_q_), h_idx(b)
    {
        if (!rep.next_state)
        {
            printf("DQNTrainer: replay has no next_state, build it with RL_Replay(total, state_total, true)\n");
            std::exit(1);
        }
        SafeCudaMalloc("DQN Target",  target,  batch);
        SafeCudaMalloc("DQN Actions", actions, batch);
        SafeCudaMalloc("DQN Indices", d_idx,   batch);

        S      = std::make_shared<NodeBackProp>("DQN Batch State",      batch, 1, 1, rep.state_total, 1);
        S_next = std::make_shared<NodeBackProp>("DQN Batch Next State", batch, 1, 1, rep.state_total, 1);
        q_pred = Q.build_train(S);
        q_next = Q_target.build_train(S_next);
        loss   = GraphOperations::HuberLoss(q_pred, target, actions, delta, true);
        go_q.nodes = topological_sort(loss);
        go_t.nodes = topological_sort(q_next);
        if (double_q)
        {
            q_online   = Q.build_train(S_next);
            go_o.nodes = topological_sort(q_online);
        }
    }

    DQNTrainer(const DQNTrainer&) = delete;
    DQNTrainer& operator=(const DQNTrainer&) = delete;
    ~DQNTrainer()
    {
        go_q.clear_graph(); go_t.clear_graph(); go_o.clear_graph();
        S->clear(); S_next->clear();
        cudaFree(target); cudaFree(actions); cudaFree(d_idx);
    }

    void seed(const uint64_t s) {rng.seed(s);}

    void step(const int filled)
    {
        if (filled < 1 || filled > rep.total)
        {
            printf("DQNTrainer: filled is %d but the replay holds 1 to %d rows\n", filled, rep.total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK, bpg = (batch + tpb - 1) / tpb;
        std::uniform_int_distribution<int> pick(0, filled - 1);
        for (int& i : h_idx) i = pick(rng);
        cudaMemcpy(d_idx, h_idx.data(), batch * sizeof(int), cudaMemcpyHostToDevice);

        dqn_gather_batch<<<((size_t)rep.state_total * batch + tpb - 1) / tpb, tpb>>>(rep.state, rep.next_state, rep.traj,
            S->output, S_next->output, actions, d_idx, rep.state_total, batch);
        go_t.forward();
        if (double_q)
        {
            go_o.forward();
            double_dqn_targets<<<bpg, tpb>>>(q_online->output, q_next->output, rep.traj, d_idx, target, batch, q_next->dim[3], gamma);
        }
        else dqn_targets<<<bpg, tpb>>>(q_next->output, rep.traj, d_idx, target, batch, q_next->dim[3], gamma);
        CheckError("DQN batch targets");

        go_q.zero_grad();
        go_q.forward();
        go_q.backward();
        go_q.ParameterUpdate(nullptr, false, lr, OptimizerType::AdamW, false, clip_grad, max_norm);
    };

    void sync_target(const float tau = 1.0f)
    {
        const auto online = unique_parameters(go_q.nodes), target_params = unique_parameters(go_t.nodes);
        if (online.empty() || online.size() != target_params.size() || tau <= 0.0f || tau > 1.0f)
        {
            printf("DQNTrainer: cannot sync %zu target parameters with %zu online ones at tau %g\n", target_params.size(), online.size(), tau);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        for (size_t i = 0; i < online.size(); ++i)
        {
            Parameter &q = *online[i], &t = *target_params[i];
            if (q.total != t.total) { printf("DQNTrainer: %s and %s differ in size\n", q.op_name.c_str(), t.op_name.c_str()); std::exit(1); }
            if (tau == 1.0f) { cudaMemcpy(t.output, q.output, q.total * sizeof(float), cudaMemcpyDeviceToDevice); continue; }
            ScaleValue(t.output, 1.0f - tau, t.total);
            Accumulate<<<(t.total + tpb - 1) / tpb, tpb>>>(q.output, t.output, t.total, tau);
        }
        CheckError("DQN target sync");
    }

    void read_loss() {cudaMemcpy(&Q.pi_loss, loss->output, sizeof(float), cudaMemcpyDeviceToHost);}
};

// Policy gradient methods
template<class AC>
struct PPOTrainer 
{
    AC &ac;
    RL_Replay &rep;
    float clip_eps, c1, c2, lr;
    int   epochs, batch;
    std::unique_ptr<CurvatureGate> gate;

    std::mt19937 rng{std::random_device{}()};
    bool  curvature_first_epoch_only = false; // the gate tracks ratio and clipping, so later epochs are modelled too
    float dhigh = 1e-2f;
    float dlow = -1e-2f;
    float d_f = 1e-4f;
    float target_kl = 0.0f;
    bool  clip_grad = false;
    float max_norm  = 1.0f;

    GraphOperations go;
    graph states_g, actions_g, log_probs_old_g, advantages_g, returns_g;
    graph probs, clip, vf, ent, kl;

    PPOTrainer(AC& ac, RL_Replay& replay, const bool curve_check, const int ppo_epochs = 4, const int mini_batch = 64, const float learning_rate = LEARNING_RATE,
    const float c1_ = 0.5f, const float c2_ = 0.01f, const float clip_eps_ = 0.2f) : ac(ac), rep(replay), clip_eps(clip_eps_), c1(c1_), c2(c2_),
    lr(learning_rate), epochs(ppo_epochs), batch(mini_batch)
    {
        if (!curve_check) return;
        check_policy_head<AC>("PPOTrainer");
        gate = std::make_unique<CurvatureGate>(dlow, dhigh, d_f, rep.total);
    };

    PPOTrainer(const PPOTrainer&) = delete;
    PPOTrainer& operator=(const PPOTrainer&) = delete;
    ~PPOTrainer() {release();}

    void seed(const uint64_t s) {rng.seed(s);}
            
    graph loss(const graph& states, const graph& actions, const graph& log_prob, const graph& advantages, const graph& returns)
    {
        auto [pi, v_pred] = ac.build_train(states); // [B x A], [B x 1]
        probs = pi;
        auto log_probs_new = GraphOperations::Log(probs);  log_probs_new->op_name = "New Log Probabilities"; // [B x A]
        auto log_pa_new    = GraphOperations::GatherAction(log_probs_new, actions); log_pa_new->op_name = "New Log Action Probability"; // [B x 1]
        auto log_ratio = GraphOperations::Subtract(log_pa_new, log_prob); log_ratio->op_name = "Log Ratio"; // [B x 1]
        auto ratio     = GraphOperations::Exp(log_ratio); ratio->op_name = "Ratio"; //[B x 1]
        auto obj1   = GraphOperations::Multiply(ratio, advantages); obj1->op_name = "Objective 1"; // [B x 1]
        auto obj2   = GraphOperations::Multiply(GraphOperations::Clamp(ratio, 1.0f - clip_eps, 1.0f + clip_eps), advantages); obj2->op_name = "Objective 2"; //[B x 1]
        clip = GraphOperations::Scale(GraphOperations::BATCHMEAN(GraphOperations::Min(obj1, obj2)), -1.0f); clip->op_name = "Policy Loss Function"; //[1 x 1]
        vf   = GraphOperations::MeanSquaredError(v_pred, returns, false); vf->op_name = "Value MSE"; //[1x1]
        auto L_vf   = GraphOperations::Scale(vf, c1); L_vf->op_name = "Value Function Loss"; //[1x1]
        ent  = GraphOperations::Scale(GraphOperations::BATCHMEAN(GraphOperations::Entropy(probs)), (float)probs->dim[3]); ent->op_name = "Mean Entropy"; //[1x1]
        auto L_ent  = GraphOperations::Scale(ent, -c2); L_ent->op_name = "Entropy Loss";
        auto total  = GraphOperations::Add(clip, L_vf);
        if (target_kl > 0.0f)
        {
            kl    = GraphOperations::BATCHMEAN(GraphOperations::Subtract(ratio, log_ratio)); kl->op_name = "Approximate KL + 1"; //[1x1]
            total = GraphOperations::Add(total, GraphOperations::Scale(kl, 0.0f));
        }
        if constexpr (has_aux_loss<AC>::value) total = GraphOperations::Add(total, ac.aux_loss());
        auto Last   = GraphOperations::Add(total, L_ent, true);
        Last->op_name = "Final PPO Loss";
        return Last;
    };

    void release()
    {
        go.nodes.erase(std::remove(go.nodes.begin(), go.nodes.end(), states_g), go.nodes.end());
        go.clear_graph();
        states_g = kl = nullptr;
    };

    void build(const graph& states)
    {
        if (states_g == states && (target_kl <= 0.0f || kl)) return;
        release();
        states_g        = states;
        actions_g       = GraphOperations::Make("Actions", {batch, 1, 1, 1}, true); // Argmax of (Model.Q)
        log_probs_old_g = GraphOperations::Make("π_old(a|s)", {batch, 1, 1, 1}, true);
        advantages_g    = GraphOperations::Make("A_t", {batch, 1, 1, 1}, true);
        returns_g       = GraphOperations::Make("G_t", {batch, 1, 1, 1}, true);
        go.nodes = topological_sort(loss(states_g, actions_g, log_probs_old_g, advantages_g, returns_g));
    };

    void loop()
    {
        const int total = rep.total; 
        const int tpb   = THREADSPERBLOCK;
        const int bpg   = ((size_t)rep.state_total * batch + tpb - 1) / tpb;
        int* d_idx;
        SafeCudaMalloc("epoch_idx", d_idx, total);
        std::vector<int> h_idx(total);
        std::iota(h_idx.begin(), h_idx.end(), 0);
        graph h0 = nullptr;
        if constexpr (has_policy_head<AC>::value) if (gate)
        {
            h0 = CAPO::head_input(probs, ac.policy_head());
            gate->set_limits(dlow, dhigh, d_f);
        }
        for (int epoch = 0; epoch < epochs; ++epoch)
        {
            const bool gate_epoch = gate && (!curvature_first_epoch_only || epoch == 0);
            double kl_sum = 0.0; int steps = 0;
            std::shuffle(h_idx.begin(), h_idx.end(), rng);
            cudaMemcpy(d_idx, h_idx.data(), total * sizeof(int), cudaMemcpyHostToDevice);
            for (int start = 0; start < total; start += batch, ++steps)
            {
                static_assign_values<<<bpg, tpb>>>(rep.traj,rep.advantages,rep.returns,rep.state,d_idx,actions_g->output,
                log_probs_old_g->output,advantages_g->output,returns_g->output,states_g->output,batch,rep.state_total,std::min(start, total - batch));
                CheckError("Static Assign Values");
                go.zero_grad();
                go.forward();
                go.backward();
                bool accept = true;
                if constexpr (has_policy_head<AC>::value) if (gate_epoch)
                {
                    auto& head = ac.policy_head();
                    accept = gate->check(h0, probs, actions_g, advantages_g, head.W1, &head.B1, lr, OptimizerType::AdamW, log_probs_old_g, clip_eps);
                }
                if (accept) go.ParameterUpdate(nullptr, false, lr, OptimizerType::AdamW, false, clip_grad, max_norm);
                if (kl) kl_sum += ReadValueAt(kl) - 1.0f;
                CheckError("PPO Loop");
            }
            if (kl && kl_sum / steps > 1.5 * target_kl) break;
        }
        ac.pi_loss = ReadValueAt(clip);
        ac.v_loss  = ReadValueAt(vf);
        ac.entropy = ReadValueAt(ent);
        check_finite("PPOTrainer", ac.pi_loss);
        cudaFree(d_idx);
    };

    void update(const graph&states, const float next_val = 0.0f, const float gamma = 0.99f, const float lam =0.95f)
    {
        /*
            @brief:
            Before update is called Replay Buffer generated from past experiences..
            Requires States and Batch trajectory to be filled before call makes sense
        */
        if (rep.total < batch)
        {
            printf("PPOTrainer: replay holds %d rows but the mini batch is %d\n", rep.total, batch);
            std::exit(1);
        }
        returns(gamma, lam, next_val);
        build(states);
        loop();
    };
    
    void returns(const float gamma, const float lam, const float next_val = 0.0f) 
    {
        const int N = rep.total;
        std::vector<float> traj((size_t)N * 5);
        cudaMemcpy(traj.data(), rep.traj, traj.size() * sizeof(float), cudaMemcpyDeviceToHost);
        std::vector<float> advantages(N), returns(N);
        gae(traj, advantages, returns, 0, N, next_val, gamma, lam);
        normalize(advantages);
        cudaMemcpy(rep.advantages, advantages.data(), N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(rep.returns,    returns.data(),    N * sizeof(float), cudaMemcpyHostToDevice);
    };
};

template<class AC>
struct TrajectoryTrainer
{
    struct Graphs { graph h0, probs, log_pa, v_pred, f_pred, clip, vf, ent, kl, fl, last; };
    using Trajectories = std::vector<std::pair<int,int>>;

    AC &ac; RL_Replay &rep; const str name;
    std::unique_ptr<CurvatureGate> gate;
    std::mt19937 rng{std::random_device{}()};
    float clip_eps, c2, learning; int epochs, max_buff;
    float beta      = 0.0f;
    float target_kl = 0.0f;
    float dhigh = 1e-2f;
    float dlow = -1e-2f;
    float d_f = 1e-4f;
    bool  curvature_first_epoch_only = false; // the gate tracks ratio and clipping, so later epochs are modelled too
    bool  clip_grad = false;
    float max_norm  = 1.0f;
    bool  debug_nan = false;
    bool  verbose   = false;

    GraphOperations go; Graphs G;
    graph states_g, actions_g, log_probs_old_g, advantages_g, returns_g;

    TrajectoryTrainer(const str& name_, AC& ac_, RL_Replay& replay, const bool use_gate, const int buff, const int epochs_, const float lr, const float c2_, const float clip_eps_)
    : ac(ac_), rep(replay), name(name_), clip_eps(clip_eps_), c2(c2_), learning(lr), epochs(epochs_), max_buff(buff)
    {
        if (!use_gate) return;
        check_policy_head<AC>(name);
        gate = std::make_unique<CurvatureGate>(dlow, dhigh, d_f, max_buff);
    };

    TrajectoryTrainer(const TrajectoryTrainer&) = delete;
    TrajectoryTrainer& operator=(const TrajectoryTrainer&) = delete;
    virtual ~TrajectoryTrainer() {release();}

    virtual Graphs loss() = 0;

    void seed(const uint64_t s) {rng.seed(s);}

    bool uses_kl() const {return beta > 0.0f || target_kl > 0.0f;}

    void token_objective(Graphs& g)
    {
        auto log_probs_new = RTGraphOperations::Log(g.probs);  log_probs_new->op_name = "New Log Probabilities"; // [B x T x A]
        g.log_pa = RTGraphOperations::GatherAction(log_probs_new, actions_g); g.log_pa->op_name = "New Log Action Probability"; // [B x T x 1]
        auto log_ratio = RTGraphOperations::Subtract(g.log_pa, log_probs_old_g); log_ratio->op_name = "Log Ratio"; // [B x T x 1]
        auto ratio     = RTGraphOperations::Exp(log_ratio); ratio->op_name = "Ratio"; //[B x T x 1]
        auto obj1   = RTGraphOperations::Multiply(ratio, advantages_g); obj1->op_name = "Objective 1"; // [B x T x 1]
        auto obj2   = RTGraphOperations::Multiply(RTGraphOperations::Clamp(ratio, 1.0f - clip_eps, 1.0f + clip_eps), advantages_g); obj2->op_name = "Objective 2"; //[B x T x 1]
        g.clip = RTGraphOperations::Scale(RTGraphOperations::BATCHMEAN(RTGraphOperations::Min(obj1, obj2)), -1.0f); g.clip->op_name = "Policy Loss Function"; //[1 x 1]
        if (uses_kl()) g.kl = RTGraphOperations::BATCHMEAN(RTGraphOperations::Subtract(ratio, log_ratio));
    };

    graph finish(Graphs& g, const graph& objective)
    {
        g.ent = RTGraphOperations::Scale(RTGraphOperations::BATCHMEAN(RTGraphOperations::Entropy(g.probs)), (float)g.probs->dim[3]); g.ent->op_name = "Mean Entropy"; // [1 x 1]
        auto L_ent = RTGraphOperations::Scale(g.ent, -c2); L_ent->op_name = "Entropy Loss"; // [1 x 1]
        auto Last  = RTGraphOperations::Add(objective, L_ent, !g.kl);
        if (g.kl)
        {
            g.kl->op_name = "Approximate KL + 1"; // [1 x 1]
            Last = RTGraphOperations::Add(Last, RTGraphOperations::Scale(g.kl, beta), true);
        }
        Last->op_name = "Final " + name + " Loss"; // [1 x 1]
        return Last;
    };

    virtual void release()
    {
        go.nodes.erase(std::remove(go.nodes.begin(), go.nodes.end(), states_g), go.nodes.end());
        go.clear_graph();
        if (returns_g && !returns_g->freed) returns_g->clear();
        G = Graphs{};
        states_g = returns_g = nullptr;
    };

    virtual void build(const graph& states)
    {
        if (states_g == states && (!uses_kl() || G.kl)) return;
        if (states->freed || states->fixed_total < (long long)max_buff * rep.state_total)
        {
            printf("%s: states must be a live node with room for %d x %d values\n", name.c_str(), max_buff, rep.state_total);
            std::exit(1);
        }
        release();
        states_g        = states;
        actions_g       = GraphOperations::Make("A|S_H", {1, 1, max_buff, 1}, true);
        log_probs_old_g = GraphOperations::Make("π_old(a|s)", {1, 1, max_buff, 1}, true);
        advantages_g    = GraphOperations::Make("A_t", {1, 1, max_buff, 1}, true);
        returns_g       = GraphOperations::Make("G_t", {1, 1, max_buff, 1}, true);
        resize_rows(states_g, max_buff);
        G = loss(); // Built at max capacity
        go.nodes = topological_sort(G.last);
    };

    virtual void gather(const int start, const int T)
    {
        for (const auto& X : {states_g, actions_g, log_probs_old_g, advantages_g, returns_g}) resize_rows(X, T);
        const int tpb = THREADSPERBLOCK;
        const int bpg = ((long long)T * rep.state_total + tpb - 1) / tpb;
        gather_trajectory<<<bpg, tpb>>>(rep.state, rep.traj, rep.advantages, rep.returns,
        start, T, rep.state_total, states_g->output, actions_g->output,
        log_probs_old_g->output, advantages_g->output, returns_g->output);
        CheckError("Gather Trajectory");
    };

    bool step(const bool gate_epoch)
    {
        go.forward(nullptr, false, false, false, debug_nan);
        go.zero_grad(nullptr, false, false, true, debug_nan);
        go.backward(nullptr, false, false, debug_nan);

        // Reject = skip ParameterUpdate entirely; zeroing grads would still move Adam through momentum and weight decay
        bool accept = true;
        if constexpr (has_policy_head<AC>::value) if (gate_epoch)
        {
            auto& head = ac.policy_head();
            if (!G.h0) G.h0 = CAPO::head_input(G.probs, head);
            accept = gate->check(G.h0, G.probs, actions_g, advantages_g, head.W1, &head.B1, learning, OptimizerType::AdamW, log_probs_old_g, clip_eps);
        }
        if (accept) go.ParameterUpdate(nullptr, false, learning, OptimizerType::AdamW, false, clip_grad, max_norm);
        CheckError(name + " Loop");
        return accept;
    };

    void loop(Trajectories trajectories)
    {
        if (gate) gate->set_limits(dlow, dhigh, d_f);
        const int n_traj = (int)trajectories.size();
        for (int epoch = 0; epoch < epochs; ++epoch)
        {
            const bool gate_epoch = gate && (!curvature_first_epoch_only || epoch == 0);
            int n_rejected = 0; double kl_sum = 0.0;
            std::shuffle(trajectories.begin(), trajectories.end(), rng);
            for (const auto& [start, T] : trajectories)
            {
                gather(start, T);
                n_rejected += !step(gate_epoch);
                if (G.kl) kl_sum += ReadValueAt(G.kl) - 1.0f;
            }
            if (verbose && gate_epoch)
                printf("CAPO epoch %d: rejected %d / %d trajectories (%.1f%%) | last m_H %.3e, m_F %.3e\n", epoch, n_rejected, n_traj,
                       100.f * n_rejected / n_traj, gate->m_H, gate->m_F);
            if (target_kl > 0.0f && kl_sum / n_traj > 1.5 * target_kl) break;
        }
        ac.pi_loss = ReadValueAt(G.clip);
        ac.entropy = ReadValueAt(G.ent);
        check_finite(name, ac.pi_loss);
    };
};

template<class AC>
struct GroupTrainer : TrajectoryTrainer<AC>
{
    using Base = TrajectoryTrainer<AC>;
    using typename Base::Trajectories;
    using Base::rep;
    int group_size;

    GroupTrainer(const str& name_, AC& ac, RL_Replay& replay, const bool use_gate, const int buff, const int group_size_, const int epochs_, const float lr,
    const float c2_, const float clip_eps_, const float beta_) : Base(name_, ac, replay, use_gate, buff, epochs_, lr, c2_, clip_eps_), group_size(group_size_)
    {
        this->beta = beta_;
        if (group_size < 2) { printf("%s: group_size must be at least 2, got %d\n", name_.c_str(), group_size); std::exit(1); }
    };

    void update(const graph &states, const Trajectories &batch_trajectories, const float gamma = 0.99f)
    {
        /*
            @brief:
            Before update is called the replay buffer must hold the groups of trajectories described by batch_trajectories.
        */
        const int n_traj = (int)batch_trajectories.size() / group_size * group_size;
        const int extra  = (int)batch_trajectories.size() - n_traj;
        const Trajectories grouped(batch_trajectories.begin(), batch_trajectories.begin() + n_traj);
        check_trajectories(this->name, grouped, this->max_buff, rep.total);
        if (extra) printf("%s: %d trajectories do not fill a group of %d and are skipped\n", this->name.c_str(), extra, group_size);
        returns(grouped, gamma);
        this->build(states);
        this->loop(grouped);
    };

    void returns(const Trajectories &batch_trajectories, const float gamma) 
    {
        /*
            @brief:
            Outcome advantages. Each trajectory's discounted return is normalised against the other
            trajectories in its group, (G - mean_g) / std_g, and that advantage is given to every step of it.
            returns[t] holds the per-step discounted reward-to-go (no critic, no GAE).
        */
        const int n_traj = (int)batch_trajectories.size();
        int steps = 0;
        for (const auto& [start, T] : batch_trajectories) steps = std::max(steps, start + T);

        std::vector<float> traj((size_t)steps * 5), advantages(steps, 0.0f), returns(steps, 0.0f);
        cudaMemcpy(traj.data(), rep.traj, traj.size() * sizeof(float), cudaMemcpyDeviceToHost);

        for (int g = 0; g < n_traj; g += group_size)
        {
            std::vector<float> outcome(group_size);
            for (int j = 0; j < group_size; ++j)
            {
                const auto [start, T] = batch_trajectories[g + j];
                float ret = 0.0f;
                for (int k = T - 1; k >= 0; --k)
                {
                    ret = traj[(size_t)(start + k) * 5 + REPLAY::REWARD] + gamma * ret;
                    returns[start + k] = ret;
                }
                outcome[j] = ret;
            }
            normalize(outcome);
            for (int j = 0; j < group_size; ++j)
            {
                const auto [start, T] = batch_trajectories[g + j];
                std::fill_n(advantages.begin() + start, T, outcome[j]);
            }
        }

        cudaMemcpy(rep.advantages, advantages.data(), steps * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(rep.returns,    returns.data(),    steps * sizeof(float), cudaMemcpyHostToDevice);
    };
};

template<class AC>
struct GSPOTrainer : GroupTrainer<AC>
{
    using typename TrajectoryTrainer<AC>::Graphs;

    GSPOTrainer(AC& ac, RL_Replay& replay, const bool use_gate, const int buff, const int group_size_, const int gspo_epochs = 4, const float lr = LEARNING_RATE,
    const float c2_ = 0.01f, const float clip_eps_ = 4e-4f, const float beta_ = 0.0f)
    : GroupTrainer<AC>("GSPO", ac, replay, use_gate, buff, group_size_, gspo_epochs, lr, c2_, clip_eps_, beta_)
    {
        if (this->gate) this->gate->sequence = true;
    };

    Graphs loss() override
    {
        Graphs g; const float clip_eps = this->clip_eps;
        g.probs = this->ac.train(this->states_g); // [B x T x A], policy only (no value head)
        auto log_probs_new = RTGraphOperations::Log(g.probs);  log_probs_new->op_name = "New Log Probabilities"; // [B x T x A]
        g.log_pa = RTGraphOperations::GatherAction(log_probs_new, this->actions_g); g.log_pa->op_name = "New Log Action Probability"; // [B x T x 1]
        auto log_ratio = RTGraphOperations::Subtract(g.log_pa, this->log_probs_old_g); log_ratio->op_name = "Log Ratio"; // [B x T x 1]
        auto seq_log_ratio = RTGraphOperations::BATCHMEAN(log_ratio); seq_log_ratio->op_name = "Sequence Log Ratio"; // [1 x 1], length-normalised over T
        auto seq_ratio     = RTGraphOperations::Exp(seq_log_ratio); seq_ratio->op_name = "Sequence Ratio"; // [1 x 1]
        auto seq_adv       = RTGraphOperations::BATCHMEAN(this->advantages_g); seq_adv->op_name = "Sequence Advantage"; // [1 x 1], constant across the trajectory
        auto obj1   = RTGraphOperations::Multiply(seq_ratio, seq_adv); obj1->op_name = "Objective 1"; // [1 x 1]
        auto obj2   = RTGraphOperations::Multiply(RTGraphOperations::Clamp(seq_ratio, 1.0f - clip_eps, 1.0f + clip_eps), seq_adv); obj2->op_name = "Objective 2"; // [1 x 1]
        g.clip = RTGraphOperations::Scale(RTGraphOperations::Min(obj1, obj2), -1.0f); g.clip->op_name = "Policy Loss Function"; // [1 x 1]
        if (this->uses_kl()) g.kl = RTGraphOperations::Subtract(seq_ratio, seq_log_ratio);
        g.last = this->finish(g, g.clip);
        return g;
    };
};

template<class AC>
struct GRPOTrainer : GroupTrainer<AC>
{
    using typename TrajectoryTrainer<AC>::Graphs;

    GRPOTrainer(AC& ac, RL_Replay& replay, const bool use_gate, const int buff, const int group_size_, const int grpo_epochs = 4, const float lr = LEARNING_RATE,
    const float c2_ = 0.01f, const float clip_eps_ = 0.2f, const float beta_ = 0.0f)
    : GroupTrainer<AC>("GRPO", ac, replay, use_gate, buff, group_size_, grpo_epochs, lr, c2_, clip_eps_, beta_) {};

    Graphs loss() override
    {
        Graphs g;
        g.probs = this->ac.train(this->states_g); // [B x T x A], policy only (no value head)
        this->token_objective(g);
        g.last = this->finish(g, g.clip);
        return g;
    };
};

struct ReturnScale
{
    bool  normalize_value = true;
    float ret_scale = 1.f;
    float ret_sq    = 0.f;
    bool  ret_init  = false;
    float ret_beta  = 0.9f;   // EMA factor per update for E[G^2]

    float update_scale(const double batch_sq)
    {
        if (!normalize_value) return 1.f;
        const float previous = ret_scale;
        ret_sq    = ret_init ? ret_beta * ret_sq + (1.f - ret_beta) * (float)batch_sq : (float)batch_sq;
        ret_init  = true;
        ret_scale = std::max(sqrtf(ret_sq), 1e-2f);
        return previous / ret_scale;
    };

    template<class AC>
    void rescale_head(AC& ac, const float factor)
    {
        if constexpr (has_value_head<AC>::value)
        {
            auto& head = ac.value_head();
            ScaleValue(head.W1.output, factor, head.W1.total);
            ScaleValue(head.B1.output, factor, head.B1.total);
        }
    };

    // The value head's outputs are only meaningful together with ret_scale, so it is saved beside the weights
    void save_stats(const str& filename) const
    {
        std::ofstream f(filename, std::ios::binary);
        if (!f) { std::cerr << "Error opening file for saving: " << filename << std::endl; return; }
        f.write(reinterpret_cast<const char*>(&ret_scale), sizeof(float));
        f.write(reinterpret_cast<const char*>(&ret_sq),    sizeof(float));
        f.write(reinterpret_cast<const char*>(&ret_init),  sizeof(bool));
    }

    void load_stats(const str& filename)
    {
        std::ifstream f(filename, std::ios::binary);
        if (!f) { std::cout << "No return stats at " << filename << " -> starting value scale at 1\n"; return; }
        float scale = 0.f, sq = 0.f; char init = 0;
        f.read(reinterpret_cast<char*>(&scale), sizeof(float));
        f.read(reinterpret_cast<char*>(&sq),    sizeof(float));
        f.read(&init, sizeof(bool));
        if (!f || !(scale > 0.f) || !std::isfinite(scale) || !(sq >= 0.f) || !std::isfinite(sq))
        {
            std::cerr << "Return stats at " << filename << " are damaged\n";
            std::exit(1);
        }
        ret_scale = scale; ret_sq = sq; ret_init = init != 0;
        std::cout << "Loaded return scale " << ret_scale << " from " << filename << "\n";
    }
};

template<class AC>
struct TPPOTrainer : TrajectoryTrainer<AC>, ReturnScale
{
    using Base = TrajectoryTrainer<AC>;
    using typename Base::Graphs;
    using typename Base::Trajectories;
    using Base::rep;
    float c1;

    TPPOTrainer(AC& ac, RL_Replay& replay, bool curve_check, const int buff, const int ppo_epochs = 4, const float lr = LEARNING_RATE, const float c1_ = 0.5f, const float c2_ = 0.01f, const float clip_eps_ = 0.2f)
    : Base("TPPO", ac, replay, curve_check, buff, ppo_epochs, lr, c2_, clip_eps_), c1(c1_) {};

    Graphs loss() override
    {
        Graphs g;
        auto [h0, probs, v_pred] = this->ac.train(this->states_g); // [B x T x 4], // [B x T x 1]
        g.h0 = h0; g.probs = probs; g.v_pred = v_pred;
        this->token_objective(g);
        g.vf = RTGraphOperations::MeanSquaredError(v_pred, this->returns_g, false); g.vf->op_name = "Value MSE"; // [1 x 1]
        auto L_vf = RTGraphOperations::Scale(g.vf, c1); L_vf->op_name = "Value Function Loss";//[1 x 1]
        g.last = this->finish(g, RTGraphOperations::Add(g.clip, L_vf));
        return g;
    };

    void update(const graph &states, const Trajectories &batch_trajectories, const std::vector<float> &next_vals, const float gamma = 0.99f, const float lam = 0.95f)
    {
        check_trajectories(this->name, batch_trajectories, this->max_buff, rep.total);
        if (next_vals.size() != batch_trajectories.size())
        {
            printf("TPPO: %zu bootstrap values for %zu trajectories\n", next_vals.size(), batch_trajectories.size());
            std::exit(1);
        }
        returns(batch_trajectories, next_vals, gamma, lam);
        this->build(states);
        this->loop(batch_trajectories);
        this->ac.v_loss = ReadValueAt(this->G.vf);
    };

    void update(const graph &states, const Trajectories &batch_trajectories, const float next_val = 0.0f, const float gamma = 0.99f, const float lam = 0.95f)
    {
        check_trajectories(this->name, batch_trajectories, this->max_buff, rep.total);
        update(states, batch_trajectories, bootstraps(batch_trajectories, next_val), gamma, lam);
    };

    std::vector<float> bootstraps(const Trajectories &batch_trajectories, const float next_val) const
    {
        int filled = 0;
        for (const auto& [start, T] : batch_trajectories) filled = std::max(filled, start + T);
        std::vector<float> next_vals;
        for (const auto& [start, T] : batch_trajectories)
        {
            const int end = start + T;
            const bool continues = std::any_of(batch_trajectories.begin(), batch_trajectories.end(), [&](const auto& p){return p.first == end;});
            float done = 0.f, value = next_val;
            cudaMemcpy(&done, rep.traj + (size_t)(end - 1) * 5 + REPLAY::DONE, sizeof(float), cudaMemcpyDeviceToHost);
            if (done == 0.f && end != filled)
            {
                if (!continues)
                {
                    printf("TPPO: trajectory (start %d, T %d) is cut without done, pass one bootstrap value per trajectory\n", start, T);
                    std::exit(1);
                }
                cudaMemcpy(&value, rep.traj + (size_t)end * 5 + REPLAY::VALUE, sizeof(float), cudaMemcpyDeviceToHost);
            }
            next_vals.push_back(value);
        }
        return next_vals;
    };

    void returns(const Trajectories &batch_trajectories, const std::vector<float> &next_vals, const float gamma, const float lam)
    {
        int N = 0;
        for (const auto& [start, T] : batch_trajectories) N = std::max(N, start + T);
        std::vector<float> traj((size_t)N * 5), advantages(N, 0.f), returns(N, 0.f), used;
        cudaMemcpy(traj.data(), rep.traj, traj.size() * sizeof(float), cudaMemcpyDeviceToHost);

        // Stored values and the bootstrap come from the value head in scaled units
        double batch_sq = 0.0;
        for (size_t i = 0; i < batch_trajectories.size(); ++i)
        {
            const auto [start, T] = batch_trajectories[i];
            gae(traj, advantages, returns, start, T, next_vals[i], gamma, lam, normalize_value ? ret_scale : 1.f);
            used.insert(used.end(), advantages.begin() + start, advantages.begin() + start + T);
            for (int t = start; t < start + T; ++t) batch_sq += (double)returns[t] * returns[t];
        }
        normalize(used);
        size_t u = 0;
        for (const auto& [start, T] : batch_trajectories) for (int t = start; t < start + T; ++t) advantages[t] = used[u++];

        if (normalize_value)
        {
            const float factor = update_scale(batch_sq / (double)used.size());
            rescale_head(this->ac, factor);
            for (float &g : returns) g /= ret_scale;
            for (int t = 0; t < N; ++t) traj[(size_t)t * 5 + REPLAY::VALUE] *= factor;
            cudaMemcpy(rep.traj, traj.data(), traj.size() * sizeof(float), cudaMemcpyHostToDevice);
        }

        cudaMemcpy(rep.advantages, advantages.data(), N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(rep.returns,    returns.data(),    N * sizeof(float), cudaMemcpyHostToDevice);
    };
};


// =====================================================================================================
// OFF-POLICY TPPO WITH EMPHATIC WEIGHTINGS (ACE)
// PARTS 0-5 are design notes (comments). PART 6 is the OffTPPOTrainer<AC> implementation.
// =====================================================================================================
//
// Source: Graves, Imani, Kumaraswamy, White, "Off-Policy Actor-Critic with Emphatic Weightings",
//         JMLR 24 (2023), arXiv:2111.08172. Reference code: github.com/gravesec/actor-critic-with-emphatic-weightings
//
// Layout of this file
//   PART 0  Why PPO breaks on off-policy data and what ACE changes (one paragraph of math)
//   PART 1  Symbols mapped onto RL_Replay / the existing trainers
//   PART 2  Hand-worked experiment: the paper's 3-state counterexample, number by number
//   PART 3  Pseudocode for that experiment as a host loop (semi-gradient vs emphatic)
//   PART 4  OffPPOTrainer<AC> pseudo-implementation, laid out like TPPOTrainer
//   PART 5  Open decisions before writing the real thing
//   PART 6  OffTPPOTrainer<AC>: large trajectory replay + GPU emphasis/V-trace + emphasis-weighted clipped PPO

/* =====================================================================================================
   PART 0 : THE IDEA IN ONE PARAGRAPH
   =====================================================================================================

   Objective (weighted excursions, eq. 6):    J(θ) = Σ_s d_μ(s) · i(s) · v_π(s)
       d_μ  = state distribution of whatever policy filled the buffer (μ = behaviour policy)
       i(s) = interest: how much we care about s (uniform: 1 everywhere, episodic: 1 only at the start state)

   The true gradient (Theorem 2):             ∇J = Σ_s m(s) · Σ_a ∇π(a|s) · q_π(s,a)
       m(s') = d_μ(s') i(s') + Σ_{s,a} π(a|s) P(s'|s,a) γ m(s)      <- "emphatic weighting", bootstraps BACKWARD in time

   What PPO / OffPAC actually follow:         Σ_s d_μ(s) · Σ_a ∇π(a|s) · q_π(s,a)       <- the "semi-gradient"

   The only difference is the per-state weight: m(s) vs d_μ(s). Minibatches already sample s ~ d_μ, so to
   follow the true gradient we multiply each step's loss by   M_t ≈ m(S_t) / d_μ(S_t).   That is all ACE is:

       θ ← θ + α · ρ_t · M_t · δ_t · ∇log π(A_t|S_t)          ρ_t = π(A_t|S_t) / μ(A_t|S_t)

   Why it matters: with a shared network (aliasing, which every function approximator has to some degree), d_μ
   weighting lets states the behaviour policy visits often out-vote states that matter more to the target policy.
   PART 2 shows that flipping the sign of the update. With enough capacity (strong growth condition, Prop. 4) the
   weighting stops mattering, which is why plain PPO usually works anyway.

   M_t has two estimators (Section 5.2):
     (a) trace :  F_t = γ_t · ρ_{t-1} · F_{t-1} + i_t,   F at trajectory start = i_start
                  M_t = (1-η) i_t + η F_t                       unbiased for a fixed π, high variance (products of ρ)
     (b) direct:  learn f_φ(s) ≈ m(s)/d_μ(s) with a backward TD update
                  target_t = i_t + γ_t · ρ_{t-1} · f_φ(S_{t-1})     (stop-grad on f_φ(S_{t-1}))
                  loss_f   = ½ (f_φ(S_t) − target_t)²
                  M_t = (1-η) i_t + η f_φ(S_t)                  biased, low variance, can be trained from replay
   η ∈ [0,1] slides from the semi-gradient (η=0, plain OffPAC/PPO weighting) to the full gradient (η=1).
   The paper's default is η = 0.1; its best variant overall was direct + episodic interest.
*/

/* =====================================================================================================
   PART 1 : SYMBOLS -> WHERE THEY LIVE IN THE LIBRARY
   =====================================================================================================

   Paper symbol          | Library location                                   | Notes
   ----------------------+----------------------------------------------------+---------------------------------------
   S_t                   | rep.state[t * state_total ...]                     | unchanged
   A_t                   | rep.traj[t*5 + REPLAY::ACTION]                     | unchanged
   R_{t+1}               | rep.traj[t*5 + REPLAY::REWARD]                     | unchanged
   log μ(A_t|S_t)        | rep.traj[t*5 + REPLAY::LOGPROB]                    | SAME slot, new meaning: log-prob under
                         |                                                    | whichever policy collected the step.
                         |                                                    | For a fresh rollout μ = π_old, so
                         |                                                    | on-policy PPO is the special case.
   v_old(S_t)            | rep.traj[t*5 + REPLAY::VALUE]                      | stale for old data, recompute (PART 4)
   γ_{t+1}               | γ · (1 - rep.traj[t*5 + REPLAY::DONE])             | transition-based discount
   i_t                   | derived from batch_trajectories {start, T}         | episodic: i=1 at k==0 of a trajectory
                         |                                                    | that begins at a real episode start
   log π_old(A_t|S_t)    | NEW device buffer, filled by a no-grad pass        | snapshot of current θ before epochs
   ρ_t = π_θ/μ           | Exp(log_pa_new − log_mu)                           | the same "Ratio" node PPO builds
   w_t = π_old/μ         | NEW buffer, truncated: min(w_t, rho_bar)           | constant during the epochs
   M_t                   | NEW buffer [N]                                     | emphasis, constant during the epochs
   δ_t / A_t             | rep.advantages                                     | off-policy corrected (V-trace style)
   v target              | rep.returns                                        | off-policy corrected

   Trajectory bookkeeping is exactly TPPOTrainer's std::vector<std::pair<int,int>> {start, T}. ACE needs
   contiguous trajectories because both F_t and the f_φ target look one step BACK (S_{t-1}, ρ_{t-1}).
*/

/* =====================================================================================================
   PART 2 : HAND-WORKED EXPERIMENT (paper Figure 1a, Section 8.1)
   =====================================================================================================

                    s0
             a0,r=0/  \a1,r=0
                  s1    s2          <- s1 and s2 have the SAME features (aliased): one shared π(·|s1/s2)
       a0,r=2 / a1,r=0  a0,r=0 / a1,r=1
                    terminal

   Behaviour μ(a0) = 0.25, μ(a1) = 0.75 in every state. Interest i = 1 everywhere (uniform). γ = 1 inside the
   episode, 0 on termination. Target policy π(a0|s0) = p0 = 0.9, π(a0|s1,s2) = p = 0.9 (near optimal).

   Step 1, behaviour state distribution d_μ (every episode is exactly 2 steps):
       d_μ(s0) = 0.5      d_μ(s1) = 0.5 · 0.25 = 0.125      d_μ(s2) = 0.5 · 0.75 = 0.375

   Step 2, emphatic weighting m (recursion from Definition 1, only s0 leads anywhere):
       m(s0) = d_μ(s0)                          = 0.5
       m(s1) = d_μ(s1) + π(a0|s0) · m(s0)       = 0.125 + 0.9 · 0.5 = 0.575
       m(s2) = d_μ(s2) + π(a1|s0) · m(s0)       = 0.375 + 0.1 · 0.5 = 0.425

   Step 3, action values (both aliased states terminate immediately):
       q(s1,a0) = 2   q(s1,a1) = 0   ->  q(s1,a0) − q(s1,a1) = +2
       q(s2,a0) = 0   q(s2,a1) = 1   ->  q(s2,a0) − q(s2,a1) = −1

   Step 4, gradient on the shared logit θ(alias, a0). Softmax over 2 actions gives ∂π(a0)/∂θ = p(1−p) and
   ∂π(a1)/∂θ = −p(1−p), so per state the inner sum is p(1−p) · [q(s,a0) − q(s,a1)]. With weights w(s):
       g = p(1−p) · [ w(s1) · (+2) + w(s2) · (−1) ]

       semi-gradient (PPO/OffPAC), w = d_μ :  0.125·2 − 0.375 = −0.125  ->  pushes the aliased states toward a1  ✗
       true gradient (ACE),         w = m   :  0.575·2 − 0.425 = +0.725  ->  pushes the aliased states toward a0  ✓

   The semi-gradient walks AWAY from the optimum even when initialised next to it (paper Fig. 1b). s2 is visited
   3x more by μ, so it out-votes s1, even though under π almost all the value flows through s1.

   Step 5, check that the sampled trace gives the right M_t (η = 1, uniform interest):
       episode s0 -a0-> s1:  F_0 = i_0 = 1
                             ρ_0 = π(a0|s0)/μ(a0|s0) = 0.9 / 0.25 = 3.6
                             F_1 = γ ρ_0 F_0 + i_1 = 3.6 + 1 = 4.6       and m(s1)/d_μ(s1) = 0.575/0.125 = 4.6  ✓
       episode s0 -a1-> s2:  ρ_0 = 0.1 / 0.75 = 0.1333
                             F_1 = 0.1333 + 1 = 1.1333                   and m(s2)/d_μ(s2) = 0.425/0.375 = 1.1333 ✓
   (Exact here because each aliased state has a single predecessor; in general it holds in expectation.)

   The same numbers in the minibatch: a step at s1 now carries weight 4.6 and a step at s2 carries 1.13. Averaged over
   d_μ that is 0.125·4.6 : 0.375·1.13 = 0.575 : 0.425, which is exactly m. Multiplying the loss by M_t is the whole fix.

   Episodic interest instead (i = 1 only at s0): F_1 = ρ_0 = 3.6 or 0.133, F_0 = 1. Same ordering, start-state objective.
*/

/* =====================================================================================================
   PART 3 : PSEUDOCODE FOR THE EXPERIMENT (host only, exact q, no critic, no library calls)
   =====================================================================================================

   // θ[2][2]: logits for (s0) and (alias s1/s2), init so π(a0) = 0.9 in both
   // true q from PART 2 step 3 (π-dependent at s0: q(s0,a0) = v(s1), q(s0,a1) = v(s2))
   //
   // for episode in 0..2000:
   //     F = 0; rho_prev = 0; s = s0; g_semi = 0; g_ace = 0
   //     for t in 0..1:
   //         a     = sample(μ)                          // behaviour picks the action
   //         i_t   = 1                                  // uniform interest (episodic: t == 0 ? 1 : 0)
   //         F     = (t == 0) ? i_t : rho_prev * F + i_t
   //         M     = (1 - η) * i_t + η * F
   //         rho   = π_θ(a|s) / μ(a|s)
   //         adv   = q(s,a) - v(s)                      // exact here; δ_t from the critic in PART 4
   //         glog  = ∇_θ log π_θ(a|s)                   // softmax: e_a - π
   //         g_semi += rho * adv * glog                 // what PPO/OffPAC do
   //         g_ace  += rho * M * adv * glog             // ACE
   //         rho_prev = rho; s = next(s, a)
   //     θ += α * (use_ace ? g_ace : g_semi)
   //     log J_μ(θ) = Σ_s d_μ(s) v_π(s) and π(a0 | alias)
   //
   // Expected result (paper Fig. 1/2): semi-gradient drives π(a0|alias) toward 0 and J falls from about 1.2 to
   // about 0.9. ACE with η ≥ 0.5 pushes π(a0|alias) toward 1, and even η = 0.25 lands far better than η = 0.
   //
   // Snake analogue: the same failure shows up when the replay is dominated by an old or scripted policy that
   // spends most of its time in boring states that look like the critical states your current policy reaches.
*/

/* =====================================================================================================
   PART 4 : OffPPOTrainer<AC> PSEUDO-IMPLEMENTATION
   =====================================================================================================
   Shape follows TPPOTrainer: same AC contract (train() -> {h0, probs, v}), the same {start, T} trajectory list,
   the same per-trajectory gather + forward/backward + optional CurvatureGate. Changes are marked [NEW].

   The core trick: write ACE as a PPO surrogate so clipping still works when μ is far from π.
   Split the importance ratio into two parts:

       ρ_t = π_θ/μ = (π_θ/π_old) · (π_old/μ) = r_t · w_t

       r_t : the usual PPO ratio against a snapshot π_old taken at the start of update(). It starts at 1, so the clip
             window [1−ε, 1+ε] stays meaningful.
       w_t : the behaviour correction π_old/μ. Constant during the epochs, truncated at rho_bar (V-trace style) for
             variance.

       L_pi = − mean_t[ M_t · w_t · min( r_t A_t , clip(r_t, 1±ε) A_t ) ]

   Unclipped gradient:  M_t · w_t · r_t · A_t · ∇log π  =  M_t · ρ_t · A_t · ∇log π   ->  exactly the ACE update.
   With M_t = 1 and w_t = 1 (fresh on-policy rollout) this collapses to TPPOTrainer's loss, so existing behaviour
   is the η = 0, on-policy corner of this trainer.


/* =====================================================================================================
   PART 6 : OffTPPOTrainer<AC>
   =====================================================================================================
   PART 4 turned into code, built for an RL_Replay that is a large ring (e.g. RL_Replay(1 << 20, obs.total))
   instead of one rollout. Each step is reused across many updates, which is where the sample efficiency comes from.

   Data flow per update()
     ring (host)    : {start, T, reset, bootstrap, carry} per live trajectory. Allocates contiguous space in rep, evicts FIFO.
     sample         : every trajectory committed since the last update (fresh) + uniform older ones, n_traj total
     snapshot       : forward-only pass of the training graph per sampled trajectory -> log π_old, V_now, f_now
     targets kernel : ONE THREAD PER TRAJECTORY. Forward in time: ρ, w, interest, emphasis M (trace or direct), f target.
                      Backward in time: off-policy GAE advantage + V-trace value target. Per-trajectory partial sums.
     host reduce    : n_traj x PARTIALS floats only (never the whole buffer): adv mean/std, mean M, E[G²], ESS
     fold kernel    : A_t <- normalised(A_t) · (M_t / mean M) · w_t ;  G_t <- G_t / ret_scale
     loop           : TPPOTrainer::loop over the sampled trajectories (gather, fwd, bwd, gate, Adam)

   Per-step device memory owned by the trainer: 6 floats x rep.total (24 MB at 1M steps). rep.advantages and
   rep.returns are reused. Nothing scales with rep.total on the host except the trajectory index.

   Advantage / target recursions (ρ_t = π_old/μ at the snapshot, c_t = λ·min(ρ_t, ρ̄), g_t = γ(1 − done_t)):
     δ_t   = r̃_t + g_t V_{t+1} − V_t,                   r̃_t = r_t − τ log π_old(a_t|s_t)
     Â_t   = δ_t + g_t c_{t+1} Â_{t+1}                    policy advantage. a_t itself is corrected by w_t outside
     vs_t  = V_t + min(ρ_t,ρ̄) δ_t + g_t c_t (vs_{t+1} − V_{t+1})       V-trace critic target
   Fresh on-policy data (ρ = 1) gives Â = GAE(λ) and vs = GAE + V, so it reproduces TPPOTrainer::returns.

   AC contract: TPPOTrainer's  std::tuple<graph,graph,graph> train(states) -> {h0, probs, v}  and  policy_head().
   For Emphasis::DIRECT, the model also needs   graph emphasis(const graph& h0)   ->  f_φ(s) > 0, [B x T x 1], e.g.
       RTLinear E{emb_dim, 1, "f(s)"};
       graph emphasis(const graph& h){ return RTGraphOperations::Exp(RTGraphOperations::Clamp(E.forward(h), -8.f, 8.f)); }
   The f loss flows back into the shared trunk like any auxiliary head. Keep c_f small.

   Caller side (replaces bufSteps / epStart bookkeeping in snakelstm.cu):
       OffTPPOTrainer<Actor_Critic> PPO(agent, replay, false, MAX_CACHE_LEN, OffTPPOTrainer<Actor_Critic>::Emphasis::DIRECT);
       int t0 = PPO.ring.begin(true);                         // on env reset
       ...   int t = PPO.ring.write_index();                  // write state/action/reward/log μ/value/done into rep at t
             PPO.ring.step();
             if (done || PPO.ring.full()) { PPO.ring.commit(done, V(s_next)); if (!done) PPO.ring.begin(false); }
       every ROLLOUT env steps:  PPO.update(train_state, N_TRAJ_PER_UPDATE);
   log μ = log π_θ(a|s) of whoever acted. Old checkpoints, scripted or random snakes, and human play all mix in the
   same ring.
*/


template<class T, class = void> struct has_emphasis_head : std::false_type {};
template<class T> struct has_emphasis_head<T, std::void_t<decltype(std::declval<T&>().emphasis(std::declval<const graph&>()))>> : std::true_type {};

namespace OFFACE
{
constexpr int RESET    = 1;   // TrajPlan::flags bit: segment begins at an env reset
constexpr int PARTIALS = 7;   // Σ A, Σ A², Σ M, Σ vs², steps, Σ (M·w), Σ (M·w)²

struct TrajPlan { int start, T, flags, prev; float bootstrap, carry; };

struct AceParams
{
    float gamma, lam, tau, eta, rho_bar, rho_bar_F, v_scale;
    bool uniform, direct;
};

// TPPO's gather_trajectory reads log π from REPLAY::LOGPROB, which here holds log μ, so the snapshot is gathered instead
static __global__ void gather_kernel(const float* __restrict__ rep_state, const float* __restrict__ rep_traj,
const float* __restrict__ logp_old, const float* __restrict__ adv, const float* __restrict__ ret, const float* __restrict__ ftgt,
const int start, const int T, const int state_total, float* __restrict__ out_states, float* __restrict__ out_actions,
float* __restrict__ out_logp_old, float* __restrict__ out_adv, float* __restrict__ out_ret, float* __restrict__ out_ftgt)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)T * state_total) return;
    const int feat = idx % state_total;
    const int k    = idx / state_total;
    const long long t = start + k;
    out_states[(long long)k * state_total + feat] = rep_state[t * state_total + feat];
    if (feat == 0)
    {
        out_actions[k]  = rep_traj[t * 5 + REPLAY::ACTION];
        out_logp_old[k] = logp_old[t];
        out_adv[k]      = adv[t];
        out_ret[k]      = ret[t];
        if (out_ftgt) out_ftgt[k] = ftgt[t];
    }
}

static __global__ void scatter_snapshot_kernel(const float* __restrict__ log_pa, const float* __restrict__ v, const float* __restrict__ f,
const int start, const int T, float* __restrict__ logp_old, float* __restrict__ v_now, float* __restrict__ f_now)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= T) return;
    logp_old[start + k] = log_pa[k];
    v_now[start + k]    = v[k];
    if (f) f_now[start + k] = f[k];
}

// One thread per trajectory: emphasis runs forward in time, the advantage and V-trace run backward
static __global__ void targets_kernel(const TrajPlan* __restrict__ plans, const int first, const int n, const float* __restrict__ traj,
const float* __restrict__ logp_old, const float* __restrict__ v_now, const float* __restrict__ f_now, const AceParams P,
float* __restrict__ adv, float* __restrict__ ret, float* __restrict__ M, float* __restrict__ w, float* __restrict__ ftgt,
float* __restrict__ carry_out, float* __restrict__ partials)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int i        = first + idx;
    const TrajPlan p   = plans[i];
    const bool reset   = p.flags & RESET;
    const float carry  = p.prev >= 0 ? carry_out[p.prev] : p.carry;

    // ---- forward: M_t = (1-η) i_t + η · (F_t | f_φ(S_t)) ----
    float F = 0.f, rho_prev = 0.f, g_prev = 0.f, sM = 0.f, sW = 0.f, sW2 = 0.f;
    for (int k = 0; k < p.T; ++k)
    {
        const long long t = p.start + k;
        const float rho = expf(logp_old[t] - traj[t * 5 + REPLAY::LOGPROB]);
        const float g   = P.gamma * (1.f - traj[t * 5 + REPLAY::DONE]);
        const float it  = P.uniform ? 1.f : ((k == 0 && reset) ? 1.f : 0.f);
        const float back = g_prev * fminf(rho_prev, P.rho_bar_F); // γ_t ρ_{t-1}, truncated
        F = (k == 0) ? (reset ? it : carry + it) : back * F + it;
        float e = F;
        if (P.direct)
        {
            e = f_now[t];
            // k == 0 mid-episode: predecessor not in this segment, target = prediction -> zero gradient
            ftgt[t] = (k == 0) ? (reset ? it : f_now[t]) : it + back * f_now[t - 1];
        }
        const float m  = (1.f - P.eta) * it + P.eta * e;
        const float wt = fminf(rho, P.rho_bar);
        M[t] = m; w[t] = wt;
        sM += m; sW += m * wt; sW2 += m * wt * m * wt;
        rho_prev = rho; g_prev = g;
    }
    carry_out[i] = g_prev * fminf(rho_prev, P.rho_bar_F) * F; // seeds F of the continuation segment (TRACE)

    // ---- backward: off-policy GAE advantage and V-trace target ----
    float acc_a = 0.f, acc_v = 0.f, c_next = 0.f, V_next = p.bootstrap * P.v_scale, sA = 0.f, sA2 = 0.f, sV2 = 0.f;
    for (int k = p.T - 1; k >= 0; --k)
    {
        const long long t = p.start + k;
        const float rho = expf(logp_old[t] - traj[t * 5 + REPLAY::LOGPROB]);
        const float g   = P.gamma * (1.f - traj[t * 5 + REPLAY::DONE]);
        const float r   = traj[t * 5 + REPLAY::REWARD] - P.tau * logp_old[t];
        const float V   = v_now[t] * P.v_scale;
        const float delta = r + g * V_next - V;
        const float c     = P.lam * fminf(rho, P.rho_bar);
        acc_a = delta + g * c_next * acc_a;
        acc_v = fminf(rho, P.rho_bar) * delta + g * c * acc_v;
        adv[t] = acc_a;
        ret[t] = V + acc_v;
        sA += acc_a; sA2 += acc_a * acc_a; sV2 += (V + acc_v) * (V + acc_v);
        c_next = c; V_next = V;
    }
    float* out = partials + (long long)i * PARTIALS;
    out[0] = sA; out[1] = sA2; out[2] = sM; out[3] = sV2; out[4] = (float)p.T; out[5] = sW; out[6] = sW2;
}

// One block per trajectory: A <- norm(A) · M/mean(M) · w,  G <- G / ret_scale
static __global__ void fold_kernel(const TrajPlan* __restrict__ plans, const float* __restrict__ M, const float* __restrict__ w,
float* __restrict__ adv, float* __restrict__ ret, const float mean, const float inv_std, const float inv_meanM, const float inv_ret_scale)
{
    const TrajPlan p = plans[blockIdx.x];
    for (int k = threadIdx.x; k < p.T; k += blockDim.x)
    {
        const long long t = p.start + k;
        adv[t] = (adv[t] - mean) * inv_std * M[t] * inv_meanM * w[t];
        ret[t] *= inv_ret_scale;
    }
}
}

// Host index over RL_Replay as a ring of contiguous trajectories. FIFO in ring position, so eviction only pops the front.
struct TrajectoryRing
{
    struct Record { int start, T; bool reset; float bootstrap, carry_in, carry_out; long long id, prev, next; };
    int capacity, max_len, head = 0;
    std::deque<Record> live;
    long long next_id = 0, parent = -1;
    int open_start = -1, open_len = 0; bool open_reset = true;

    TrajectoryRing(const int capacity_, const int max_len_) : capacity(capacity_), max_len(max_len_)
    {
        if (max_len > capacity) { printf("TrajectoryRing: max_len %d > capacity %d\n", max_len, capacity); std::exit(1); }
    }

    Record* find(const long long id)
    {
        if (id < 0 || live.empty() || id < live.front().id || id > live.back().id) return nullptr;
        return &live[id - live.front().id];
    }

    // Reserve max_len contiguous steps at head; everything overlapping them is evicted
    int begin(const bool reset)
    {
        if (open_start >= 0) { printf("TrajectoryRing: begin() with an open trajectory, commit() first\n"); std::exit(1); }
        if (head + max_len > capacity)
        {
            // records past the wrap point are the oldest lap; drop them so the deque stays in position order
            while (!live.empty() && live.front().start >= head) live.pop_front();
            head = 0;
        }
        const int lo = head, hi = head + max_len;
        while (!live.empty() && live.front().start < hi && live.front().start + live.front().T > lo) live.pop_front();
        if (reset) parent = -1;
        open_start = head; open_len = 0; open_reset = reset;
        return open_start;
    }

    void check_open(const str& who) const
    {
        if (open_start >= 0 && !full()) return;
        printf("TrajectoryRing: %s with %s\n", who.c_str(), open_start < 0 ? "no open trajectory" : "a full trajectory, commit() first");
        std::exit(1);
    }

    int  write_index() const { check_open("write_index()"); return open_start + open_len; }
    bool full()        const { return open_len >= max_len; }
    void step()              { check_open("step()"); ++open_len; }

    // bootstrap = V(s_T) in value-head units at collection time, ignored when done
    void commit(const bool done, const float bootstrap)
    {
        if (open_start < 0) return;
        if (open_len > 0)
        {
            const long long id = next_id++;
            Record* par = find(parent);
            if (par) par->next = id;
            live.push_back({open_start, open_len, open_reset, done ? 0.f : bootstrap, par ? par->carry_out : -1.f, -1.f, id, parent, -1});
            parent = done ? -1 : id;
            head = open_start + open_len;
        }
        open_start = -1; open_len = 0;
    }

    long long steps() const { long long s = 0; for (const auto& r : live) s += r.T; return s; }
};

template<class AC>
struct OffTPPOTrainer : TrajectoryTrainer<AC>, ReturnScale
{
    using Base = TrajectoryTrainer<AC>;
    using typename Base::Graphs;
    using typename Base::Trajectories;
    using Base::ac; using Base::rep; using Base::go; using Base::G; using Base::rng;
    enum class Emphasis { TRACE, DIRECT };
    enum class Interest { UNIFORM, EPISODIC };

    TrajectoryRing ring;
    Emphasis emphasis_mode;
    float c1;
    graph ftarget_g;

    // ACE
    Interest interest  = Interest::EPISODIC;
    float eta          = 0.1f;   // 0 = PPO weighting, 1 = full emphatic gradient
    float tau          = 0.01f;  // entropy in the reward (Theorem 8)
    float rho_bar      = 1.0f;   // truncation of w_t and of the V-trace / advantage traces
    float rho_bar_F    = 2.0f;   // truncation of ρ inside the emphasis recursion
    float c_f          = 0.1f;   // weight of the f_φ regression (DIRECT)
    float fresh_frac   = 1.0f;   // fraction of each update reserved for trajectories committed since the last update

    // diagnostics from the last update
    float mean_M = 0.f, ess = 0.f, f_loss = 0.f; int last_steps = 0;

    // per-step buffers [rep.total], indexed by replay position
    float *d_logp_old = nullptr, *d_v_now = nullptr, *d_f_now = nullptr, *d_M = nullptr, *d_w = nullptr, *d_ftgt = nullptr;
    // per-update buffers [plan_cap]
    OFFACE::TrajPlan* d_plans = nullptr; float *d_carry = nullptr, *d_partials = nullptr; int plan_cap = 0;
    long long fresh_from = 0;

    OffTPPOTrainer(AC& ac_, RL_Replay& replay, const bool curve_check, const int max_traj_len, const Emphasis mode = Emphasis::DIRECT,
    const int ppo_epochs = 4, const float lr = LEARNING_RATE, const float c1_ = 0.5f, const float c2_ = 0.0f, const float clip_eps_ = 0.2f)
    : Base("OffTPPO", ac_, replay, curve_check, max_traj_len, ppo_epochs, lr, c2_, clip_eps_), ring(replay.total, max_traj_len), emphasis_mode(mode), c1(c1_)
    {
        if constexpr (!has_emphasis_head<AC>::value)
        {
            if (mode == Emphasis::DIRECT)
            {
                printf("OffTPPOTrainer: Emphasis::DIRECT needs AC::emphasis(h0), use Emphasis::TRACE or add the head\n");
                std::exit(1);
            }
        }
        const size_t N = (size_t)rep.total;
        SafeCudaMalloc("log π_old(a|s)", d_logp_old, N);
        SafeCudaMalloc("V_now(s)",       d_v_now,    N);
        SafeCudaMalloc("f_now(s)",       d_f_now,    N);
        SafeCudaMalloc("M_t",            d_M,        N);
        SafeCudaMalloc("w_t",            d_w,        N);
        SafeCudaMalloc("f target",       d_ftgt,     N);
        float* zeroed[] = {d_logp_old, d_v_now, d_f_now, d_M, d_w, d_ftgt, rep.advantages, rep.returns};
        for (float* p : zeroed) cudaMemset(p, 0, N * sizeof(float));
    };

    ~OffTPPOTrainer()
    {
        cudaFree(d_logp_old); cudaFree(d_v_now); cudaFree(d_f_now); cudaFree(d_M); cudaFree(d_w); cudaFree(d_ftgt);
        cudaFree(d_plans); cudaFree(d_carry); cudaFree(d_partials);
    };

    bool direct() const { return emphasis_mode == Emphasis::DIRECT; }

    void reserve_plans(const int n)
    {
        if (n <= plan_cap) return;
        cudaFree(d_plans); cudaFree(d_carry); cudaFree(d_partials);
        plan_cap = std::max(n, 2 * plan_cap);
        SafeCudaMalloc("ACE plans",    d_plans,    (size_t)plan_cap);
        SafeCudaMalloc("ACE carry",    d_carry,    (size_t)plan_cap);
        SafeCudaMalloc("ACE partials", d_partials, (size_t)plan_cap * OFFACE::PARTIALS);
    };

    // Every fresh trajectory (up to fresh_frac · n) plus uniform older ones, without replacement
    std::vector<long long> sample(const int n_traj)
    {
        std::vector<long long> fresh, old;
        for (const auto& r : ring.live) (r.id >= fresh_from ? fresh : old).push_back(r.id);
        const int n_fresh = std::min((int)fresh.size(), (int)(fresh_frac * n_traj));
        std::shuffle(fresh.begin(), fresh.end(), rng);
        std::vector<long long> out(fresh.begin(), fresh.begin() + n_fresh);
        const int n_old = std::min((int)old.size(), n_traj - n_fresh);
        for (int i = 0; i < n_old; ++i) // partial Fisher-Yates
        {
            std::uniform_int_distribution<int> pick(i, (int)old.size() - 1);
            std::swap(old[i], old[pick(rng)]);
            out.push_back(old[i]);
        }
        return out;
    };

    std::pair<std::vector<OFFACE::TrajPlan>, std::vector<int>> plan(std::vector<long long>& ids)
    {
        std::sort(ids.begin(), ids.end());
        std::unordered_map<long long, int> depth, slot;
        for (const long long id : ids)
        {
            const auto prev = depth.find(ring.find(id)->prev);
            depth[id] = prev == depth.end() ? 0 : prev->second + 1;
        }
        std::stable_sort(ids.begin(), ids.end(), [&](const long long a, const long long b){return depth[a] < depth[b];});

        const float unknown = interest == Interest::UNIFORM ? 0.f : 1.f;
        std::vector<OFFACE::TrajPlan> plans; std::vector<int> levels;
        for (const long long id : ids)
        {
            const auto* r   = ring.find(id);
            const auto prev = slot.find(r->prev);
            if (depth[id] == (int)levels.size()) levels.push_back((int)plans.size());
            slot[id] = (int)plans.size();
            plans.push_back({r->start, r->T, r->reset ? OFFACE::RESET : 0, prev == slot.end() ? -1 : prev->second, r->bootstrap,
                             r->carry_in >= 0.f ? r->carry_in : unknown});
        }
        return {plans, levels};
    };

    Graphs loss() override
    {
        Graphs g;
        auto [h0, probs, v_pred] = ac.train(this->states_g);
        g.h0 = h0; g.probs = probs; g.v_pred = v_pred;
        this->token_objective(g);
        g.vf = RTGraphOperations::MeanSquaredError(v_pred, this->returns_g, false); g.vf->op_name = "V-trace MSE";
        auto L_vf = RTGraphOperations::Scale(g.vf, c1); L_vf->op_name = "Value Function Loss";
        auto total = RTGraphOperations::Add(g.clip, L_vf);
        if constexpr (has_emphasis_head<AC>::value) if (direct())
        {
            const std::vector<int> f_dims = {1, 1, (int)this->max_buff, 1};
            ftarget_g = GraphOperations::Make("f target", f_dims, true);
            g.f_pred = ac.emphasis(h0); g.f_pred->op_name = "f_φ(s)";
            g.fl = RTGraphOperations::MeanSquaredError(g.f_pred, ftarget_g, false); g.fl->op_name = "Emphasis TD MSE";
            total = RTGraphOperations::Add(total, RTGraphOperations::Scale(g.fl, c_f));
        }
        g.last = this->finish(g, total);
        return g;
    };

    void gather(const int start, const int T) override
    {
        const auto &s = this->states_g, &a = this->actions_g, &lp = this->log_probs_old_g, &ad = this->advantages_g, &rt = this->returns_g;
        for (const auto& X : {s, a, lp, ad, rt}) resize_rows(X, T);
        if (ftarget_g) resize_rows(ftarget_g, T);
        const int tpb = THREADSPERBLOCK;
        const long long work = (long long)T * rep.state_total;
        OFFACE::gather_kernel<<<(int)((work + tpb - 1) / tpb), tpb>>>(rep.state, rep.traj, d_logp_old, rep.advantages, rep.returns, d_ftgt,
            start, T, rep.state_total, s->output, a->output, lp->output, ad->output, rt->output, ftarget_g ? ftarget_g->output : nullptr);
        CheckError("OffTPPO gather");
    };

    // (1) forward-only pass under the current θ: log π_old, V_now, f_now for every sampled step
    void snapshot(const std::vector<OFFACE::TrajPlan>& plans)
    {
        const int tpb = THREADSPERBLOCK;
        for (const auto& p : plans)
        {
            gather(p.start, p.T);   // lp/ad/rt/ft hold stale values, only the loss reads them
            go.forward(nullptr, false, false, false, this->debug_nan);
            OFFACE::scatter_snapshot_kernel<<<(p.T + tpb - 1) / tpb, tpb>>>(G.log_pa->output, G.v_pred->output,
                G.f_pred ? G.f_pred->output : nullptr, p.start, p.T, d_logp_old, d_v_now, d_f_now);
            CheckError("OffTPPO snapshot");
        }
    };

    // (2)+(3) emphasis, advantages, targets, then normalise and fold the weights into rep.advantages
    void targets(const std::vector<OFFACE::TrajPlan>& plans, const std::vector<int>& levels, const std::vector<long long>& ids, const float gamma, const float lam)
    {
        const int n = (int)plans.size(), tpb = THREADSPERBLOCK;
        cudaMemcpy(d_plans, plans.data(), n * sizeof(OFFACE::TrajPlan), cudaMemcpyHostToDevice);
        const OFFACE::AceParams P{gamma, lam, tau, eta, rho_bar, rho_bar_F, normalize_value ? ret_scale : 1.f,
                                  interest == Interest::UNIFORM, direct()};
        for (size_t l = 0; l < levels.size(); ++l)
        {
            const int lo = levels[l], count = (l + 1 < levels.size() ? levels[l + 1] : n) - lo;
            OFFACE::targets_kernel<<<(count + tpb - 1) / tpb, tpb>>>(d_plans, lo, count, rep.traj, d_logp_old, d_v_now, d_f_now, P,
                rep.advantages, rep.returns, d_M, d_w, d_ftgt, d_carry, d_partials);
        }
        CheckError("OffTPPO targets");

        std::vector<float> part((size_t)n * OFFACE::PARTIALS);
        cudaMemcpy(part.data(), d_partials, part.size() * sizeof(float), cudaMemcpyDeviceToHost);
        double s[OFFACE::PARTIALS] = {};
        for (int i = 0; i < n; ++i) for (int c = 0; c < OFFACE::PARTIALS; ++c) s[c] += part[(size_t)i * OFFACE::PARTIALS + c];
        const double N    = std::max(s[4], 1.0);
        const double mean = s[0] / N;
        mean_M     = (float)(s[2] / N);
        ess        = s[6] > 0.0 ? (float)(s[5] * s[5] / s[6] / N) : 0.f; // 1 = uniform weights, → 0 = a few steps dominate
        last_steps = (int)N;

        const float factor = update_scale(s[3] / N);
        rescale_head(ac, factor);
        for (auto& r : ring.live) r.bootstrap *= factor;
        OFFACE::fold_kernel<<<n, tpb>>>(d_plans, d_M, d_w, rep.advantages, rep.returns, (float)mean,
            (float)inverse_std(mean, s[1] / N - mean * mean), 1.f / std::max(mean_M, 1e-8f), normalize_value ? 1.f / ret_scale : 1.f);
        CheckError("OffTPPO fold");

        if (direct()) return;
        std::vector<float> carry(n);
        cudaMemcpy(carry.data(), d_carry, n * sizeof(float), cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i)
        {
            auto* r = ring.find(ids[i]);
            r->carry_out = carry[i];
            if (auto* next = ring.find(r->next)) next->carry_in = carry[i];
        }
    };

    // states: [1 x 1 x max_len x state_total] input node, as for TPPOTrainer
    void update(const graph& states, const int n_traj, const float gamma = 0.99f, const float lam = 0.95f)
    {
        auto ids = sample(n_traj);
        if (ids.empty()) return;
        const auto [plans, levels] = plan(ids);
        Trajectories trajectories;
        for (const auto& p : plans) trajectories.push_back({p.start, p.T});
        reserve_plans((int)plans.size());
        this->build(states);
        snapshot(plans);
        targets(plans, levels, ids, gamma, lam);
        this->loop(trajectories);

        ac.v_loss = ReadValueAt(G.vf);
        f_loss    = G.fl ? ReadValueAt(G.fl) : 0.f;
        if (this->verbose)
            printf("OffTPPO: %zu traj / %d steps (ring %lld) | mean M %.3f | ESS %.3f | f loss %.3e\n",
                   plans.size(), last_steps, ring.steps(), mean_M, ess, f_loss);
        fresh_from = ring.next_id;
    };
};

/* Known limits of this design
   - bootstrap at a cut (rollout boundary, max_len split) is V from collection time, so it goes stale for old data.
     Could be refreshed from f_now/v_now of the continuation's first step when that segment is also sampled.
   - snapshot() re-runs the full loss graph forward. A policy+value-only graph would be ~same cost for this model.
   - ESS in the verbose print is the early warning: if it falls toward 0, lower eta or rho_bar_F, or raise fresh_frac.
*/
