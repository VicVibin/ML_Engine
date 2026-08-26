#pragma once
#include "rtengine.h"
#include <numeric>

namespace REPLAY {constexpr int ACTION=0; constexpr int REWARD=1; constexpr int LOGPROB=2; constexpr int VALUE=3; constexpr int DONE=4;};

struct RL_Replay{  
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
    ~RL_Replay();
};

template<class AC>
struct PPOTrainer 
{
    AC &ac;
    RL_Replay &rep;
    float clip_eps, c1, c2, lr;
    int   epochs, batch;

    std::mt19937 rng{std::random_device{}()};

    PPOTrainer(AC& ac, RL_Replay& replay, const int ppo_epochs = 4, const int mini_batch = 64, const float learning_rate = LEARNING_RATE,
    const float c1_ = 0.5f, const float c2_ = 0.01f, const float clip_eps_ = 0.2f) : ac(ac), rep(replay), batch(mini_batch),
    epochs(ppo_epochs), c1(c1_), c2(c2_), clip_eps(clip_eps_), lr(learning_rate) {};
            
    graph PPO_loss(const graph& states, const graph& actions, const graph& log_prob, const graph& advantages, const graph& returns)
    {
        auto [probs, v_pred] = ac.build_train(states); // [B x 4], [B x 1] 
        auto log_probs_new = GraphOperations::Log(probs);  log_probs_new->op_name = "New Log Probabilities"; // [B x A]
        auto log_pa_new    = GraphOperations::GatherAction(log_probs_new, actions); log_pa_new->op_name = "New Log Action Probability"; // [B x 1]
        auto log_ratio = GraphOperations::Subtract(log_pa_new, log_prob); log_ratio->op_name = "Log Ratio"; // [B x 1]
        auto ratio     = GraphOperations::Exp(log_ratio); ratio->op_name = "Ratio"; //[B x 1]
        auto obj1   = GraphOperations::Multiply(ratio, advantages); obj1->op_name = "Objective 1"; // [B x 1]
        auto obj2   = GraphOperations::Multiply(GraphOperations::Clamp(ratio, 1.0f - clip_eps, 1.0f + clip_eps), advantages); obj2->op_name = "Objective 2"; //[B x 1]
        auto L_clip = GraphOperations::Scale(GraphOperations::BATCHMEAN(GraphOperations::Min(obj1, obj2)), -1.0f); L_clip->op_name = "Policy Loss Function"; //[1 x 1]
        auto L_vf   = GraphOperations::Scale(GraphOperations::MeanSquaredError(v_pred, returns, false), c1); L_vf->op_name = "Value Function Loss"; //[1x1]
        auto L_ent  = GraphOperations::Scale(GraphOperations::BATCHMEAN(GraphOperations::Entropy(probs)), -c2); L_ent->op_name = "Entropy Loss";
        auto Last   = GraphOperations::Add(GraphOperations::Add(L_clip, L_vf), L_ent, true); Last->op_name = "Final PPO Loss";
        return Last;
    };

    void PPO_loop(const graph &states_g, const graph &actions_g, const graph &log_probs_old_g, const graph& advantages_g, const graph& returns_g)
    {
        GraphOperations go;
        const int total = rep.total; 
        const int tpb   = THREADSPERBLOCK;
        int* d_idx;
        SafeCudaMalloc("epoch_idx", d_idx, total);
        std::vector<int> h_idx(total);
        std::iota(h_idx.begin(), h_idx.end(), 0);
        auto loss            = PPO_loss(states_g, actions_g, log_probs_old_g, advantages_g, returns_g);
        go.nodes             = topological_sort(loss);
        int tot = go.nodes.size();
        for (int epoch = 0; epoch < epochs; ++epoch)
        {
        std::shuffle(h_idx.begin(), h_idx.end(), rng);
        cudaMemcpy(d_idx, h_idx.data(), total * sizeof(int), cudaMemcpyHostToDevice);
        for (int start = 0; start < total; start += batch)
        {
            if ((total - start) < batch) continue;  

            const int bpg = (rep.state_total * batch + tpb - 1) / tpb;
            static_assign_values<<<bpg, tpb>>>(rep.traj,rep.advantages,rep.returns,rep.state,d_idx,actions_g->output,
            log_probs_old_g->output,advantages_g->output,returns_g->output,states_g->output,batch,rep.state_total,start);
            CheckError("Static Assign Values");
            go.zero_grad();
            go.forward();
            go.backward();
            go.ParameterUpdate(nullptr, false, lr);
            CheckError("PPO Loop");

        }}
        cudaMemcpy(&ac.pi_loss, go.nodes.end()[-1]->inputs[0]->inputs[0]->output, sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&ac.v_loss , go.nodes.end()[-1]->inputs[0]->inputs[1]->inputs[0]->output, sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&ac.entropy, go.nodes.end()[-1]->inputs[1]->inputs[0]->output, sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_idx);

        go.clear_graph();
    };

    void update(const graph&states_g, const float next_val = 0.0f, const float gamma = 0.99f, const float lam =0.95f)
    {
        /*
            @brief:
            Before update is called Replay Buffer generated from past experiences..
            Requires States and Batch trajectory to be filled before call makes sense
        */

        returns(gamma, lam, next_val);

        auto actions_g       = GraphOperations::Make("Actions", {batch, 1, 1, 1}, true); // Argmax of (Model.Q)
        auto log_probs_old_g = GraphOperations::like(actions_g, "π_old(a|s)");
        auto advantages_g    = GraphOperations::like(actions_g, "A_t");
        auto returns_g       = GraphOperations::like(actions_g, "G_t");

        states_g->forward = [=](){};
        actions_g->forward = [=](){};
        actions_g->backward = [=](){};
        actions_g->free = [=](){actions_g->clear();};

        PPO_loop(states_g, actions_g,log_probs_old_g, advantages_g, returns_g);
    };
    
    void returns(const float gamma, const float lam, const float next_val = 0.0f) 
    {
        int N = rep.total;
        std::vector<float> traj(N * 5);
        cudaMemcpy(traj.data(), rep.traj, N * 5 * sizeof(float), cudaMemcpyDeviceToHost);
        std::vector<float> advantages(N), returns(N);

        float gae        = 0.f;
        float next_value = next_val;
        for (int t = N - 1; t >= 0; --t)
        {
            int   a_off   = t * 5;
            float reward  = traj[a_off + REPLAY::REWARD];
            float value   = traj[a_off + REPLAY::VALUE];
            float done    = traj[a_off + REPLAY::DONE];

            float mask    = 1.f - done;                          
            float delta   = reward + gamma * next_value * mask - value; 
            gae           = delta  + gamma * lam * mask * gae;
            advantages[t] = gae;
            returns[t]    = gae + value; 
            next_value    = value;
        }

        float mean = 0.f;
        for (const float &a : advantages) mean += a;
        mean /= (float)N;

        float var = 0.f;
        for (const float &a : advantages) var += (a - mean) * (a - mean);
        var /= (float)N;

        float inv_std = 1.f / sqrtf(var + 1e-27f);
        for (float &a : advantages) a = (a - mean) * inv_std;

        cudaMemcpy(rep.advantages, advantages.data(), N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(rep.returns,    returns.data(),    N * sizeof(float), cudaMemcpyHostToDevice);
    };
};

template<class DQN>
struct DQNTrainer
{
    DQN &Q; RL_Replay &rep;
    std::mt19937 rng{std::random_device{}()};
    int batch, epochs;
    DQNTrainer(DQN& Q_on, RL_Replay& replay, const int b, const int e): Q(Q_on), rep(replay),
    batch(b), epochs(e) {}
    
    void update(const graph& state, float* target, float* target_indices)
    {
        GraphOperations go;
        auto logits = Q.build_train(state);
        auto loss = GraphOperations::MeanSquaredError(logits, target, target_indices, true);
        const int total = rep.total; 
        const int tpb   = THREADSPERBLOCK;

        int* d_idx;
        SafeCudaMalloc("epoch_idx", d_idx, total);
        std::vector<int> h_idx(total);
        std::iota(h_idx.begin(), h_idx.end(), 0);
        int tot = go.nodes.size();
        for (int epoch = 0; epoch < epochs; ++epoch)
        {
        std::shuffle(h_idx.begin(), h_idx.end(), rng);
        cudaMemcpy(d_idx, h_idx.data(), total * sizeof(int), cudaMemcpyHostToDevice);
        
        for (int start = 0; start < total; start += batch)
        {
            if ((total - start) < batch) continue;  
            const int bpg = (rep.state_total * batch + tpb - 1) / tpb;
            dqn_assign_values<<<bpg,tpb>>>(rep.state, rep.traj, state->output,
                target, target_indices,d_idx,rep.state_total,batch,start);
            CheckError("dqn_assign_values");
            go.zero_grad(loss);
            go.forward();
            go.backward();
            go.ParameterUpdate(loss, false, 1e-3f);
        }}
        
        cudaMemcpy(&Q.pi_loss,loss->output,sizeof(float),cudaMemcpyDeviceToHost);
        cudaFree(d_idx);
        go.clear_graph(loss);
    };
    
};

template<class AC>
struct TPPOTrainer 
{
    AC &ac; RL_Replay &rep;
    float clip_eps, c1, c2, learning; int epochs, batch, max_buff;
    
    std::mt19937 rng{std::random_device{}()};
    TPPOTrainer(AC& ac, RL_Replay& replay, const int buff, const int ppo_epochs = 4, const float lr = LEARNING_RATE, const float c1_ = 0.5f, const float c2_ = 0.01f, const float clip_eps_ = 0.2f)
    : ac(ac), learning(lr), rep(replay), epochs(ppo_epochs), max_buff(buff), c1(c1_), c2(c2_), clip_eps(clip_eps_){ };
   
    graph loss(const graph& states, const graph& actions, const graph& log_prob, const graph& advantages, const graph& returns)
    {
        auto [probs, v_pred] = ac.train(states); // [B x T x 4], // [B x T x 1]
        auto log_probs_new = RTGraphOperations::Log(probs);  log_probs_new->op_name = "New Log Probabilities"; // [B x T x A]
        auto log_pa_new    = RTGraphOperations::GatherAction(log_probs_new, actions); log_pa_new->op_name = "New Log Action Probability"; // [B x T x 1]
        auto log_ratio = RTGraphOperations::Subtract(log_pa_new, log_prob); log_ratio->op_name = "Log Ratio"; // [B x T x 1]
        auto ratio     = RTGraphOperations::Exp(log_ratio); ratio->op_name = "Ratio"; //[B x T x 1]
        auto obj1   = RTGraphOperations::Multiply(ratio, advantages); obj1->op_name = "Objective 1"; // [B x T x 1]
        auto obj2   = RTGraphOperations::Multiply(RTGraphOperations::Clamp(ratio, 1.0f - clip_eps, 1.0f + clip_eps), advantages); obj2->op_name = "Objective 2"; //[B x T x 1]
        auto L_clip = RTGraphOperations::Scale(RTGraphOperations::BATCHMEAN(RTGraphOperations::Min(obj1, obj2)), -1.0f); L_clip->op_name = "Policy Loss Function";     //[1 x 1]
        auto L_vf   = RTGraphOperations::Scale(RTGraphOperations::MeanSquaredError(v_pred, returns, false), c1); L_vf->op_name = "Value Function Loss";//[1 x 1]
        auto L_ent  = RTGraphOperations::Scale(RTGraphOperations::BATCHMEAN(RTGraphOperations::Entropy(probs)), -c2); L_ent->op_name = "Entropy Loss"; // [1 x 1]
        auto Last   = RTGraphOperations::Add(RTGraphOperations::Add(L_clip, L_vf), L_ent, true); Last->op_name = "Final PPO Loss";     // [1 x 1]
        return Last;
    };

    void loop(const graph &states_g, const graph &actions_g, const graph &log_probs_old, const graph &advantages_g, const graph &returns_g, const std::vector<std::pair<int,int>> &batch_trajectories)
    {
        GraphOperations go;
        const int n_traj = (int)batch_trajectories.size();
        const int tpb    = THREADSPERBLOCK;
        std::vector<int> traj_idx(n_traj);
        std::iota(traj_idx.begin(), traj_idx.end(), 0);
        std::cout << "Number of trajectories: " << n_traj << "\n";
        auto final = loss(states_g, actions_g, log_probs_old, advantages_g, returns_g); // Built at max capacity
        go.nodes = topological_sort(final);
        
        for (int epoch = 0; epoch < epochs; ++epoch)
        {
            std::shuffle(traj_idx.begin(), traj_idx.end(), rng);
            for (int i = 0; i < n_traj; ++i)
            {
                const auto [start, T] = batch_trajectories[traj_idx[i]];
                states_g->dim[2]      = T;
                actions_g->dim[2]     = T;
                log_probs_old->dim[2] = T;
                advantages_g->dim[2]  = T;
                returns_g->dim[2]     = T;
                const long long total_work = (long long)T * rep.state_total;
                const int bpg = (int)((total_work + tpb - 1) / tpb);
                gather_trajectory<<<bpg, tpb>>>(rep.state, rep.traj, rep.advantages, rep.returns,
                start, T, rep.state_total, states_g->output, actions_g->output,
                log_probs_old->output, advantages_g->output, returns_g->output);
                CheckError("Gather Trajectory");
                go.forward(); // Reshape and forward pass
                go.zero_grad(); // Zero gradients before backward pass
                go.backward();
                go.ParameterUpdate(nullptr, false, learning);
                CheckError("PPO Loop");
            } 
            
            
            
        }

        cudaMemcpy(&ac.pi_loss,  final->inputs[0]->inputs[0]->output,            sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&ac.v_loss,   final->inputs[0]->inputs[1]->inputs[0]->output, sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&ac.entropy,  final->inputs[1]->inputs[0]->output,             sizeof(float), cudaMemcpyDeviceToHost);
        go.clear_graph();
    }

    void update(const graph &states_g, const std::vector<std::pair<int,int>> &batch_trajectories, const float next_val = 0.0f, const float gamma = 0.99f, const float lam = 0.95f)
    {
        returns(gamma, lam, next_val);
        auto actions_g       = std::make_shared<NodeBackProp>("A|S_H", 1, 1, max_buff, 1, 1);
        auto log_probs_old_g = std::make_shared<NodeBackProp>("π_old(a|s)", 1, 1, max_buff, 1, 1);
        auto advantages_g    = std::make_shared<NodeBackProp>("A_t", 1, 1, max_buff, 1, 1);
        auto returns_g       = std::make_shared<NodeBackProp>("G_t", 1, 1, max_buff, 1, 1);
        states_g->dim[2] = max_buff;
        loop(states_g, actions_g, log_probs_old_g, advantages_g, returns_g, batch_trajectories);
        actions_g->clear(); log_probs_old_g->clear(); advantages_g->clear(); returns_g->clear();
    };

    void returns(const float gamma, const float lam, const float next_val = 0.0f)
    {
        int N = rep.total;
        std::vector<float> traj(N * 5);
        cudaMemcpy(traj.data(), rep.traj, N * 5 * sizeof(float), cudaMemcpyDeviceToHost);
        std::vector<float> advantages(N), returns(N);

        float gae        = 0.f;
        float next_value = next_val;
        for (int t = N - 1; t >= 0; --t)
        {
            int   a_off   = t * 5;
            float reward  = traj[a_off + REPLAY::REWARD];
            float value   = traj[a_off + REPLAY::VALUE];
            float done    = traj[a_off + REPLAY::DONE];

            float mask    = 1.f - done;
            float delta   = reward + gamma * next_value * mask - value;
            gae           = delta  + gamma * lam * mask * gae;
            advantages[t] = gae;
            returns[t]    = gae + value;
            next_value    = value;
        }

        float mean = 0.f;
        for (const float &a : advantages) mean += a;
        mean /= (float)N;

        float var = 0.f;
        for (const float &a : advantages) var += (a - mean) * (a - mean);
        var /= (float)N;

        float inv_std = 1.f / sqrtf(var + 1e-27f);
        for (float &a : advantages) a = (a - mean) * inv_std;

        cudaMemcpy(rep.advantages, advantages.data(), N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(rep.returns,    returns.data(),    N * sizeof(float), cudaMemcpyHostToDevice);
    };
};
