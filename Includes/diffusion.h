#pragma once
#include <cmath>
#include <memory>
#include "image_loader.h"
#include "transformer.h"

class VisionAttention 
{
private:
    int channels, patch_size, embed_dim, num_heads;
public:
    FixedFlashAttention attn;
    Linear time_proj;
    VisionAttention(const int channels, const int patch_size, const int embed_dim, const int num_heads, const int t_hidden);
    void save(std::ofstream& f) const;
    void load(std::ifstream& f);
    graph forward(const graph& X_in, const graph& t_emb = nullptr);

};

class ResidualBlock
{
public:
    Convolute2D conv1, conv2;
    std::unique_ptr<Convolute2D> skipconv;
    Linear time_mlp;
    int in, out, hidden, stride;

    ResidualBlock(const int in_channels, const int out_channels, const int t_hidden, const int stride=1); 
    void save(std::ofstream& f) const ;
    void load(std::ifstream& f);
    void old_save(std::ofstream& f) const ;
    void old_load(std::ifstream& f);
    graph forward(const graph& x, const graph & t_emb);
};

class U_NET
{
public:
    int t_embed_dim, t_hidden;
    ResidualBlock enc1, enc2, enc3, enc4, dec1, dec2, dec3;
    VisionAttention b0, b1;
    Convolute2D out;
    Convolute2DT up1, up2, up3;
    TimeMLPBlock time_mlp;
    
    U_NET(const int in_channels=3,const int out_channels=3, const int init_depth=64,const int t_node=32, const int attn_patch_size=8, const int attn_embed_dim=128, const int attn_num_heads=8);
    void save(const str& filename) const;
    void load(const str& filename);
    graph build(const graph& input, const graph& t);
};

template<typename NET>
class DiffusionTrainer
{
public:
    GraphOperations& go;
    NET& model;
    ImageLoader& loader;
    std::random_device rd;
    std::mt19937 gen;
    std::uniform_int_distribution<int> dist;
    const int T;
    float lr;

    DiffusionTrainer(GraphOperations& go_ref, NET& model_ref, ImageLoader& loading, const int T, const float lr_ = LEARNING_RATE): 
    go(go_ref), model(model_ref), loader(loading), gen(rd()), dist(1, std::max(1, T)), T(T), lr(lr_)
    {
        if (T < 1)
        {
            printf("DiffusionTrainer: T must be >= 1 (received %i)\n", T);
            std::exit(1);
        }
    }
    
    void train(const int epochs, const int show_every = 100, const bool save = false, const int save_every = 1000, const str& save_path = "",
    const bool show_all = false)
    {   
        if (epochs < 0)
        {
            printf("DiffusionTrainer::train: epochs must be >= 0\n");
            std::exit(1);
        }
        if (save && save_path.empty())
        {
            printf("DiffusionTrainer::train: save enabled with empty save_path\n");
            std::exit(1);
        }
        auto every = [](const int step, const int n){ return n > 0 && step % n == 0; };
        auto base = loader.raw_random();
        const int batch = base->dim[0];
        std::cout << "Building Training Graph for Diffusion Model \n";
        auto t = GraphOperations::Make("t", {batch,1,1,1});
        auto input = GraphOperations::Make("Input", {base->dim[0], base->dim[1], base->dim[2], base->dim[3]});
        auto target = GraphOperations::Make("Target", {base->dim[0], base->dim[1], base->dim[2], base->dim[3]});
        auto prediction = model.build(input, t);
        auto loss = GraphOperations::MeanSquaredError(prediction, target, true);
        go.nodes = topological_sort(loss);
        std::vector<float> t_host(batch);
        for(int epoch = 0; epoch < epochs; ++epoch)
        {
            const bool show = every(epoch, show_every);
            const bool save_now = save && (every(epoch + 1, save_every) || epoch + 1 == epochs);
            if (base->forward) base->forward();
            for(int i = 0; i < batch; ++i) t_host[i] = (float)dist(gen);
            CheckCuda(cudaMemcpy(t->output, t_host.data(), (size_t)batch * sizeof(float), cudaMemcpyHostToDevice), "DiffusionTrainer t upload");
            const uint64_t seed = ((uint64_t)gen() << 32) | (uint64_t)gen();
            prepare(base, input, target, t, T, seed);
            go.zero_grad();
            go.forward(nullptr, show || save_now, false, show_all, show_all);
            if (show || save_now)
            {
                const float l = ReadValueAt(loss, 0);
                if (!std::isfinite(l))
                {
                    printf("Epoch %i/%i: loss is %f, stopping before saving\n", epoch + 1, epochs, l);
                    if (base->free) base->free(); else base->clear();
                    go.clear_graph();
                    std::exit(1);
                }
                if (show)
                {
                    printf("Epoch %i/%i, Loss: %f | t = ", epoch + 1, epochs, l);
                    for(int i = 0; i < batch; ++i) std::cout << (int)t_host[i] << " | ";
                    std::cout << "\n";
                }
            }
            go.backward(nullptr, false, show_all, show_all);
            go.ParameterUpdate(nullptr, false, lr, OptimizerType::AdamW, false);
            if (save_now) model.save(save_path);
        }
        if (base->free) base->free(); else base->clear();
        go.clear_graph();
    }

};

template<typename NET>
class FlowMatchTrainer
{
public:
    GraphOperations& go;
    NET& model;
    ImageLoader& loader;
    graph noise;  
    const int T;  
    const unsigned int tpb = THREADSPERBLOCK;
    const float lr;
    std::random_device rd;

    FlowMatchTrainer(GraphOperations& go_ref, NET& model_ref, ImageLoader& loading, const int T, const float lr_=LEARNING_RATE):
    go(go_ref), model(model_ref), loader(loading), T(T), lr(lr_)
    {
        if (T < 1)
        {
            printf("FlowMatchTrainer: T must be >= 1 (received %i) \n", T);
            std::exit(1);
        }
    }

    ~FlowMatchTrainer() { if (noise) noise->clear(); }

    graph compute_loss(const graph& input)
    {
        auto eps = GraphOperations::GaussianNoise_like(input, 0.0f, 1.0f); // [B x C x H x W]
        auto t_shape = std::make_shared<NodeBackProp>("T noise", input->dim[0],1,1,1,0);
        auto t = GraphOperations::UniformNoise_like(t_shape, 0.0f, 1.0f); // [B x 1], t in (0, 1]
        auto t_scaled = GraphOperations::Scale(t, T); // Same t * T scale that sample() feeds the model
        auto one = GraphOperations::Constant_like(t_shape, 1.0f);
        auto xt = (one - t) * eps + t * input; // t = 0: noise, t = 1: data
        auto target = input - eps;             // dx_t / dt
        auto prediction = model.build(xt, t_scaled);
        return GraphOperations::MeanSquaredError(prediction, target, true);
    }

    void train(const int epochs, const int show_every = 100, const bool save = false, const int save_every = 1000, const str& save_path = "")
    {
        if (epochs < 0)
        {
            printf("FlowMatchTrainer::train: epochs must be >= 0\n");
            std::exit(1);
        }
        if (save && save_path.empty())
        {
            printf("FlowMatchTrainer::train: save enabled with empty save_path\n");
            std::exit(1);
        }
        auto every = [](const int step, const int n){ return n > 0 && step % n == 0; };
        auto base = loader.raw_random();
        auto loss = compute_loss(base);
        go.nodes = topological_sort(loss);
        for(int epoch = 0; epoch < epochs; ++epoch)
        {
            const bool show = every(epoch, show_every);
            const bool save_now = save && (every(epoch + 1, save_every) || epoch + 1 == epochs);
            go.zero_grad();
            go.forward(nullptr, show || save_now, false, false);
            if (show || save_now)
            {
                const float l = ReadValueAt(loss, 0);
                if (!std::isfinite(l))
                {
                    printf("Epoch %i/%i: loss is %f, stopping before the weights are saved \n", epoch+1, epochs, l);
                    go.clear_graph();
                    std::exit(1);
                }
                if (show) printf("Epoch %i/%i, Loss: %f \n", epoch+1, epochs, l);
            }
            go.backward(nullptr, false, false);
            go.ParameterUpdate(nullptr, false, lr, OptimizerType::AdamW);
            if (save_now) model.save(save_path);
        }
        go.clear_graph();
    }

    void sample(const int channels, const int num_steps, const int display_every, const long long seed = -1)
    {
        if (num_steps < 1 || channels < 1)
        {
            printf("FlowMatchTrainer::sample: channels and num_steps must be >= 1\n");
            return;
        }
        if (noise) noise->clear();
        noise = GraphOperations::Make("X", {1, channels, loader.img_size, loader.img_size});
        const unsigned int bpg = (noise->total+tpb-1)/tpb;
        const uint64_t s = (seed < 0) ? (((uint64_t)rd() << 32) | rd()) : (uint64_t)seed;
        GaussianNoise<<<bpg,tpb>>>(noise->output, 0.0f, 1.0f, noise->total, s);
        auto t_val = GraphOperations::Make("t", {1,1,1,1});
        auto velocity = model.build(noise, t_val);
        if (!dimequate(velocity, noise))
        {
            std::cerr << "FlowMatchTrainer::sample: model velocity shape does not match noise shape\n";
            Dimension(velocity); Dimension(noise);
            go.nodes = topological_sort(velocity);
            go.clear_graph();
            std::exit(1);
        }
        const float dt = 1.0f / num_steps;
        go.nodes = topological_sort(velocity);
        for(int i = 0; i < num_steps; ++i)
        {
            if(display_every > 0 && i % display_every == 0) printf("Step: %i/%i \n", i, num_steps);
            WriteValueAt(t_val, (float)T * i / num_steps, 0);
            go.forward();
            Accumulate<<<bpg,tpb>>>(velocity->output, noise->output, noise->total, dt);
        }
        graph_tree scratch;
        for (auto& node : go.nodes) if (node != noise) scratch.push_back(node);
        GraphOperations::clear_graph(scratch);
        go.nodes.clear();
    }

    void display(const str &filename, const int delay_s, const int row=0, const int col=0)
    {
        if (!noise || noise->freed)
        {
            printf("FlowMatchTrainer::display: nothing to display, call sample() first \n");
            return;
        }
        auto view = GraphOperations::Make("Display", {noise->dim[0], noise->dim[1], noise->dim[2], noise->dim[3]});
        CheckCuda(cudaMemcpy(view->output, noise->output, (size_t)noise->total * sizeof(float), cudaMemcpyDeviceToDevice), "FlowMatch display copy");
        StandardDeNorm(view);
        cv::Mat img = n2i(view);
        view->clear();
        if (row > 0 && col > 0) cv::resize(img, img, cv::Size(col, row), 0, 0, cv::INTER_AREA);
        if (!filename.empty() && !cv::imwrite(filename, img))
            std::cerr << "FlowMatchTrainer::display: failed to write image '" << filename << "'\n";
        if (delay_s >= 0)
        {
            cv::imshow("Final Sample", img);
            cv::waitKey(delay_s * 1000);
        }
    }

};

template<typename NET>
class LangevinSampling{
public:
    GraphOperations go;
    NET &model;
    int T,t;
    graph input;
    graph u_theta;
    graph prediction;
    graph t_graph;
    std::random_device rd;

    LangevinSampling(NET& trained_model, const graph &noisy_image, int T_in,  int Big_T_in): 
    model(trained_model), T(Big_T_in), t(T_in)
    {   
        if (Big_T_in < 1 || T_in < 1 || T_in > Big_T_in || !noisy_image)
        {
            std::cerr << "LangevinSampling: requires 1 <= T_in <= Big_T_in and valid noisy_image\n";
            std::exit(1);
        }
        std::cout << "Building Inference Model for Langevin Sampling \n";
        input = GraphOperations::Make("Langevin Sample", {noisy_image->dim[0], noisy_image->dim[1], noisy_image->dim[2], noisy_image->dim[3]});
        CheckCuda(cudaMemcpy(input->output, noisy_image->output, (size_t)input->total * sizeof(float), cudaMemcpyDeviceToDevice), "LangevinSampling init copy");
        t_graph = GraphOperations::Make("t", {noisy_image->dim[0],1,1,1});
        prediction = model.build(input, t_graph);
        go.nodes = topological_sort(prediction);
        u_theta = GraphOperations::like(input, "U0(X_t,t)");
    }

    ~LangevinSampling() {release(); if (input) input->clear(); if (u_theta) u_theta->clear();}

    void release()
    {
        graph_tree scratch;
        for (auto& node : go.nodes) if (node != input) scratch.push_back(node);
        GraphOperations::clear_graph(scratch);
        go.nodes.clear();
    }
    
    void forward(double s = 0.008)
    {   
        if (t < 1 || t > T) return;
        Fill(t_graph, (float)t);
        go.forward();
        const uint64_t seed =  ((uint64_t)rd() << 32) | rd();
        diffuse(input->output, prediction->output, u_theta->output, input->total, t, T, s, seed);
        --t;
    }

    void display(const str &filename, const int delay_s, const int row=0, const int col=0)
    {   
        if (!input || input->freed)
        {
            printf("LangevinSampling::display: sample buffer is not available\n");
            return;
        }
        auto view = GraphOperations::Make("Display", {input->dim[0], input->dim[1], input->dim[2], input->dim[3]});
        CheckCuda(cudaMemcpy(view->output, input->output, (size_t)input->total * sizeof(float), cudaMemcpyDeviceToDevice), "LangevinSampling display copy");
        StandardDeNorm(view);
        cv::Mat img = n2i(view);
        view->clear();
        if (row > 0 && col > 0) cv::resize(img, img, cv::Size(col, row), 0, 0, cv::INTER_AREA);
        if (!filename.empty() && !cv::imwrite(filename, img))
            std::cerr << "LangevinSampling::display: failed to write image '" << filename << "'\n";
        if (delay_s >= 0)
        {
            cv::imshow("Final Sample", img);
            cv::waitKey(delay_s * 1000);
        }
    }

    void loop(const int start, const int till = 0, const int show_every = 100)
    {
        if (go.nodes.empty())
        {
            printf("LangevinSampling::loop: the sampling graph was already released \n");
            return;
        }
        if (start < 1 || start > T || till < 0 || till >= start)
        {
            std::cerr << "LangevinSampling::loop: invalid step range [" << start << " -> " << till << "] for T=" << T << "\n";
            return;
        }
        t = start;
        while (t > till)
        {
            if (show_every > 0 && t % show_every == 0) 
            {
                printf("Step: %i/%i \n", t, T);
                BPrintImage(input, 0.2); 
            }
            forward();
        }
        release();
    }
};



