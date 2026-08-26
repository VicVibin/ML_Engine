#pragma once
#include "image_loader.h"

class VisionAttention 
{
public:
    int batch, channels;
    Convolute2D Q, K, V, P;
    VisionAttention(const int Channels);
    void save(std::ofstream& f) const;
    void load(std::ifstream& f);
    graph forward(const graph& X_in);

};

class VisionCrossAttention
{
public: 
    int batch, channels, context_len, embed_dim;
    Convolute2D Q, K, V, P;
    VisionCrossAttention(const int Channels, const int ContextLen, const int EmbedDim);
    void save(std::ofstream& f) const;
    void load(std::ifstream& f);
    graph forward(const graph& X_in, const graph& Context);

};

class ResidualBlock
{
public:
    Convolute2D conv1, conv2, *skipconv;
    Linear time_mlp;
    int in, out, hidden, stride;

    ResidualBlock(const int in_channels, const int out_channels, const int t_hidden, const int stride=1); 
    void save(std::ofstream& f) const ;
    void load(std::ifstream& f);
    graph forward(const graph& x, const graph & t_emb);
};

class U_NET
{
public:
    int t_embed_dim, t_hidden;
    ResidualBlock enc1, enc2, enc3, enc4, dec1, dec2, dec3;
    ResidualBlock b0, b1;
    Convolute2D out;
    Convolute2DT up1, up2, up3;
    TimeMLPBlock time_mlp;
    
    U_NET(const int in_channels=3,const int out_channels=3, const int init_depth=64,const int t_node=32);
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
    go(go_ref), model(model_ref), loader(loading), gen(rd()), dist(0, T-1), T(T), lr(lr_){}
    
    void train(const int epochs, const int show_every = 100, const bool save = true, const int save_every = 1000, const str& save_path = "")
    {   
        GraphOperations go;
        auto base = loader.raw_linear();
        const int batch = base->dim[0];
        std::cout << "Building Training Graph for Diffusion Model \n";
        auto t = GraphOperations::Make("t", {batch,1,1,1});
        auto input =  go.like(base, "Input");
        auto target = go.like(base, "Target");
        auto prediction = model.build(input, t);
        auto loss = GraphOperations::MeanSquaredError(prediction, target, true);
        go.nodes = topological_sort(loss);
        for(int epoch = 0; epoch < epochs; ++epoch)
        {
            for(int i = 0; i < input->dim[0]; ++i) WriteValueAt(t, dist(gen), i); 
            const uint64_t seed = ((uint64_t)rd() << 32) | rd();
            prepare(base, input, target, t, T, seed);
            go.zero_grad();
            if (epoch % show_every == 0) 
            {
                go.forward(nullptr, true);
                printf("Epoch %i/%i, Loss: %f | t = ", epoch+1, epochs, ReadValueAt(loss, 0));
                for(int i=0; i < batch; ++i) std::cout << ReadValueAt(t, i) << " | ";
                std::cout << "\n";
            }
            else go.forward();
            if (save && epoch % save_every == 0) 
            {
                isNan(loss); CheckError("Loss");
                model.save(save_path);
            }
        
            go.backward(nullptr, false, false, true);
            go.ParameterUpdate();
        }
        go.clear_graph(prediction, true);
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

    FlowMatchTrainer(GraphOperations& go_ref, NET& model_ref, ImageLoader& loading, const int T): 
    go(go_ref), model(model_ref), loader(loading), T(T) {}

    graph compute_loss(const graph& input)
    {
        auto x0 = GraphOperations::GaussianNoise_like(input, 0.0f, 1.0f); // [B x img]
        auto t_beta = std::make_shared<NodeBackProp>("T noise", input->dim[0],1,1,1,0);
        auto t = GraphOperations::UniformNoise_like(t_beta, 0.0, 1.0f);
        auto one = GraphOperations::Constant_like(t_beta, 1.0);
        auto xt = x0 * (one - t) + t * input;
        auto target = input - x0;
        auto t_int = GraphOperations::Clamp(GraphOperations::Scale(t, T), 0, T - 1);
        auto prediction = model.build(xt, t_int);
        auto loss = GraphOperations::MeanSquaredError(prediction, target, true);
        return loss;
    }
        
    void train(const int epochs, const int show_every = 100, const bool save = true, const int save_every = 1000, const str& save_path = "")
    {   
        auto [base, labels] = loader.load_linear();
        auto loss = compute_loss(base);
        go.nodes = topological_sort(loss);
        for(int epoch = 0; epoch < epochs; ++epoch)
        {
            go.zero_grad();
            if (epoch % show_every == 0) 
            {
                go.forward(nullptr, true);
                printf("Epoch %i/%i, Loss: %f \n", epoch+1, epochs, ReadValueAt(loss, 0));
            }
            else go.forward();
            go.backward();
            go.ParameterUpdate();
            if (save && epoch % save_every == 0) 
            {
                isNan(loss);
                CheckError("Loss"); 
                model.save(save_path);
            }
        }
        go.clear_graph(loss, true);
    }

    void sample(const int channels, const int num_steps, const int display_every)
    {
        noise = GraphOperations::Make("X", {1, channels, loader.img_size, loader.img_size});
        GaussianNoise<<<(noise->total+tpb-1)/tpb,tpb>>>(noise->output, 0.0f, 1.0f, noise->total, 14); // Seed doesnt really matter as its once
        auto t_val = GraphOperations::Make("t", {1,1,1,1});
        auto velocity = model.build(noise, t_val);
        const float dt = 1.0 / num_steps;
        const unsigned int bpg = (noise->total+tpb-1)/tpb;
        go.nodes = topological_sort(velocity);
        for(int i = 0; i < num_steps; ++i)
        {
            if(i % display_every == 0) printf("Step: %i/%i \n", i, num_steps);
            const float t = max(0.f,min((float)(i * T / (float)num_steps), T - 1.0f)); // Clamped t
            WriteValueAt(t_val, t, 0);
            go.forward();
            Accumulate<<<bpg,tpb>>>(velocity->output, noise->output, noise->total, dt);
        } 
    }
    
    void display(const str &filename, const int delay_s, const int row=0, const int col=0)
    {   
        StandardDeNorm(noise);
        cv::Mat img = n2i(noise);
        if (row > 0 && col > 0) cv::resize(img, img, cv::Size(col, row), 0, 0, cv::INTER_AREA);
        cv::imwrite(filename, img);
        cv::imshow("Final Sample", img);
        cv::waitKey(delay_s * 1e3);
    }

};

template<typename NET>
class Sampling{
public:
    GraphOperations go;
    NET &model;
    int T,t;
    const graph &input;
    graph u_theta;
    graph prediction;
    graph t_graph;
    std::random_device rd;

    Sampling(NET& trained_model, const graph &noisy_image, int T_in,  int Big_T_in): 
    model(trained_model), input(noisy_image), t(T_in) ,T(Big_T_in)
    {   
        std::cout << "Building Inference Model for Langevin Sampling \n";
        t_graph = GraphOperations::Make("t", {1,1,1,1});
        prediction = model.build(input, t_graph);
        go.nodes = topological_sort(prediction);
        u_theta = GraphOperations::like(noisy_image, "U0(X_t,t)");
        if(input->dim[0] != 1) std::cout << "Multi Image inference for Langevin.... \n"; 
    
    }
    
    void forward(double s = 0.008)
    {   
        
        WriteValueAt(t_graph, t, 0);
        go.zero_grad();
        go.forward();
        const uint64_t seed =  ((uint64_t)rd() << 32) | rd();
        diffuse(input->output, prediction->output, u_theta->output, input->total, t, T, s, seed);--t;

    }

    void display(const str &filename, const int delay_s, const int row=0, const int col=0)
    {   
        StandardDeNorm(input);
        cv::Mat img = n2i(input);
        if (row > 0 && col > 0) cv::resize(img, img, cv::Size(col, row), 0, 0, cv::INTER_AREA);
        cv::imwrite(filename, img);
        cv::imshow("Final Sample", img);
        cv::waitKey(delay_s * 1e3);
    }

    void loop(const int start, const int till = 0, const int show_every = 100)
    {
        for(int i = start; i > till; --i)
        {
            if (i % show_every == 0) printf("Step: %i/%i \n", i, T);
            forward();
        }
    }
};

