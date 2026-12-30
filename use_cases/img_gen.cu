#include "diffusion.h"


void Image(const graph &X, const int delay_s, const bool save = false, const int row_size = 0, const int col_size = 0)
{
    auto X_in = std::make_shared<NodeBackProp>(X->op_name, X->dim[0],X->dim[1],X->dim[2],X->dim[3],1);
    Write<<<(X_in->total+THREADSPERBLOCK-1)/THREADSPERBLOCK, THREADSPERBLOCK>>>(X->output, X_in->output, X_in->total);
    CheckError("Memcpy");
    BMinMaxNorm(X_in); // Forces image to be min max normed between 0 and 255;
    CheckError("BatchMinMaxNorm in Image");
    auto image = Bn2i(X_in);
    if(row_size > 0 && col_size > 0) cv::resize(image, image, cv::Size(row_size*X->dim[0], col_size), 0, 0, cv::INTER_AREA);
    cv::imshow(X_in->op_name, image);
    if(save) cv::imwrite("../" + X_in->op_name + ".jpg", image);
    cv::waitKey(delay_s * 1e3);
    X_in->clear();
}

__global__ void generateCellScaleKernel(float* __restrict__ out, const unsigned int hr_h, const unsigned int hr_w)
{
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int total = hr_h * hr_w;
    if (idx >= total) return;
    const unsigned long long plane = hr_h * hr_w;
    out[0 * plane + idx] = 2.0f / hr_w;
    out[1 * plane + idx] = 2.0f / hr_h; 
}

__global__ void generateGridKernel(float* __restrict__ out, const unsigned int H, const unsigned int W)
{
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int total = H * W;
    if (idx >= total) return;
    const unsigned long long plane = H * W;
    const unsigned int h = idx / W;
    const unsigned int w = idx % W;
    const float x = -1.0f + (2.0f * w + 1.0f) / (float)W;
    const float y = -1.0f + (2.0f * h + 1.0f) / (float)H;
    out[0 * plane + idx] = x;
    out[1 * plane + idx] = y; 
}

__device__ __forceinline__ float relativeCoord1D(const unsigned int idx, const unsigned int hr_dim, const unsigned int lr_dim)
{
    float q       = (idx + 0.5f) / hr_dim;      // query position, in [0,1]
    float lr_cell = floorf(q * lr_dim);          // nearest LR cell index
    float lr_q    = (lr_cell + 0.5f) / lr_dim;    // that cell's center, in [0,1]
    return (q - lr_q) * lr_dim * 2.0f;            // rescaled to ~[-1, 1]
}

__global__ void generateRelativeGridKernel(float* __restrict__ out, const unsigned int hr_h, const unsigned int hr_w, 
const unsigned int lr_h, const unsigned int lr_w)
{
    const unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long plane = hr_h * hr_w;
    if (idx >= plane) return;

    const unsigned int h = idx / hr_w;
    const unsigned int w = idx % hr_w;

    out[0 * plane + idx] = relativeCoord1D(w, hr_w, lr_w);  // channel 0: rel x
    out[1 * plane + idx] = relativeCoord1D(h, hr_h, lr_h);  // channel 1: rel y
}

__global__ void gridSampleForwardKernel(const float* __restrict__ feat, const float* __restrict__ coords, float* __restrict__ out,
const unsigned int N, const unsigned int C, const unsigned int H_in, const unsigned int W_in, const unsigned int H_out, const unsigned int W_out)
{
    const unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long num_points = (unsigned long long)N * H_out * W_out;
    if (idx >= num_points) return;

    const unsigned int w_out = idx % W_out;
    const unsigned int h_out = (idx / W_out) % H_out;
    const unsigned int n     = idx / (W_out * H_out);

    const unsigned int coord_plane = H_out * W_out;

    float x = coords[0 * coord_plane + h_out * W_out + w_out];
    float y = coords[1 * coord_plane + h_out * W_out + w_out];

    float ix = ((x + 1.0f) * W_in - 1.0f) * 0.5f;   // align_corners = false
    float iy = ((y + 1.0f) * H_in - 1.0f) * 0.5f;

    int x0 = (int)floorf(ix), x1 = x0 + 1;
    int y0 = (int)floorf(iy), y1 = y0 + 1;
    float wx1 = ix - x0, wx0 = 1.0f - wx1;
    float wy1 = iy - y0, wy0 = 1.0f - wy1;

    int x0c = min(max(x0, 0), (int)W_in - 1), x1c = min(max(x1, 0), (int)W_in - 1);
    int y0c = min(max(y0, 0), (int)H_in - 1), y1c = min(max(y1, 0), (int)H_in - 1);

    const unsigned int in_plane = H_in * W_in;
    for (unsigned int c = 0; c < C; ++c)
    {
        const float* fc = feat + (n * C + c) * in_plane;  // per-batch-item, uses real n
        float v00 = fc[y0c * W_in + x0c];
        float v01 = fc[y0c * W_in + x1c];
        float v10 = fc[y1c * W_in + x0c];
        float v11 = fc[y1c * W_in + x1c];

        float val = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
        out[(n * C + c) * coord_plane + h_out * W_out + w_out] = val;  // per-batch-item, uses real n
    }
}

__global__ void gridSampleBackwardKernel(const float* __restrict__ coords, const float* __restrict__ grad_out, float* __restrict__ grad_feat,
const unsigned int N, const unsigned int C, const unsigned int H_in, const unsigned int W_in, const unsigned int H_out, const unsigned int W_out)
{
    const unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long num_points = (unsigned long long)N * H_out * W_out;
    if (idx >= num_points) return;

    const unsigned int w_out = idx % W_out;
    const unsigned int h_out = (idx / W_out) % H_out;
    const unsigned int n     = idx / (W_out * H_out);

    const unsigned int coord_plane = H_out * W_out;

    float x = coords[0 * coord_plane + h_out * W_out + w_out];
    float y = coords[1 * coord_plane + h_out * W_out + w_out];

    float ix = ((x + 1.0f) * W_in - 1.0f) * 0.5f;
    float iy = ((y + 1.0f) * H_in - 1.0f) * 0.5f;

    int x0 = (int)floorf(ix), x1 = x0 + 1;
    int y0 = (int)floorf(iy), y1 = y0 + 1;
    float wx1 = ix - x0, wx0 = 1.0f - wx1;
    float wy1 = iy - y0, wy0 = 1.0f - wy1;

    int x0c = min(max(x0, 0), (int)W_in - 1), x1c = min(max(x1, 0), (int)W_in - 1);
    int y0c = min(max(y0, 0), (int)H_in - 1), y1c = min(max(y1, 0), (int)H_in - 1);

    const unsigned int in_plane = H_in * W_in;
    for (unsigned int c = 0; c < C; ++c)
    {
        float g = grad_out[(n * C + c) * coord_plane + h_out * W_out + w_out]; 
        float* gfc = grad_feat + (n * C + c) * in_plane;                     

        atomicAdd(&gfc[y0c * W_in + x0c], g * wy0 * wx0);
        atomicAdd(&gfc[y0c * W_in + x1c], g * wy0 * wx1);
        atomicAdd(&gfc[y1c * W_in + x0c], g * wy1 * wx0);
        atomicAdd(&gfc[y1c * W_in + x1c], g * wy1 * wx1);
    }
}

graph GridSample(const graph& feature_map, const graph& coords)
{
    const int N = feature_map->dim[0], C = feature_map->dim[1];
    const int H_in = feature_map->dim[2], W_in = feature_map->dim[3];
    const int H_out = coords->dim[2], W_out = coords->dim[3];
    const unsigned int n = N * H_out * W_out;
    const unsigned int tpb = THREADSPERBLOCK;
    const unsigned int bpg = (n+tpb-1)/tpb;
    auto node = std::make_shared<NodeBackProp>("GridSample", N, C, H_out, W_out, 1);
    node->inputs = {feature_map, coords};
    node->forward = [=]()
    {
        gridSampleForwardKernel<<<bpg,tpb>>>(feature_map->output, coords->output, node->output, N, C, H_in, W_in, H_out, W_out);
    };

    node->backward = [=]()
    {
        gridSampleBackwardKernel<<<bpg,tpb>>>(coords->output, node->grad, feature_map->grad, N, C, H_in, W_in, H_out, W_out);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool){Zerograd(node);};
    return node;
}

graph GenerateCellScale(const unsigned int hr_h, const unsigned int hr_w)
{
    auto node = GraphOperations::Make("GenerateCellScale", {1, 2, (int)hr_h, (int)hr_w}, 1);
    const unsigned int tpb = THREADSPERBLOCK;
    const unsigned int n = hr_h * hr_w;
    node->forward = [=](){generateCellScaleKernel<<<(n+tpb-1)/tpb,tpb>>>(node->output, hr_h, hr_w);};
    return node;
}

graph GenerateGrid(const unsigned int H, const unsigned int W)
{
    const int tpb = THREADSPERBLOCK;
    auto node = GraphOperations::Make("GenerateGrid", {1, 2, (int)H, (int)W}, true);
    const unsigned int n = H * W;
    const unsigned int bpg = (n+tpb-1)/tpb;
    node->forward = [=](){generateGridKernel<<<bpg,tpb>>>(node->output, H, W);};
    return node;
}

graph GenerateRelativeGrid(const unsigned int hr_h, const unsigned int hr_w, const unsigned int lr_h, const unsigned int lr_w)
{
    const unsigned int tpb = THREADSPERBLOCK;
    auto node = GraphOperations::Make("GenerateRelativeGrid", {1, 2, (int)hr_h, (int)hr_w}, true);
    const unsigned int n = hr_h * hr_w;
    const unsigned int bpg = (n+tpb-1)/tpb;
    node->forward = [=](){generateRelativeGridKernel<<<bpg,tpb>>>(node->output, hr_h, hr_w, lr_h, lr_w);};
    return node;
}

class RBlock
{
private:
    Convolute2D conv1, conv2;
    unsigned int channels;

public:
    RBlock(const unsigned int channels_) : conv1(channels_, channels_, 3, 3, 1, 1, ""),
    conv2(channels_, channels_, 3, 3, 1, 1, ""), channels(channels_) {}  

    graph forward(const graph& X)
    {
        auto Y = conv1.forward(X);
        auto act1 = GraphOperations::GELU(Y);
        auto Y2 = conv2.forward(act1);
        return X + Y2;
    }
    void save(std::ofstream& f) const { conv1.save(f); conv2.save(f);}
    void load(std::ifstream& f)       { conv1.load(f); conv2.load(f);}
    void old_save(std::ofstream& f) const { conv1.old_save(f); conv2.old_save(f);}
    void old_load(std::ifstream& f)       { conv1.old_load(f); conv2.old_load(f);}
};

class Encoder
{
private:
    Convolute2D conv1, conv2, conv3;
    RBlock res1, res2, res3, res4;

public:
    Encoder(const unsigned int input_channels=3,const unsigned int stem_channels=64, const unsigned int mid_channels=128,
    const unsigned int feature_channels=256) : conv1(input_channels,stem_channels,3,3,1,1,""),
    conv2(stem_channels,mid_channels,3,3,1,1,""), conv3(mid_channels,feature_channels,3,3,1,1,""),
    res1(stem_channels),res2(stem_channels),res3(mid_channels),res4(mid_channels) {}

    graph forward(const graph& X)
    {
        auto Y = conv1.forward(X);
        auto act1 = GraphOperations::GELU(Y);
        auto res1_out = res1.forward(act1);
        auto res2_out = res2.forward(res1_out);
        auto Y2 = conv2.forward(res2_out);
        auto act2 = GraphOperations::GELU(Y2);
        auto res3_out = res3.forward(act2);
        auto res4_out = res4.forward(res3_out);
        auto Y3 = conv3.forward(res4_out);
        auto act3 = GraphOperations::GELU(Y3);
        return act3;
    }
    void save(std::ofstream& f) const { conv1.save(f); conv2.save(f); conv3.save(f); res1.save(f); res2.save(f); res3.save(f); res4.save(f);}
    void load(std::ifstream& f)       { conv1.load(f); conv2.load(f); conv3.load(f); res1.load(f); res2.load(f); res3.load(f); res4.load(f);}
    void old_save(std::ofstream& f) const { conv1.old_save(f); conv2.old_save(f); conv3.old_save(f); res1.old_save(f); res2.old_save(f); res3.old_save(f); res4.old_save(f);}
    void old_load(std::ifstream& f)       { conv1.old_load(f); conv2.old_load(f); conv3.old_load(f); res1.old_load(f); res2.old_load(f); res3.old_load(f); res4.old_load(f);}
};

class ImplicitDecoder
{
private:
    Convolute2D conv1, conv2, conv3, conv4;

public:
    ImplicitDecoder(const unsigned int feature_dim=256, const unsigned int out_channels=3) :
    conv1(feature_dim + 4, 512, 1, 1, 1, 0, ""), // 1x1 conv, stride 1, pad 0
    conv2(512, 512, 1, 1, 1, 0, ""),
    conv3(512, 512, 1, 1, 1, 0, ""),
    conv4(512, out_channels, 1, 1, 1, 0, "") {}

    graph forward(const graph& features, const graph& rel_coords, const graph& cell_size)
    {
        auto X1 = GraphOperations::CopyCrop(features, rel_coords, true); // Concats along the channel dimension
        auto X  = GraphOperations::CopyCrop(X1, cell_size, true);

        auto Y = conv1.forward(X);
        auto act1 = GraphOperations::GELU(Y);
        auto Y2 = conv2.forward(act1);
        auto act2 = GraphOperations::GELU(Y2);
        auto Y3 = conv3.forward(act2);
        auto act3 = GraphOperations::GELU(Y3);
        auto Y4 = conv4.forward(act3);

        return Y4;
    }

    void save(std::ofstream& f) const {conv1.save(f); conv2.save(f); conv3.save(f); conv4.save(f);}
    void load(std::ifstream& f)       {conv1.load(f); conv2.load(f); conv3.load(f); conv4.load(f);}
    void old_save(std::ofstream& f) const {conv1.old_save(f); conv2.old_save(f); conv3.old_save(f); conv4.old_save(f);}
    void old_load(std::ifstream& f)       {conv1.old_load(f); conv2.old_load(f); conv3.old_load(f); conv4.old_load(f);}
};

class ArbitrarySuperResolution
{
private:
    ImageLoader& loader;
    Encoder encoder;
    ImplicitDecoder decoder;

public:
    ArbitrarySuperResolution(ImageLoader& _loader, const unsigned int out_channels = 3, const unsigned int stem_channels = 64, 
    const unsigned int mid_channels = 64, const unsigned int feature_channels = 256) : 
    loader(_loader), encoder(3, stem_channels, mid_channels, feature_channels), decoder(feature_channels, out_channels) {}
    graph forward(const graph& lr_image, const int hr_h, const int hr_w)
    {
        auto abs_coords = GenerateGrid(hr_h, hr_w);
        auto rel_coords = GenerateRelativeGrid(hr_h, hr_w, lr_image->dim[2], lr_image->dim[3]); 
        auto cell_scale = GenerateCellScale(hr_h, hr_w);
        auto feature_map = encoder.forward(lr_image);
        auto sampled = GridSample(feature_map, abs_coords);
        auto rgb = decoder.forward(sampled, rel_coords, cell_scale);
        return rgb;
    }
    
    void save(const str& filename) const
    {
        std::ofstream f(filename, std::ios::binary);
        if (!f) 
        {
            std::cerr << "Error opening file for saving: " << filename << std::endl;
            std::exit(1);
        }
        encoder.save(f); decoder.save(f); f.close();
        std::cout << "ArbitraryUpscaler Model saved successfully to " << filename << "\n";    
    }

    void load(const str& filename)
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
    encoder.load(f); decoder.load(f);
    f.close();
    std::cout << "Arbitrary Upscaler Model loaded successfully from " << filename << "\n";
    }

    void old_save(const str& filename) const
    {
        std::ofstream f(filename, std::ios::binary);
        if (!f) 
        {
            std::cerr << "Error opening file for saving: " << filename << std::endl;
            std::exit(1);
        }
        encoder.old_save(f); decoder.old_save(f); f.close();
        std::cout << "ArbitraryUpscaler Model saved successfully to " << filename << "\n";    
    }

    void old_load(const str& filename)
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
    encoder.old_load(f); decoder.old_load(f);
    f.close();
    std::cout << "Arbitrary Upscaler Model loaded successfully from " << filename << "\n";
    }

    void train(const int lr_size, const int hr_size, const int epochs, const bool save_model = true, const str& save_path = "../upscaler.bin")
    {
        GraphOperations go;
        auto [input, target] = loader.linear(lr_size, hr_size);
        StandardNorm(input); StandardNorm(target);
        auto output = forward(input, hr_size, hr_size);
        auto loss = GraphOperations::MeanAbsoluteError(output, target, true);
        go.nodes = topological_sort(loss);
        for (int i = 0; i < epochs; ++i)
        {
            go.zero_grad();
            go.forward(nullptr, true);
            go.backward();
            go.ParameterUpdate(nullptr, false, 1e-4f);    
            if (i % 5 == 0) {printf("Iteration: %i | Loss: %f \n", i, ReadValueAt(loss)); if (save_model) save(save_path);}
        }
        go.clear_graph();

    }

    void run_inference(const graph& input, const unsigned int target_h, const unsigned int target_w, const bool save = true)
    {
        std::cout << "Running upscale engine... \n";
        GraphOperations go;
        auto output = forward(input, target_h, target_w); output->op_name = "Model Upscale";
        go.nodes = topological_sort(output);
        go.zero_grad();
        go.forward(); 
        BPrintImage(input, 1);
        Image(output, 1, save);
        go.clear_graph();
    }
};

int main()
{
    GraphOperations go; 
    const int T = 50, batch = 32, 
    num_images = -1, // loads all images
    init_depth = 64, 
    t_hidden = 256, 
    img_size = 64,
    img_hize = 256,
    epochs = 2e6;
    ImageLoader loader("../KPOP", batch, num_images, img_size);
    ArbitrarySuperResolution superRes(loader, 3, 64, 256, 256);   // only used for testing
    U_NET model(3, 3, init_depth, t_hidden, 2, 256, 2);
    FlowMatchTrainer<U_NET> trainer(go, model, loader, T, 1e-4f);
    model.load("../best_models/gen.bin");
    //go.ParamCount(model.build(GraphOperations::Make("Sample", {1,3,img_size,img_size}, false), GraphOperations::Make("Sample", {1,1,1,1}, false)));
    //go.clear_graph();

    //trainer.train(epochs, 100, true, 1000, "../best_models/gen.bin");

    auto test =  go.Make("Test Image", {1,3,img_size, img_size});
    Noise(test);
    test->free = [=](){};
    trainer.sample(test->dim[1], T, T / 5);
    trainer.display("../final_sample.png", 256, 256);

    //LangevinSampling<U_NET> sampler(model, test, T-1,T);
    //sampler.loop(T-1, 0, 1);
    //sampler.display("../langevin_sample.png", 1);
    //test->clear();
    //superRes.load("../best_models/upscaler.bin");
    //superRes.run_inference(trainer.noise, img_hize, img_hize, true);

    return 0;
}


