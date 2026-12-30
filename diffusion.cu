#include "diffusion.h"
#include "transformer.h"



graph Patchify(const graph& X, const int p_row, const int p_col)
{
    const int B = X->dim[0], C = X->dim[1], H = X->dim[2], W = X->dim[3];
    if(p_row <= 0 || p_col <= 0 || H % p_row != 0 || W % p_col != 0)
    {
        printf("H and W must be divisible by positive patch dimensions (%i, %i) vs (%i, %i)\n", H, W, p_row,p_col);
        std::exit(1);
    }
    const int N_row = H / p_row, N_col = W / p_col;
    auto node = GraphOperations::Make(X->op_name + " patched", {B, 1, N_row*N_col, C * p_row * p_col}); 
    node->inputs = {X};
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1) /tpb;
    node->forward  = [=](){patchify_kernel<false,false><<<bpg,tpb>>>(X->output, node->output, B, 1, C, H, W, p_row, p_col);};
    node->backward = [=](){patchify_kernel<false,true><<<bpg,tpb>>>(node->grad, X->grad, B, 1, C, H, W, p_row, p_col);};
    return node;
}

graph UnPatchify(const graph& X, const int p_row, const int p_col, const int H, const int W)
{
    const int B = X->dim[0], C = X->dim[3] / (p_row * p_col);
    if(p_row <= 0 || p_col <= 0 || H % p_row != 0 || W % p_col != 0)
    {
        printf("H and W must be divisible by positive patch dimensions (%i, %i) vs (%i, %i)\n", H, W, p_row,p_col);
        std::exit(1);
    }
    auto node = GraphOperations::Make(X->op_name + " unpatched", {B, C, H, W}); 
    node->inputs = {X};
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1) /tpb;
    node->forward  = [=](){patchify_kernel<true,false><<<bpg,tpb>>>(X->output, node->output, B, 1, C, H, W, p_row, p_col);};
    node->backward = [=](){patchify_kernel<true,true><<<bpg,tpb>>>(node->grad, X->grad, B, 1, C, H, W, p_row, p_col);};
    return node;
}

VisionAttention::VisionAttention(const int channels, const int patch_size, const int embed_dim, const int num_heads, const int t_hidden) : 
channels(channels), patch_size(patch_size), embed_dim(embed_dim), num_heads(num_heads),
attn(channels * patch_size * patch_size, embed_dim, num_heads, "Vision-Flash Attention"),
time_proj(t_hidden, channels, "Vision Attention Time Proj"){}
void VisionAttention::save(std::ofstream& f) const{attn.save(f); time_proj.save(f);}
void VisionAttention::load(std::ifstream& f){attn.load(f); time_proj.load(f);}
graph VisionAttention::forward(const graph& X_in, const graph& t_emb)
{
    auto H = t_emb ? GraphOperations::Broadcast_Channel(X_in, time_proj.forward(t_emb)) : X_in;
    auto X = Patchify(H, patch_size, patch_size);
    auto out = attn.forward(X);
    return GraphOperations::Add(X_in, UnPatchify(out, patch_size, patch_size, X_in->dim[2], X_in->dim[3]));
}

ResidualBlock::ResidualBlock(const int in_channels, const int out_channels, const int t_hidden, const int stride): 
in(in_channels), out(out_channels), hidden(t_hidden), stride(stride),
conv1(in_channels,  out_channels,3,3,stride,1, "ResBlock Conv1"), conv2(out_channels, out_channels,3,3,1,1, "ResBlock Conv2"),
skipconv(nullptr), time_mlp(t_hidden, out_channels, "ResBlock Time MLP")
{
    if(in != out || stride != 1) skipconv = std::make_unique<Convolute2D>(in_channels, out_channels,1,1,stride,0, "ResBlock SkipConv");
}
void ResidualBlock::save(std::ofstream& f) const
{
        conv1.save(f);
        conv2.save(f);
        if(in != out || stride != 1) skipconv->save(f);
        time_mlp.save(f);
}
void ResidualBlock::load(std::ifstream& f){
        conv1.load(f);
        conv2.load(f);
        if(in != out || stride != 1) skipconv->load(f);
        time_mlp.load(f);
}
graph ResidualBlock::forward(const graph& x, const graph & t_emb)
{
        auto h = GraphOperations::SILU(GraphOperations::GroupNorm(conv1.forward(x)));
        auto time = time_mlp.forward(t_emb);
        h = GraphOperations::Broadcast_Channel(h, time);
        h = GraphOperations::GroupNorm(conv2.forward(h));
        auto skipnet = (in != out || stride != 1) ? skipconv->forward(x) : x;
        return GraphOperations::SILU(GraphOperations::Add(h, skipnet));
        // Could be a data leakage because skip conv gets initialized though not used and takes memory. Small though
}

U_NET::U_NET(const int in_channels, const int out_channels, 
    const int init_depth, const int t_node, const int attn_patch_size, const int attn_embed_dim, const int attn_num_heads) : 
    t_embed_dim(t_node), t_hidden(t_node/2),
    time_mlp(t_embed_dim, t_hidden), 
    enc1(in_channels, init_depth, t_hidden), 
    enc2(init_depth, init_depth * 2, t_hidden, 2),
    enc3(init_depth * 2, init_depth * 4, t_hidden, 2), enc4(init_depth * 4, init_depth * 8, t_hidden, 2),
    b0(init_depth* 8, attn_patch_size, attn_embed_dim, attn_num_heads, t_hidden),
    b1(init_depth* 8, attn_patch_size, attn_embed_dim, attn_num_heads, t_hidden),
    up1(init_depth * 8, init_depth * 8, 2, 2, 2, 0, "UpConv 1"),
    dec1(init_depth * 8 + init_depth * 4, init_depth * 4, t_hidden),
    up2(init_depth * 4, init_depth * 4, 2, 2, 2, 0, "UpConv 2"),
    dec2(init_depth * 4 + init_depth * 2, init_depth * 2, t_hidden),
    up3(init_depth * 2, init_depth * 2, 2, 2, 2, 0, "UpConv 3"),
    dec3(init_depth * 2 + init_depth, init_depth, t_hidden),
    out(init_depth, out_channels, 1,1,1,0, "Output Convolution")
    {}

void U_NET::save(const str& filename) const
{
    std::ofstream f(filename, std::ios::binary);
    if (!f) 
    {
        std::cerr << "Error opening file for saving: " << filename << std::endl;
        std::exit(1);
    }
    time_mlp.save(f);
    enc1.save(f);  enc2.save(f); enc3.save(f); enc4.save(f); 
    b0.save(f); b1.save(f);     
    dec1.save(f); dec2.save(f); dec3.save(f);
    up1.save(f); up2.save(f); up3.save(f);
    out.save(f);
    f.flush();
    if (!f.good())
    {
        std::cerr << "Error writing model file: " << filename << std::endl;
        std::exit(1);
    }
    f.close();
    std::cout << "Model saved successfully to " << filename << "\n";

}

void U_NET::load(const str& filename)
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
    time_mlp.load(f);
    enc1.load(f); enc2.load(f); enc3.load(f); enc4.load(f);
    b0.load(f); b1.load(f);
    dec1.load(f); dec2.load(f); dec3.load(f);
    up1.load(f); up2.load(f); up3.load(f);
    out.load(f);
    if (!f.good())
    {
        std::cerr << "Error reading model file: " << filename << std::endl;
        std::exit(1);
    }

    f.close();

    std::cout << "Model loaded successfully from " << filename << "\n";
}

graph U_NET::build(const graph& input, const graph& t)
{
    auto t_emb = GraphOperations::PositionalEncoding(t, t_embed_dim);   
    auto t_mlp = time_mlp.forward(t_emb); 

    auto e1 = enc1.forward(input, t_mlp);  
    auto e2 = enc2.forward(e1, t_mlp); 
    auto e3 = enc3.forward(e2, t_mlp);     
    auto e4 = enc4.forward(e3, t_mlp);

    // Attention
    auto b_0 = b0.forward(e4, t_mlp);
    auto b_1 = b1.forward(b_0, t_mlp);

    // Upsampling path with skip connections
    auto up_1 = up1.forward(b_1);   auto d1_in = GraphOperations::CopyCrop(up_1, e3);  auto d1 = dec1.forward(d1_in, t_mlp); 
    auto up_2 = up2.forward(d1);    auto d2_in = GraphOperations::CopyCrop(up_2, e2);  auto d2 = dec2.forward(d2_in, t_mlp);
    auto up_3 = up3.forward(d2);    auto d3_in = GraphOperations::CopyCrop(up_3, e1);  auto d3 = dec3.forward(d3_in, t_mlp);
    auto logits = out.forward(d3);
    return logits;
}