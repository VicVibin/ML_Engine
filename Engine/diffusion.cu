#include "diffusion.h"

VisionAttention::VisionAttention(const int Channels) : channels(Channels),
Q(channels, channels,1,1,1,0, "Q"), K(channels, channels,1,1,1,0, "K"),
V(channels, channels,1,1,1,0, "V"),P(channels, channels,1,1,1,0, "P"){}

void VisionAttention::save(std::ofstream& f) const{Q.save(f); K.save(f); V.save(f); P.save(f);}
void VisionAttention::load(std::ifstream& f){Q.load(f); K.load(f); V.load(f); P.load(f);}
graph VisionAttention::forward(const graph& X)
{
    if(X->dim[1] != channels)
    {
        std::cout << "Shape mismatch in Attention::forward()... Expected: " 
        << channels << "channels | \t " << " Received: " << X->dim[1] << " channels \n";
    }
     
    auto X_in = GraphOperations::LayerNorm(X);
    auto query = Q.forward(X_in);
    auto key = K.forward(X_in);     
    auto value = V.forward(X_in);   

    std::vector<int> init = {key->dim[0], key->dim[1], key->dim[2], key->dim[3]};
    std::vector<int> reshaped = {key->dim[0],1, key->dim[1], key->dim[2]*key->dim[3]};
    query->reshape(reshaped); key->reshape(reshaped); value->reshape(reshaped);
    auto pquery = GraphOperations::Permute(query,0,1,3,2); // batch x seq_len x channels
    auto pkey = GraphOperations::Permute(key,0,1,3,2);     // batch x seq_len x channels
    auto attn_scores = GraphOperations::BMMABT(pquery,pkey); // batch x seq_len x seq_len
    auto scaled_attn = GraphOperations::Scale(attn_scores, 1.0f/sqrtf((float)channels));
    auto softmax_attn = GraphOperations::SOFTMAX(scaled_attn, 1); // batch x seq_len x seq_len
    auto attn_output = GraphOperations::BMM(softmax_attn,GraphOperations::Permute(value, 0,1,3,2)); // batch x seq_len x channels
    auto p_attn_output = GraphOperations::Permute(attn_output,0,1,3,2); // batch x channels x seq_len
    p_attn_output->reshape(init);
    auto project = P.forward(p_attn_output); 
    auto output = GraphOperations::LayerNorm(GraphOperations::Add(X_in, project)); output->op_name = "Attention Output";
    return output;
}

VisionCrossAttention::VisionCrossAttention(const int Channels, const int ContextLen, const int EmbedDim): 
channels(Channels), context_len(ContextLen), embed_dim(EmbedDim),
Q(channels,  channels, 1, 1, 1, 0, "Q"), K(embed_dim,embed_dim, 1, 1, 1, 0, "K"),
V(embed_dim,embed_dim, 1, 1, 1, 0, "V"), P(channels,  channels, 1, 1, 1, 0, "P")
{   
        if(channels != embed_dim)
        {
            std::cout << "ERROR: channels (" << channels << ") must equal embed_dim ("<< embed_dim << ") for cross-attention\n";
            std::exit(1);
        }
}
void VisionCrossAttention::save(std::ofstream& f) const{Q.save(f); K.save(f); V.save(f); P.save(f);}
void VisionCrossAttention::load(std::ifstream& f) {Q.load(f); K.load(f); V.load(f); P.load(f);}
graph VisionCrossAttention::forward(const graph& X_in, const graph& Context)
{   
        if(Context == nullptr)
        {
            std::cout << "Context node is null in VisionCrossAttention::forward \n";
            std::exit(1);
        }

        if(X_in->dim[1] != channels)
        {
            std::cout << "Shape mismatch in VisionCrossAttention::forward()... Expected: " << batch << " x " << channels 
                      << " Received: " << X_in->dim[0] << " x " << X_in->dim[1] << "\n";
            std::exit(1);
        }

        if(Context->dim[0] != X_in->dim[0])
        {
            std::cout << "Context batch mismatch in AttentionT::forward()\n";
            std::exit(1);
        }
        
        if(embed_dim != channels)
        {
            std::cout << "Embed dim and channels must be equal in VisionCrossAttention::forward()\n";
            std::exit(1);
        }

        auto query = Q.forward(Context); // batch x embed dim == channels x seq_len
        auto key = K.forward(X_in);  // batch x channels x seq_len
        auto value = V.forward(X_in); // batch x channels x seq_len
        
        std::vector<int> init = {key->dim[0], key->dim[1], key->dim[2], key->dim[3]};
        std::vector<int> reshaped = {key->dim[0],1, key->dim[1], key->dim[2]*key->dim[3]};
        query->reshape(reshaped); key->reshape(reshaped); value->reshape(reshaped);

        auto pquery = GraphOperations::Permute(query,0,1,3,2); // batch x seq_len x channels
        auto pkey = GraphOperations::Permute(key,0,1,3,2);     // batch x seq_len x channels
        auto attn_scores = GraphOperations::BMMABT(pquery,pkey); // batch x seq_len x seq_len
        auto scaled_attn = GraphOperations::Scale(attn_scores, 1.0f/sqrtf((float)channels));
        auto softmax_attn = GraphOperations::SOFTMAX(scaled_attn, 1); // batch x seq_len x seq_len
        auto attn_output = GraphOperations::BMM(softmax_attn,GraphOperations::Permute(value,0,1,3,2)); // batch x seq_len x channels
        auto p_attn_output = GraphOperations::Permute(attn_output,0,1,3,2); // batch x channels x seq_len
        p_attn_output->reshape(init);
        auto project = P.forward(p_attn_output);
        auto output = GraphOperations::Add(X_in, project); output->op_name = "Cross-Attention Output";
        return output;
        


}

ResidualBlock::ResidualBlock(const int in_channels, const int out_channels, const int t_hidden, const int stride): 
in(in_channels), out(out_channels), hidden(t_hidden), stride(stride),
conv1(in_channels,  out_channels,3,3,stride,1, "ResBlock Conv1"), conv2(out_channels, out_channels,3,3,1,1, "ResBlock Conv2"),
time_mlp(t_hidden, out_channels, "ResBlock Time MLP")
{
    if(in != out || stride != 1) skipconv =  new Convolute2D(in_channels, out_channels,1,1,stride,0, "ResBlock SkipConv");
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

U_NET::U_NET(const int in_channels, const int out_channels, const int init_depth, const int t_node): 
    t_embed_dim(t_node), t_hidden(t_node/2),
    time_mlp(t_embed_dim, t_hidden), 
    enc1(in_channels, init_depth, t_hidden), 
    enc2(init_depth, init_depth * 2, t_hidden, 2),
    enc3(init_depth * 2, init_depth * 4, t_hidden, 2), enc4(init_depth * 4, init_depth * 8, t_hidden, 2),
    b0(init_depth * 8, init_depth * 8, t_hidden),
    b1(init_depth * 8, init_depth * 8, t_hidden),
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
    auto b_0  = b0.forward(e4, t_mlp);
    auto b_1  = b1.forward(b_0, t_mlp);
        
    // Upsampling path with skip connections
    auto up_1 = up1.forward(b_1);   auto d1_in = GraphOperations::CopyCrop(up_1, e3);  auto d1 = dec1.forward(d1_in, t_mlp); 
    auto up_2 = up2.forward(d1);    auto d2_in = GraphOperations::CopyCrop(up_2, e2);  auto d2 = dec2.forward(d2_in, t_mlp);
    auto up_3 = up3.forward(d2);    auto d3_in = GraphOperations::CopyCrop(up_3, e1);  auto d3 = dec3.forward(d3_in, t_mlp);
    auto logits = out.forward(d3);
    return logits;
}