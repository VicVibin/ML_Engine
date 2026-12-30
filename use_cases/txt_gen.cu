#include "transformer.h"
#include "text_loader.h"

class TimeBlock
{
public:
    RTLinear L0, L1;
    TimeBlock(const int t_embed_dim, const int t_hidden) : 
    L0(t_embed_dim, t_hidden, "Time MLP L0"), 
    L1(t_hidden,    t_hidden, "Time MLP L1") {}

    graph forward(const graph & X)
    {
        auto first = L0.forward(X);
        auto activate = RTGraphOperations::SILU(first); 
        auto node = L1.forward(activate);
        return node;
    }

    void save(std::ofstream& f) const{L0.save(f);L1.save(f);}
    void load(std::ifstream& f)      {L0.load(f);L1.load(f);}
};

class CausalMaskSelfAttention
{
public: 
    FlashAttention attn;
    TimeBlock mlp;
    CausalMaskSelfAttention(const int embedim, const int hidden, const int heads) : attn(embedim, hidden, heads), mlp(embedim, embedim) {}
    graph forward(const graph& X)
    {
        auto Att1 = attn.forward(X, nullptr, true);
        auto H1 = GraphOperations::VectorNorm(X + Att1);
        auto A1 = mlp.forward(H1);
        auto AN1 = GraphOperations::VectorNorm(A1 + H1);
        return AN1;
    }

    graph infer(const graph& X, KVCache& cache)
    {
        auto Att1 = attn.cached_forward(X, cache);
        auto H1 = RTGraphOperations::VectorNorm(RTGraphOperations::Add(X, Att1));
        auto A1 = mlp.forward(H1);
        auto AN1 = RTGraphOperations::VectorNorm(RTGraphOperations::Add(A1, H1));
        return AN1;
    }
};

class Transformer
{
private:
    std::vector<std::unique_ptr<CausalMaskSelfAttention>> blocks;
    std::vector<std::unique_ptr<KVCache>> caches;
    int layers, hidden;
public:
    Transformer(const int num_layers, const int embedim, const int hidden_dim, const int heads):
    layers(num_layers), hidden(hidden_dim)
    {
        if (num_layers <= 0)
        {
            std::cerr << "Transformer requires positive num_layers\n";
            std::exit(1);
        }
        blocks.reserve(num_layers);
        for(int i=0; i < num_layers; ++i){blocks.push_back(std::make_unique<CausalMaskSelfAttention>(embedim, hidden, heads));}
    }
    graph forward(const graph& X)
    {
        auto H = X;
        for(int i=0; i < layers; ++i){ H = blocks[i]->forward(H);}
        return H;
    }

    graph infer(const graph& X)
    {
        if ((int)caches.size() != layers)
        {
            std::cerr << "Transformer::infer called before init_cache()\n";
            std::exit(1);
        }
        auto H = X;
        for(int i=0; i < layers; ++i){ H = blocks[i]->infer(H, *caches[i]);}
        return H;
    }

    void init_cache(const int window)
    {
        free_cache();
        caches.reserve(layers);
        for(int i = 0; i < layers; ++i){caches.push_back(std::make_unique<KVCache>(window, hidden));}
    }
    void reset_cache(){for(auto& cache : caches){cache->reset();}}
    int  cache_len() const {return caches.empty() ? 0 : caches[0]->len();}
    void free_cache(){for(auto& cache : caches){cache->free();} caches.clear();}

    void save(std::ofstream& f) const
    {
        for(int i = 0; i < layers; ++i){blocks[i]->attn.save(f);}
        for(int i = 0; i < layers; ++i){blocks[i]->mlp.save(f);}
    }
    void load(std::ifstream& f)
    {
        for(int i = 0; i < layers; ++i){blocks[i]->attn.load(f);}
        for(int i = 0; i < layers; ++i){blocks[i]->mlp.load(f);}
    }
};

class LLM
{
private:
    GraphOperations go;
    const int embed_dim;
    TextualEmbedding& embedder;
    DataLoading Dataload;
    Transformer transformer;
    RTLinear proj;
    int num_heads;
 
public:
    LLM(TextualEmbedding& embed, const Text& Database, int batch, int clen, int hidden_dim=128, int num_heads=8, int num_layers=3) :
        embedder(embed), embed_dim(embed.embed_dim), 
        Dataload(embed, Database, batch, clen), num_heads(num_heads),
        transformer(num_layers, embed_dim, hidden_dim, num_heads),
        proj(embed_dim, embedder.Vocabulary.size(), "Projection")
        {
            if(embedder.Vocabulary.size()  == 0)
            {
                std::cerr << "You may have forgotten to call embedder.updateVocabulary(data) outside the LLM Constructor. \n";
                std::cerr << "Please update the vocabulary with your dataset before initializing the LLM. \n";
                std::exit(1);
            }
            if (embedder.Vocabulary.size() <= clen)
            {
                std::cerr << "Warning: Vocabulary size is less than or equal to context length. This may lead to issues with training. \n";
            }

        }

    graph build(std::shared_ptr<BatchTexts> data)
    {
        auto decoder_embeds = Dataload.forward(data, "D");
        auto H = transformer.forward(decoder_embeds);
        auto logits = proj.forward(H);
        return logits;
    }

    void generate(const Text& prompt, const int max_len = 0)
    {
        const int window = Dataload.context_len + 1;
        const int limit  = (max_len > 0) ? max_len : embedder.MAX_CONTEXT_LEN;
        Text history = prompt;

        graph decoder_embeds = embedder.forward(nullptr, "D", 1, 1);

        transformer.init_cache(window);
        auto H = transformer.infer(decoder_embeds);
        auto probs = RTGraphOperations::SOFTMAX(RTGraphOperations::Last(proj.forward(H)));
        go.nodes = topological_sort(probs);

        auto prime = [&](const int keep)
        {
            transformer.reset_cache();
            embedder.encodeText({"<START>"}, "D");
            for (int i = std::max(0, (int)history.size() - keep); i < (int)history.size(); ++i)
            {
                go.forward();
                embedder.encodeText({history[i]}, "D");
            }
        };

        std::cout << "Priming on prompt: \n" << "\n";
        for (const auto& word : prompt) std::cout << word << "\t";
        std::cout << "\nGenerating text: \n" << "\n";

        prime(window - 1);
        const int top_k = std::max(1, std::min(10, probs->dim[3]));
        for (int generated = 0; generated < limit; ++generated)
        {
            if (transformer.cache_len() >= window) prime(window / 2);
            go.forward();
            int next_token = TopKSampleToCPU(probs, top_k);
            auto it = embedder.KeySpace.find(next_token);
            if (it == embedder.KeySpace.end()) break;
            const str& next_word = it->second;
            if (next_word == "<end>" || next_word == "<pad>") break;
            std::cout << next_word << "\t ";
            history.push_back(next_word);
            embedder.encodeText({next_word}, "D");
        }
        std::cout << "\n \n";
        go.clear_graph();
        //
        transformer.free_cache();
        //
        //Replace: Transformer.free();
        decoder_embeds->clear();
    }

    void train(const int num_batches, const int percent = 1, const bool model_save = true, const str mod_path = "../LLM.bin", const bool embed_save = true, const str embed_path = "../embedding.temp")
    {
        if (num_batches <= 0 || percent <= 0)
        {
            std::cerr << "LLM::train requires positive num_batches and percent\n";
            std::exit(1);
        }
        if ((model_save && mod_path.empty()) || (embed_save && embed_path.empty()))
        {
            std::cerr << "LLM::train save enabled with empty path\n";
            std::exit(1);
        }
        auto batch_data = std::make_shared<BatchTexts>(Dataload.batch_size, Dataload.context_len);
        auto logits = build(batch_data);
        auto target = Dataload.forward(batch_data, "T");
        auto loss = GraphOperations::SoftMaxCrossEntropy(logits, target, true);
        go.nodes = topological_sort(loss);
        float curr_loss = FLT_MAX;
        for (int batch_idx = 0; batch_idx < num_batches; ++batch_idx)
        {
            *batch_data = Dataload.load_lm_data();
            go.zero_grad();
            const bool log_step = (batch_idx % percent) == 0;
            float new_loss = FLT_MAX;
            if (log_step)
            {
                go.forward(nullptr, true);
                isNan(loss);
                new_loss = ReadValueAt(loss, 0);
                printf("LM Loss: %f | Batch: %i \n", new_loss, batch_idx);
            }
            else go.forward();
            go.backward();
            go.ParameterUpdate(nullptr, false, 1e-4f);
            if (log_step && std::isfinite(new_loss) && curr_loss > new_loss)
            {
                curr_loss = new_loss;
                if (model_save) save(mod_path);
                if (embed_save) embedder.save(embed_path);
            }
        }
        go.clear_graph();
    }

    void save(const str& filename) const
    {
            std::ofstream f(filename, std::ios::binary);
            if (!f) {
                std::cerr << "Error opening file for saving: " << filename << std::endl;
                std::exit(1);
            }
            transformer.save(f);
            proj.save(f);
            f.flush();
            if (!f.good()) {
                std::cerr << "Error writing model file: " << filename << std::endl;
                std::exit(1);
            }
            f.close();
            std::cout << "Model saved successfully to " << filename << "\n";
    
    }

    void load(const str& filename)
    {
            std::ifstream f(filename, std::ios::binary);
            if (!f) {
                std::cerr << "Error opening file for loading: " << filename << std::endl;
                std::exit(1);
            }
            transformer.load(f);
            proj.load(f);
            if (!f.good()) {
                std::cerr << "Error reading model file: " << filename << std::endl;
                std::exit(1);
            }
            f.close();
            std::cout << "Model loaded successfully from " << filename << "\n";
    }
};

int main()
{
    const int MAX_VOCAB_SIZE = 22545;
    const int MAX_BATCH_SIZE = 32;
    const int MAX_CONTEXT_LEN = 1024;
    const int EMBED_DIM = 256;
    const int context_len = 64;
    const int HIDDEN_DIM = 1024;

    const str embed_path = "../best_models/embedding.temp";
    const str model_path = "../best_models/LLM.bin";

    GraphOperations go;
    TextualEmbedding embedder(EMBED_DIM, MAX_BATCH_SIZE, MAX_CONTEXT_LEN, MAX_VOCAB_SIZE, true);
    Text Db = LoadStory("../sherlock");
    Text Database = read_words(Db, 0, Db.size());
    Db.clear();
    embedder.load(embed_path);
    //embedder.updateVocabulary(Database);
    printf("Total Vocabulary Size: %lu | Total Word Count: %lu \n", embedder.Vocabulary.size(), Database.size());

    LLM model(embedder, Database, MAX_BATCH_SIZE, context_len, HIDDEN_DIM);
    model.load(model_path);
    //model.train(1e6, 100,true, model_path, true, embed_path);
    go.ParamCount(model.build(std::make_shared<BatchTexts>(1,1)));
    Timing gen("Model generation");
    gen.start();
    model.generate(embedder.cleanPrompt("sherlock said"), 1000);
    CheckError("Generation");
    gen.end();
}