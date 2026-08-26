#pragma once
#include "rtengine.h"

using Text = std::vector<str>;
using BatchText = std::vector<Text>;

struct BatchTexts
{
    BatchText encoder;
    BatchText decoder;
    BatchText target;
    BatchTexts(int batch_size,int clen):encoder(batch_size,Text(clen+1)),decoder(batch_size,Text(clen+1)),target(batch_size,Text(clen+1)){}
};

struct KVCache 
{
    graph K;        // [max_len, hidden]
    graph V;        // [max_len, hidden]
    int max_len;
    int hidden;
    KVCache(int max_len, int hidden);
    void reset();
    void free();
};

class TextualEmbedding
{
public:
    /*
    Parameters:
    1.) embed_dim: dimension of each word embedding
    2.) batch_size: maximum batch size for input text
    3.) max_c_len: maximum context length (number of words in each input text)
    4.) max_vocab_size: maximum vocabulary size (number of unique words in the vocabulary
    */
    std::random_device rd;
    float* EmbedSpace;      // GPU embedding memory space [MAX_VOCAB_SIZE x embed_dim]
    int* encoder_keys;      // GPU word index mapping to the embedding: [MAX_BATCH_SIZE x MAX_CONTEXT_LEN], changes each epoch
    int* decoder_keys;      // GPU word index mapping to the embedding: [MAX_BATCH_SIZE x MAX_CONTEXT_LEN], changes each epoch
    int* target_keys;       // GPU word index mapping to the embedding: [MAX_BATCH_SIZE x MAX_CONTEXT_LEN], changes each epoch
    Text input_text;        // Current input text batch
    std::unordered_map<str, int> WordSpace; // CPU word to key mapping
    std::unordered_map<int, str> KeySpace;  // CPU key to word mapping
    std::unordered_set<str> Vocabulary;     // Total set of all unique words which the index is the key
    const int MAX_BATCH_SIZE, MAX_CONTEXT_LEN, MAX_VOCAB_SIZE;
    const int embed_dim;
    const int tpb = THREADSPERBLOCK; 
    
private:
    str preprocessWord(const str& word);
public:
    TextualEmbedding(const int embed_dim, const int batch_size=128, const int max_c_len=64, const int max_vocab_size=10000, const bool for_LLM=false);
    ~TextualEmbedding();
    void updateVocabulary(const Text& texts);
    void encodeText(const Text& texts, const str key, const int batch_idx = 0);
    void rencodeText(const Text& texts,const str key, const int batch_idx = 0, const int start_idx = 0);
    void encodeBatch(const BatchText&  batch_texts, const str key);
    void key_forward(const graph& X, const str key);
    void forward(const graph& X, const str key);
    void rforward(const graph&X, const str key, const int start_idx = 0);
    void EmbeddingUpdate(const graph&X, const str key, const float lr = LEARNING_RATE);
    Text cleanPrompt(const str& raw_text) const;
    void save(const str& filepath) const;
    void load(const str& filepath);
    void load_replace(const str& filepath);
};

class DataLoading
{
private:
    TextualEmbedding& embedder;
    const Text& Database;
    std::mt19937 gen;
    std::uniform_int_distribution<int> dist;
    std::unordered_set<int> used_indices; 
    const str START_TOKEN = "<START>";
    const str END_TOKEN = "<END>";
    const str PAD_TOKEN = "<PAD>";
    const str UNK_TOKEN = "<UNK>";
    const str MASK_TOKEN = "<MASK>";


public:
    const int batch_size;
    const int context_len;
    DataLoading(TextualEmbedding& embed_ref, const Text& db, const int batch, const int context);
    BatchTexts load_data();
    BatchTexts load_lm_data();
    BatchText pure_data();
    graph forward(std::shared_ptr<BatchTexts> dataset, const str type = "E");
    graph forward(std::shared_ptr<BatchText> dataset);
    graph key_forward(std::shared_ptr<BatchText> dataset);
};

class MultiHeadAttention
{
public:
    const int embed_dim;
    const int hidden;
    const int num_heads;
    int head_dim;
    str name;
    RTLinear q, k, v, o;

    MultiHeadAttention(const int embed_dim, const int hidden, const int num_heads, const str& name = "MultiHeadAttention"); 
    void save(std::ofstream& f) const;
    void load(std::ifstream& f);

    graph forward(const graph& X, const int* pos = nullptr, const bool mask = false); 
    graph cross_forward(const graph& X, const graph& Y, const int* pos = nullptr);
    graph cached_forward(const graph& X_new, KVCache&cache, const int* pos = nullptr, bool mask = true);
    graph cached_cross_forward(const graph& X_new, KVCache& cache, const int* pos = nullptr);
};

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

class LLM
{
private:
    GraphOperations go;
    const int embed_dim;
    TextualEmbedding& embedder;
    DataLoading Dataload;
    MultiHeadAttention T1, T2, T3;
    TimeBlock fc1, fc2;
    RTLinear proj;
    int num_heads;
 
public:
    LLM(TextualEmbedding& embed, const Text& Database, int batch, int clen, int hidden_dim=128, int num_heads=8);
    std::tuple<graph, graph, graph> build_train(std::shared_ptr<BatchTexts> data);
    void generate(const Text& prompt, const int max_len = 0);
    void train(const int num_batches, const int percent = 1, const bool model_save = true, const str mod_path = "../LLM.bin",
    const bool embed_save = true, const str embed_path = "../embedding.temp");

    // Decoder-only ("DLM") path: no encoder, no cross-attention, pure causal self-attention
    // next-token continuation over T2/fc2/proj — see plan notes for why this exists alongside
    // the seq2seq path above instead of replacing it.
    std::tuple<graph, graph> build_train_lm(std::shared_ptr<BatchTexts> data);
    void generate_lm(const Text& prompt, const int max_len = 0);
    void train_lm(const int num_batches, const int percent = 1, const bool model_save = true, const str mod_path = "../LLM_lm.bin",
    const bool embed_save = true, const str embed_path = "../embedding_lm.temp");

    void save(const str& filename) const;
    void load(const str& filename);
};

