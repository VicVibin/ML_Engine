#include "transformer.h"
#include "text_loader.h"
#include <cctype>
#include <map>
#include <mutex>

namespace {
size_t configure_flash_shmem(const void* fn, int device, size_t max_optin, size_t requested)
{
    static std::mutex mtx;
    static std::map<std::pair<int, const void*>, size_t> configured;
    constexpr size_t default_limit = 48 * 1024;
    if (requested <= default_limit) return requested;

    std::lock_guard<std::mutex> lock(mtx);
    auto key = std::make_pair(device, fn);
    size_t current = configured.count(key) ? configured[key] : default_limit;
    if (requested <= current) return requested;

    size_t target = std::min(requested, max_optin);
    cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)target);
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        return current;
    }
    configured[key] = target;
    return target;
}

std::vector<int> sample_unique_indices(int total_starts, int batch_size, std::mt19937& gen)
{
    std::unordered_set<int> chosen;
    chosen.reserve((size_t)batch_size * 2);
    std::vector<int> out;
    out.reserve(batch_size);
    for (int j = total_starts - batch_size; j < total_starts; ++j)
    {
        std::uniform_int_distribution<int> d(0, j);
        int t = d(gen);
        int val = chosen.insert(t).second ? t : (chosen.insert(j), j);
        out.push_back(val);
    }
    return out;
}
}

KVCache::KVCache(int max_len, int hidden) : max_len(max_len), hidden(hidden) 
{
    if (max_len <= 0 || hidden <= 0)
    {
        std::cerr << "KVCache requires positive max_len and hidden\n";
        std::exit(1);
    }
    K = GraphOperations::Make("KVCache K", {1,1,max_len, hidden});
    V = GraphOperations::Make("KVCache V", {1,1,max_len, hidden});
}

KVCache::~KVCache() { free(); }

void KVCache::append(const graph& K_new, const graph& V_new, const graph& Q_new)
{
    if (K->dim[2] == 0)
    {
        K->dim[2] = max_len; K->total = (unsigned long long)max_len * hidden;
        V->dim[2] = max_len; V->total = (unsigned long long)max_len * hidden;
    }

    auto write = [this](const graph& cache, const graph& input)
    {
        const int rows = input->dim[2];
        const unsigned long long n = (unsigned long long)rows * hidden;
        const int tpb = THREADSPERBLOCK;
        const int bpg = (n + tpb - 1) / tpb;
        Write<<<bpg,tpb>>>(input->output, cache->output + (size_t)cache->dim[2] * hidden, n);
        cache->dim[2] += rows;
        cache->total = (unsigned long long)cache->dim[2] * hidden;
    };

    K->inputs = Q_new ? std::vector<graph>{K_new, Q_new} : std::vector<graph>{K_new};
    K->forward = [=]()
    {
        if (!K->output || !V->output)
        {
            std::cerr << "Runtime Error: KVCache used after release\n";
            std::exit(1);
        }
        if (K_new->dim[0] != 1 || K_new->dim[1] != 1 || K_new->dim[3] != hidden ||
            V_new->dim[0] != 1 || V_new->dim[1] != 1 || V_new->dim[3] != hidden ||
            K_new->dim[2] <= 0 || K_new->dim[2] != V_new->dim[2] || K->dim[2] != V->dim[2])
        {
            std::cerr << "Runtime Error: KVCache append layout mismatch\n";
            Dimension(K_new); Dimension(V_new); std::exit(1);
        }
        if (K->dim[2] + K_new->dim[2] > max_len)
        {
            std::cout << "Maximum Cache size reached.. any further writes will cause problems, consider increasing cache size at call \n";
            std::exit(1);
        }
        kv_offset = K->dim[2];
        write(K, K_new);
    };

    V->inputs = {V_new, K};
    V->forward = [=]() { write(V, V_new); pos += V_new->dim[2]; };
}

void KVCache::free()
{
    if (K) K->clear();
    if (V) V->clear();
}
void KVCache::reset()
{
    K->dim[2] = 0; V->dim[2] = 0;
    K->total  = 0; V->total  = 0;
    pos = 1;
    kv_offset = 0;
}

str TextualEmbedding::preprocessWord(const str& word)
{
    str word_lower = word;
    size_t dot_pos = word.find_last_of('.');
    if (dot_pos != str::npos && dot_pos == word.length() - 1) { word_lower = word.substr(0, dot_pos); }
    std::transform(word_lower.begin(), word_lower.end(), word_lower.begin(),
        [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
    return word_lower;
}

TextualEmbedding::TextualEmbedding(const int embed_dim, const int batch_size, const int max_c_len, const int max_vocab_size, const bool for_LLM)
: EmbedSpace("EmbedSpace", 1, 1, max_vocab_size, embed_dim), MAX_BATCH_SIZE(batch_size),
  MAX_CONTEXT_LEN(max_c_len), MAX_VOCAB_SIZE(max_vocab_size), embed_dim(embed_dim)
{
    if (embed_dim <= 0 || batch_size <= 0 || max_c_len <= 0 || max_vocab_size <= 0)
    {
        std::cerr << "TextualEmbedding requires positive dimensions\n";
        std::exit(1);
    }
    const size_t key_cap = (size_t)MAX_BATCH_SIZE * (size_t)MAX_CONTEXT_LEN;
    SafeCudaMalloc("Encoder Keys", encoder_keys, key_cap);
    SafeCudaMalloc("Decoder Keys", decoder_keys, key_cap);
    SafeCudaMalloc("Targets Keys",  target_keys, key_cap);

    const unsigned long long bpg = (key_cap + tpb - 1) / tpb;
    fillKernel<<<bpg, tpb>>>(encoder_keys, INT_MIN, key_cap);
    fillKernel<<<bpg, tpb>>>(decoder_keys, INT_MIN, key_cap);
    fillKernel<<<bpg, tpb>>>(target_keys,  INT_MIN, key_cap);
    if (for_LLM) updateVocabulary({"<START>", "<END>", "<UNK>", "<PAD>", "<MASK>"});
}

TextualEmbedding::~TextualEmbedding()
{
    EmbedSpace.clear();
    cudaFree(encoder_keys);
    cudaFree(decoder_keys);
    cudaFree(target_keys);
}

void TextualEmbedding::updateVocabulary(const Text& texts)
{
    for (const auto& word : texts)
    {
        str word_lower = preprocessWord(word);
        if (Vocabulary.find(word_lower) == Vocabulary.end())
        {
            int index = (int)WordSpace.size();
            if (index >= MAX_VOCAB_SIZE)
            {
                std::cout << "Warning: Vocabulary size exceeded maximum limit of " << MAX_VOCAB_SIZE << ". Skipping word: " << word_lower << "\n";
                continue;
            }
            WordSpace[word_lower] = index;
            KeySpace[index] = word_lower;
            Vocabulary.insert(word_lower);
        }
    }
}

int TextualEmbedding::wordKey(const str& raw_word)
{
    const str word_lower = preprocessWord(raw_word);
    if (word_lower == "" || word_lower == " ") return INT_MIN;
    auto it = WordSpace.find(word_lower);
    if (it == WordSpace.end()) it = WordSpace.find("<unk>");
    if (it == WordSpace.end())
    {
        printf("unk token met without unk embedding, update vocabulary of the unk token.. crashing"); exit(1);
    }
    return it->second;
}

void TextualEmbedding::encodeText(const Text& texts, const str key, const int batch_idx)
{
    if (key != "E" && key != "D" && key != "T")
    {
        std::cerr << "Error: TextualEmbedding::encodeText key must be E, D, or T; received " << key << "\n";
        std::exit(1);
    }

    if (batch_idx < 0 || batch_idx >= MAX_BATCH_SIZE)
    {
        std::cerr << "Error: batch_idx " << batch_idx << " out of range [0, " << MAX_BATCH_SIZE << ")\n";
        std::exit(1);
    }
    if ((int)texts.size() > MAX_CONTEXT_LEN)
    {
        std::cerr << "Error: encodeText length " << texts.size() << " exceeds MAX_CONTEXT_LEN " << MAX_CONTEXT_LEN << "\n";
        std::exit(1);
    }

    std::vector<int> row(MAX_CONTEXT_LEN, INT_MIN);
    for (size_t i = 0; i < texts.size(); ++i) row[i] = wordKey(texts[i]);

    int* dst = (key == "E") ? encoder_keys : (key == "D") ? decoder_keys : target_keys;
    CheckCuda(cudaMemcpy(dst + (size_t)batch_idx * MAX_CONTEXT_LEN, row.data(), (size_t)MAX_CONTEXT_LEN * sizeof(int), cudaMemcpyHostToDevice), "encodeText copy");
}

void TextualEmbedding::rencodeText(const Text& texts, const str key, const int batch_idx, const int start_idx)
{
    if (key != "E" && key != "D" && key != "T")
    {
        std::cerr << "Error: TextualEmbedding::rencodeText key must be E, D, or T; received " << key << "\n";
        std::exit(1);
    }

    if (batch_idx < 0 || batch_idx >= MAX_BATCH_SIZE || start_idx < 0 || start_idx >= MAX_CONTEXT_LEN)
    {
        std::cerr << "Error: rencodeText out-of-range batch_idx=" << batch_idx << " start_idx=" << start_idx << "\n";
        std::exit(1);
    }
    if ((size_t)start_idx + texts.size() > (size_t)MAX_CONTEXT_LEN)
    {
        std::cerr << "Error: rencodeText write range exceeds MAX_CONTEXT_LEN " << MAX_CONTEXT_LEN << "\n";
        std::exit(1);
    }

    if (texts.empty()) return;
    std::vector<int> vals(texts.size(), INT_MIN);
    for (size_t i = 0; i < texts.size(); ++i)
    {
        const str word_lower = preprocessWord(texts[i]);
        if (word_lower.empty() || word_lower == " ") { vals[i] = INT_MIN; continue; }
        auto it = WordSpace.find(word_lower);
        if (it == WordSpace.end()) it = WordSpace.find("<unk>");
        vals[i] = (it != WordSpace.end() && it->second >= 0 && it->second < MAX_VOCAB_SIZE) ? it->second : INT_MIN;
    }

    const size_t offset = (size_t)batch_idx * MAX_CONTEXT_LEN + (size_t)start_idx;
    int* dst = (key == "E") ? encoder_keys : (key == "D") ? decoder_keys : target_keys;
    CheckCuda(cudaMemcpy(dst + offset, vals.data(), vals.size() * sizeof(int), cudaMemcpyHostToDevice), "rencodeText copy");
}

void TextualEmbedding::encodeBatch(const BatchText& batch_texts, const str key)
{
    if (key != "E" && key != "D" && key != "T")
    {
        std::cerr << "Error: TextualEmbedding::encodeBatch key must be E, D, or T; received " << key << "\n";
        std::exit(1);
    }
    if ((int)batch_texts.size() > MAX_BATCH_SIZE)
    {
        std::cerr << "Error: encodeBatch size " << batch_texts.size() << " exceeds MAX_BATCH_SIZE " << MAX_BATCH_SIZE << "\n";
        std::exit(1);
    }
    const int batch_size = (int)batch_texts.size();
    std::vector<int> buffer((size_t)batch_size * MAX_CONTEXT_LEN, INT_MIN);
    for (int b = 0; b < batch_size; ++b)
    {
        if ((int)batch_texts[b].size() > MAX_CONTEXT_LEN)
        {
            std::cerr << "Error: encodeBatch row " << b << " length " << batch_texts[b].size() << " exceeds MAX_CONTEXT_LEN " << MAX_CONTEXT_LEN << "\n";
            std::exit(1);
        }
        for (size_t i = 0; i < batch_texts[b].size(); ++i) buffer[(size_t)b * MAX_CONTEXT_LEN + i] = wordKey(batch_texts[b][i]);
    }
    int* dst = (key == "E") ? encoder_keys : (key == "D") ? decoder_keys : target_keys;
    if (!buffer.empty())
        CheckCuda(cudaMemcpy(dst, buffer.data(), buffer.size() * sizeof(int), cudaMemcpyHostToDevice), "encodeBatch copy");
}

void TextualEmbedding::key_forward(const graph& X, const int clen, const str key)
{
    if (key != "E" && key != "D" && key != "T")
    {
        std::cerr << "Error: key_forward key must be E, D, or T; received " << key << "\n";
        std::exit(1);
    }
    if (clen <= 0 || clen > MAX_CONTEXT_LEN || X->dim[0] <= 0 || X->dim[0] > MAX_BATCH_SIZE)
    {
        printf("Dimension Mismatch in key_forward... Received (Batch x Context): (%i, %i), Max: (%i, %i)\n",
               X->dim[0], clen, MAX_BATCH_SIZE, MAX_CONTEXT_LEN);
        Dimension(X); std::exit(1);
    }
    if (X->total != (unsigned long long)X->dim[0] * (unsigned long long)clen)
    {
        printf("Dimension Mismatch in key_forward... Expected total %llu, got %llu\n",
               (unsigned long long)X->dim[0] * clen, (unsigned long long)X->total);
        std::exit(1);
    }
    const unsigned long long bpg = (X->total + tpb - 1) / tpb;
    int* src = (key == "E") ? encoder_keys : (key == "D") ? decoder_keys : target_keys;
    GatherKeys<<<bpg, tpb>>>(X->output, src, clen, MAX_CONTEXT_LEN, X->total);
}

graph TextualEmbedding::forward(std::shared_ptr<BatchText> data, const str key, const int batch, const int row)
{
    if (key != "E" && key != "D" && key != "T")
    {
        std::cerr << "Error: TextualEmbedding::forward key must be E, D, or T; received " << key << "\n";
        std::exit(1);
    }
    
    if (data)
    {
        if(data->empty() || (*data)[0].empty())
        {
            std::cerr << "Error: TextualEmbedding::forward received an empty batch\n";
            std::exit(1);
        }
    }
    else
    {
        if(batch <= 0 || row <= 0)
        {
            std::cerr << "Error: TextualEmbedding::forward received non-positive batch or row\n";
            std::exit(1);
        }
    }

    const int B   = (data) ? (int)data->size() : batch;
    const int C   = (data) ? (int)(*data)[0].size() : row;
    if (B <= 0 || C <= 0 || B > MAX_BATCH_SIZE || C > MAX_CONTEXT_LEN)
    {
        std::cerr << "Error: TextualEmbedding::forward shape (" << B << ", " << C
                  << ") exceeds capacity (" << MAX_BATCH_SIZE << ", " << MAX_CONTEXT_LEN << ")\n";
        std::exit(1);
    }
    const int col = (key != "T") ? embed_dim : (int)Vocabulary.size();
    if (col <= 0)
    {
        std::cerr << "Error: TextualEmbedding::forward requires non-empty vocabulary/embed_dim\n";
        std::exit(1);
    }

    graph node = std::make_shared<NodeBackProp>(key + " Embeddings", B, 1, C, col, 1);
    node->inputs = {};

    int* local_keys = nullptr;
    if (data)
    {
        SafeCudaMalloc("Local Keys", local_keys, (size_t)B * (size_t)C);
        fillKernel<<<((size_t)B * C + tpb - 1) / tpb, tpb>>>(local_keys, INT_MIN, (size_t)B * C);
    }
    int* key_buffer = local_keys ? local_keys : ((key == "E") ? encoder_keys : (key == "D") ? decoder_keys : target_keys);
    const int key_stride = local_keys ? C : MAX_CONTEXT_LEN;
    const int fixed_vocab = col;

    node->forward = [=]()
    {
        if (data)
        {
            if ((int)data->size() > B)
            {
                std::cerr << "Runtime Error: TextualEmbedding batch size " << data->size() << " exceeds node capacity " << B << "\n";
                std::exit(1);
            }
            std::vector<int> buf((size_t)B * C, INT_MIN);
            for (size_t b = 0; b < data->size(); ++b)
            {
                if ((int)(*data)[b].size() > C)
                {
                    std::cerr << "Runtime Error: TextualEmbedding sequence length " << (*data)[b].size() << " exceeds node capacity " << C << "\n";
                    std::exit(1);
                }
                for (size_t i = 0; i < (*data)[b].size(); ++i)
                    buf[b * (size_t)C + i] = wordKey((*data)[b][i]);
            }
            CheckCuda(cudaMemcpy(local_keys, buf.data(), buf.size() * sizeof(int), cudaMemcpyHostToDevice), "TextualEmbedding::forward key upload");
        }
        const unsigned long long bpg = (node->total + tpb - 1) / tpb;
        if (key == "T")
        {
            if ((int)Vocabulary.size() != fixed_vocab)
            {
                std::cerr << "Runtime Error: Vocabulary size changed after target node construction (" << fixed_vocab << " vs " << Vocabulary.size() << ")\n";
                std::exit(1);
            }
            fillKernel<<<bpg, tpb>>>(node->output, 0.0f, node->total);
            const unsigned long long tok_total = (unsigned long long)B * (unsigned long long)C;
            OneHotEmbeddings<<<(tok_total + tpb - 1) / tpb, tpb>>>(node->output, key_buffer, C, key_stride, fixed_vocab, tok_total);
        }
        else
        {
            GatherEmbeddings<<<bpg, tpb>>>(node->output, EmbedSpace.output, key_buffer, C, key_stride, embed_dim, node->total, MAX_VOCAB_SIZE);
        }
    };

    if (key == "E" || key == "D")
    {
        const unsigned long long bpg = (node->total + tpb - 1) / tpb;

        node->backward = [=]()
        {
            const int vocab_now = (int)Vocabulary.size();
            KeyPrepareUpdate<<<bpg, tpb>>>(EmbedSpace.grad, node->grad, key_buffer, C, key_stride, vocab_now, embed_dim, node->total);
        };

        node->params.push_back(&EmbedSpace);
        node->accumulate = [this](double* global_scale){ EmbedSpace.accumulate_grad(global_scale); };
        node->clipnorm   = [this](const double* global_scale){ EmbedSpace.gradnorm(global_scale); };
        node->updateParams = [this](const float lr, const OptimizerType optim, const bool show = false)
        { EmbedSpace.update(lr, optim); if (show) printHeadGPU(EmbedSpace); };
        node->param_count = [this](unsigned long long* num_params){ *num_params += EmbedSpace.total; };
        node->printparams = [this](const bool full)
        { if (!full) printHeadGPU(EmbedSpace); else printGPU(EmbedSpace); };
        node->serious_free = [this](){ EmbedSpace.clear(); };

        node->zero_grad = [=](const bool also_params)
        {
            Zerograd(node);
            if (also_params)
            {
                const unsigned long long elems = (unsigned long long)Vocabulary.size() * (unsigned long long)embed_dim;
                if (elems > 0)
                {
                    const unsigned long long bpg2 = (elems + tpb - 1) / tpb;
                    fillKernel<<<bpg2, tpb>>>(EmbedSpace.grad, 0.0f, elems);
                }
            }
        };
    }
    else
    {
        node->zero_grad = [=](const bool also_params){ Zerograd(node); };
    }

    node->free = [=]()
    {
        if (local_keys) cudaFree(local_keys);
        node->clear();
    };
    return node;
}

void TextualEmbedding::rforward(const graph& X, const str key, const int start_idx)
{
    if (key != "E" && key != "D")
    {
        std::cerr << "Error: TextualEmbedding::rforward key must be E or D; received " << key << "\n";
        std::exit(1);
    }
    if (X->dim[0] != 1 || X->dim[1] != 1 || X->dim[2] > MAX_CONTEXT_LEN || X->dim[3] != embed_dim ||
        start_idx < 0 || start_idx >= X->dim[2] || start_idx >= MAX_CONTEXT_LEN)
    {
        printf("Dimension Mismatch in rforward... Received shape (%i, %i, %i, %i) start_idx=%i (embed_dim=%i, max_c=%i)\n",
               X->dim[0], X->dim[1], X->dim[2], X->dim[3], start_idx, embed_dim, MAX_CONTEXT_LEN);
        std::exit(1);
    }

    const unsigned long long bpg = ((unsigned long long)embed_dim + tpb - 1) / tpb;
    const size_t xOffset = (size_t)start_idx * (size_t)embed_dim;
    int* src = (key == "E") ? encoder_keys : decoder_keys;
    GatherEmbeddings<<<bpg, tpb>>>(X->output + xOffset, EmbedSpace.output, src + start_idx, 1, 1, embed_dim, (unsigned long long)embed_dim, MAX_VOCAB_SIZE);
}

Text TextualEmbedding::cleanPrompt(const str& raw_text) const
{
    return TextProcessor{}.cleanText({raw_text});
}

void TextualEmbedding::load_replace(const str& filepath)
{
    std::ifstream f(filepath, std::ios::binary);
    if (!f.is_open())
    {
        std::cerr << "TextualEmbedding::load_replace — could not open '" << filepath << "'\n";
        return;
    }
    uint32_t magic = 0, version = 0;
    f.read(reinterpret_cast<char*>(&magic),   sizeof(magic));
    f.read(reinterpret_cast<char*>(&version), sizeof(version));

    if (!f.good() || magic != 0x54454D42u)
    {
        std::cerr << "TextualEmbedding::load_replace — bad magic number; not a TEMB file\n";
        return;
    }
    if (version != 1u)
    {
        std::cerr << "TextualEmbedding::load_replace — unsupported version " << version << "\n";
        return;
    }

    int saved_dim = 0, saved_vocab_size = 0;
    f.read(reinterpret_cast<char*>(&saved_dim),        sizeof(saved_dim));
    f.read(reinterpret_cast<char*>(&saved_vocab_size), sizeof(saved_vocab_size));

    if (!f.good() || saved_dim != embed_dim || saved_vocab_size < 0 || saved_vocab_size > 10000000)
    {
        std::cerr << "TextualEmbedding::load_replace — invalid header (dim=" << saved_dim
                  << ", vocab=" << saved_vocab_size << ")\n";
        return;
    }

    struct IndexPair { int local_idx; int saved_idx; };
    std::vector<IndexPair> matches;
    std::vector<bool> seen_saved((size_t)saved_vocab_size, false);
    std::unordered_set<str> seen_words;

    for (int i = 0; i < saved_vocab_size; ++i)
    {
        uint32_t wlen = 0;
        f.read(reinterpret_cast<char*>(&wlen), sizeof(wlen));
        if (!f.good() || wlen > 65536u)
        {
            std::cerr << "TextualEmbedding::load_replace — corrupt word length at entry " << i << "\n";
            return;
        }

        str word(wlen, '\0');
        if (wlen > 0) f.read(word.data(), wlen);

        int saved_idx = 0;
        f.read(reinterpret_cast<char*>(&saved_idx), sizeof(saved_idx));
        if (!f.good() || saved_idx < 0 || saved_idx >= saved_vocab_size || seen_saved[saved_idx] || !seen_words.insert(word).second)
        {
            std::cerr << "TextualEmbedding::load_replace — corrupt vocabulary mapping at entry " << i << "\n";
            return;
        }
        seen_saved[saved_idx] = true;

        auto it = WordSpace.find(word);
        if (it != WordSpace.end() && it->second >= 0 && it->second < MAX_VOCAB_SIZE)
            matches.push_back({ it->second, saved_idx });
    }

    if (matches.empty())
    {
        std::cout << "TextualEmbedding::load_replace — no vocabulary overlap found, nothing updated\n";
        return;
    }

    std::sort(matches.begin(), matches.end(),
              [](const IndexPair& a, const IndexPair& b){ return a.saved_idx < b.saved_idx; });

    std::vector<std::vector<float>> staged_rows;
    staged_rows.reserve(matches.size());
    std::vector<float> row(embed_dim);
    int match_cursor = 0;

    for (int s = 0; s < saved_vocab_size && match_cursor < (int)matches.size(); ++s)
    {
        f.read(reinterpret_cast<char*>(row.data()), (std::streamsize)((size_t)embed_dim * sizeof(float)));
        if (!f.good())
        {
            std::cerr << "TextualEmbedding::load_replace — read error at embedding row " << s << "\n";
            return;
        }

        if (s == matches[match_cursor].saved_idx)
        {
            staged_rows.push_back(row);
            ++match_cursor;
        }
    }

    for (int i = 0; i < match_cursor; ++i)
    {
        const int local_idx = matches[i].local_idx;
        float* dst = EmbedSpace.output + static_cast<size_t>(local_idx) * embed_dim;
        cudaError_t err = cudaMemcpy(dst, staged_rows[i].data(), (size_t)embed_dim * sizeof(float), cudaMemcpyHostToDevice);
        if (err != cudaSuccess)
        {
            std::cerr << "TextualEmbedding::load_replace — cudaMemcpy failed: " << cudaGetErrorString(err) << "\n";
            return;
        }
    }

    if (EmbedSpace.m) cudaMemset(EmbedSpace.m, 0, (size_t)EmbedSpace.fixed_total * sizeof(float));
    if (EmbedSpace.v) cudaMemset(EmbedSpace.v, 0, (size_t)EmbedSpace.fixed_total * sizeof(float));
    EmbedSpace.t = 0;

    std::cout << "TextualEmbedding::load_replace — replaced " << match_cursor
              << "/" << (int)WordSpace.size()
              << " embeddings from '" << filepath << "'\n";
}

void TextualEmbedding::save(const str& filepath) const
{
    std::ofstream f(filepath, std::ios::binary);
    if (!f.is_open())
    {
        std::cerr << "TextualEmbedding::save — could not open '" << filepath << "' for writing\n";
        return;
    }

    const uint32_t MAGIC   = 0x54454D42u;   // "TEMB"
    const uint32_t VERSION = 1u;
    f.write(reinterpret_cast<const char*>(&MAGIC),   sizeof(MAGIC));
    f.write(reinterpret_cast<const char*>(&VERSION), sizeof(VERSION));
    f.write(reinterpret_cast<const char*>(&embed_dim), sizeof(embed_dim));

    const int vocab_size = static_cast<int>(WordSpace.size());
    f.write(reinterpret_cast<const char*>(&vocab_size), sizeof(vocab_size));

    for (const auto& [word, idx] : WordSpace)
    {
        const uint32_t wlen = static_cast<uint32_t>(word.size());
        f.write(reinterpret_cast<const char*>(&wlen), sizeof(wlen));
        f.write(word.data(), wlen);
        f.write(reinterpret_cast<const char*>(&idx), sizeof(idx));
    }

    const size_t embed_bytes = static_cast<size_t>(vocab_size) * embed_dim * sizeof(float);
    std::vector<float> host_embed(static_cast<size_t>(vocab_size) * embed_dim);

    if (embed_bytes > 0)
    {
        cudaError_t err = cudaMemcpy(host_embed.data(), EmbedSpace.output, embed_bytes, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess)
        {
            std::cerr << "TextualEmbedding::save — cudaMemcpy D→H failed: " << cudaGetErrorString(err) << "\n";
            return;
        }
        f.write(reinterpret_cast<const char*>(host_embed.data()), static_cast<std::streamsize>(embed_bytes));
    }

    f.flush();
    if (!f.good())
        std::cerr << "TextualEmbedding::save — write error on '" << filepath << "'\n";
    else
        std::cout << "TextualEmbedding saved: vocab=" << vocab_size
                  << " embed_dim=" << embed_dim << " → '" << filepath << "'\n";
}

void TextualEmbedding::load(const str& filepath)
{
    std::ifstream f(filepath, std::ios::binary);
    if (!f.is_open())
    {
        std::cerr << "TextualEmbedding::load — could not open '" << filepath << "'\n";
        return;
    }

    uint32_t magic = 0, version = 0;
    f.read(reinterpret_cast<char*>(&magic),   sizeof(magic));
    f.read(reinterpret_cast<char*>(&version), sizeof(version));

    if (!f.good() || magic != 0x54454D42u)
    {
        std::cerr << "TextualEmbedding::load — bad magic number; not a TEMB file\n";
        return;
    }
    if (version != 1u)
    {
        std::cerr << "TextualEmbedding::load — unsupported version " << version << "\n";
        return;
    }

    int saved_dim = 0, vocab_size = 0;
    f.read(reinterpret_cast<char*>(&saved_dim),   sizeof(saved_dim));
    f.read(reinterpret_cast<char*>(&vocab_size),  sizeof(vocab_size));

    if (!f.good() || saved_dim != embed_dim || vocab_size < 0 || vocab_size > MAX_VOCAB_SIZE)
    {
        std::cerr << "TextualEmbedding::load — invalid header (dim=" << saved_dim
                  << " vs " << embed_dim << ", vocab=" << vocab_size << " vs max " << MAX_VOCAB_SIZE << ")\n";
        return;
    }

    std::unordered_map<str, int> tmp_word_space;
    std::unordered_map<int, str> tmp_key_space;
    std::unordered_set<str> tmp_vocab;
    std::vector<bool> seen_idx((size_t)vocab_size, false);

    for (int i = 0; i < vocab_size; ++i)
    {
        uint32_t wlen = 0;
        f.read(reinterpret_cast<char*>(&wlen), sizeof(wlen));
        if (!f.good() || wlen > 65536u)
        {
            std::cerr << "TextualEmbedding::load — corrupt word length at entry " << i << "\n";
            return;
        }

        str word(wlen, '\0');
        if (wlen > 0) f.read(word.data(), wlen);

        int idx = 0;
        f.read(reinterpret_cast<char*>(&idx), sizeof(idx));
        if (!f.good() || idx < 0 || idx >= vocab_size || seen_idx[idx] || !tmp_vocab.insert(word).second)
        {
            std::cerr << "TextualEmbedding::load — corrupt or non-dense vocabulary entry at " << i << "\n";
            return;
        }
        seen_idx[idx] = true;
        tmp_word_space[word] = idx;
        tmp_key_space[idx]   = word;
    }

    const size_t embed_bytes = static_cast<size_t>(vocab_size) * embed_dim * sizeof(float);
    std::vector<float> host_embed(static_cast<size_t>(vocab_size) * embed_dim);

    if (embed_bytes > 0)
    {
        f.read(reinterpret_cast<char*>(host_embed.data()), static_cast<std::streamsize>(embed_bytes));
        if (!f.good())
        {
            std::cerr << "TextualEmbedding::load — read error on '" << filepath << "'\n";
            return;
        }

        cudaError_t err = cudaMemcpy(EmbedSpace.output, host_embed.data(), embed_bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess)
        {
            std::cerr << "TextualEmbedding::load — cudaMemcpy H→D failed: " << cudaGetErrorString(err) << "\n";
            return;
        }
    }

    if (EmbedSpace.m) cudaMemset(EmbedSpace.m, 0, (size_t)EmbedSpace.fixed_total * sizeof(float));
    if (EmbedSpace.v) cudaMemset(EmbedSpace.v, 0, (size_t)EmbedSpace.fixed_total * sizeof(float));
    EmbedSpace.t = 0;

    WordSpace  = std::move(tmp_word_space);
    KeySpace   = std::move(tmp_key_space);
    Vocabulary = std::move(tmp_vocab);

    std::cout << "TextualEmbedding loaded: vocab=" << vocab_size
              << " embed_dim=" << embed_dim << " ← '" << filepath << "'\n";
}

DataLoading::DataLoading(TextualEmbedding& embed_ref, const Text& db, const int batch, const int context):
    embedder(embed_ref), Database(db), batch_size(batch), context_len(context), gen(std::random_device{}())
{
    if (batch <= 0 || context <= 0)
    {
        std::cerr << "DataLoading requires positive batch_size and context_len\n";
        std::exit(1);
    }
    if (batch > embedder.MAX_BATCH_SIZE || context + 1 > embedder.MAX_CONTEXT_LEN)
    {
        printf("Cannot load data for batch or context+1 > embedder capacity.. \n");
        printf("Requested (batch, context+1): (%i, %i), Maximum: (%i, %i)\n", batch, context + 1, embedder.MAX_BATCH_SIZE, embedder.MAX_CONTEXT_LEN);
        std::exit(1);
    }
    if ((int)Database.size() <= context)
    {
        printf("Context length must be smaller than your database (windows need context + 1 words).. \n");
        std::exit(1);
    }
    if ((int)Database.size() - context < batch)
    {
        printf("Database only has %i distinct windows of length %i but batch size is %i.. \n",
               (int)Database.size() - context, context + 1, batch);
        std::exit(1);
    }
    dist = std::uniform_int_distribution<int>(0, (int)Database.size() - context - 1);
}

BatchTexts DataLoading::load_data()
{
    BatchTexts batch_data(batch_size, context_len);
    const int total_starts = (int)Database.size() - context_len + 1;
    auto starts = sample_unique_indices(total_starts, batch_size, gen);

    for (int b = 0; b < batch_size; ++b)
    {
        const int start_idx = starts[b];
        batch_data.decoder[b][0] = START_TOKEN;

        for (int i = 0; i < context_len; ++i)
        {
            batch_data.encoder[b][i]     = Database[start_idx + i];
            batch_data.decoder[b][i + 1] = Database[start_idx + i];
            batch_data.target[b][i]      = Database[start_idx + i];
        }
        batch_data.encoder[b][context_len] = END_TOKEN;
        batch_data.target[b][context_len]  = END_TOKEN;
    }
    return batch_data;
}

BatchTexts DataLoading::load_lm_data()
{
    BatchTexts batch_data(batch_size, context_len);
    const int total_starts = (int)Database.size() - context_len;
    auto starts = sample_unique_indices(total_starts, batch_size, gen);

    for (int b = 0; b < batch_size; ++b)
    {
        const int start_idx = starts[b];
        batch_data.decoder[b][0] = START_TOKEN;

        for (int i = 0; i < context_len; ++i)
        {
            batch_data.decoder[b][i + 1] = Database[start_idx + i];
            batch_data.target[b][i]      = Database[start_idx + i];
        }
        batch_data.target[b][context_len] = Database[start_idx + context_len];
    }
    return batch_data;
}

BatchText DataLoading::pure_data()
{
    BatchText batch_data(batch_size, Text(context_len));
    const int total_starts = (int)Database.size() - (context_len - 1) + 1;
    auto starts = sample_unique_indices(std::min((int)Database.size(), total_starts), batch_size, gen);

    for (int b = 0; b < batch_size; ++b)
    {
        const int start_idx = starts[b];
        batch_data[b][0] = START_TOKEN;
        for (int i = 0; i < context_len - 1; ++i) batch_data[b][i + 1] = Database[start_idx + i];
    }
    return batch_data;
}

graph DataLoading::forward(std::shared_ptr<BatchTexts> dataset, const str type)
{
    if (type != "E" && type != "D" && type != "T")
    {
        std::cerr << "Invalid type: " << type << "\n";
        std::exit(1);
    }

    BatchText* field = (type == "E") ? &dataset->encoder
                      : (type == "D") ? &dataset->decoder
                                      : &dataset->target;
    std::shared_ptr<BatchText> data(dataset, field);

    return embedder.forward(data, type);
}

graph DataLoading::forward(std::shared_ptr<BatchText> dataset)
{
    return embedder.forward(dataset, "E");
}

graph DataLoading::key_forward(std::shared_ptr<BatchText> dataset)
{
    if (!dataset || dataset->empty())
    {
        std::cerr << "DataLoading::key_forward received empty dataset\n";
        std::exit(1);
    }
    const int B = (int)dataset->size();
    const int R = context_len;
    graph node = GraphOperations::Make("Word Embeddings", {B,1,1,R});
    node->forward = [=]()
    {
        const BatchText& data = *dataset;
        embedder.encodeBatch(data, "E");
        embedder.key_forward(node, R, "E");
    };
    return node;
}

__global__ void embedder_mask_replace(const float* __restrict__ input, const float* __restrict__ mask, const float* __restrict__ EmbedSpace,
float* __restrict__ output, const unsigned int mask_idx, const unsigned int embed_dim, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= total) return;
    const unsigned long long bc_idx = idx / embed_dim;
    const unsigned long long e_idx = idx % embed_dim;
    const bool is_masked = (mask[bc_idx] != 0.0f);
    output[idx] = is_masked ? EmbedSpace[(size_t)mask_idx * embed_dim + e_idx] : input[idx];
}

__global__ void embedder_mask_replace_backward(const float* __restrict__ grad_out, const float* __restrict__ mask, float* __restrict__ grad_in,
float* __restrict__ embed_grad, const unsigned int mask_idx, const unsigned int embed_dim, const unsigned long long total)
{
    const unsigned long long idx = threadIdx.x + (unsigned long long)blockIdx.x * blockDim.x;
    if (idx >= total) return;
    const unsigned long long bc_idx = idx / embed_dim;
    const unsigned long long e_idx = idx % embed_dim;
    if (mask[bc_idx] != 0.0f) atomicAdd(&embed_grad[(size_t)mask_idx * embed_dim + e_idx], grad_out[idx]);
    else grad_in[idx] += grad_out[idx];
}

graph DataLoading::mask_forward(const graph& X, const graph& mask)
{
    if (X->dim[0] != batch_size || X->dim[2] != context_len || X->dim[3] != embedder.embed_dim)
    {
        printf("Dimension mismatch in compile time masked forward... shape has to be the same as an output encoder\n");
        Dimension(X); std::exit(1);
    }

    if (X->dim[0] != mask->dim[0] || X->dim[1] != mask->dim[1] || X->dim[2] != mask->dim[2] || mask->dim[3] != 1)
    {
        printf("Shape mismatch.. should be (B x C x H x W) and (B x C x H x 1)\n");
        Dimension(X); Dimension(mask); std::exit(1);
    }
    graph node = GraphOperations::like(X, "Masked " + X->op_name);
    node->inputs = {X, mask};
    auto mask_it = embedder.WordSpace.find("<mask>");
    if (mask_it == embedder.WordSpace.end() || mask_it->second < 0 || mask_it->second >= embedder.MAX_VOCAB_SIZE)
    {
        printf("mask_forward: <mask> token is missing from the vocabulary (or out of range)... crashing \n");
        std::exit(1);
    }
    const unsigned int m_idx = (unsigned int)mask_it->second;
    const unsigned int e_dim = (unsigned int)embedder.embed_dim;
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1)/tpb;
    node->forward = [=]()
    {
        if (X->dim[0] != mask->dim[0] || X->dim[1] != mask->dim[1] || X->dim[2] != mask->dim[2] || mask->dim[3] != 1)
        {
            std::cerr << "Runtime Error: mask_forward shape mismatch\n";
            Dimension(X); Dimension(mask); std::exit(1);
        }
        embedder_mask_replace<<<bpg,tpb>>>(X->output, mask->output, embedder.EmbedSpace.output, node->output, m_idx, e_dim, node->total);
    };
    node->backward = [=]()
    {
        embedder_mask_replace_backward<<<bpg,tpb>>>(node->grad, mask->output, X->grad, embedder.EmbedSpace.grad, m_idx, e_dim, node->total);
    };
    return node;
}


MultiHeadAttention::MultiHeadAttention(const int embed_dim, const int hidden, const int num_heads, const str& name) : 
    hidden(hidden), embed_dim(embed_dim), num_heads(num_heads), name(name),
    q(embed_dim, hidden, name + " Query"), k(embed_dim, hidden, name + " Key"),
    v(embed_dim, hidden, name + " Value"), o(hidden, embed_dim, name + " Output")
    {   
        if(num_heads <= 0 || hidden <= 0 || hidden % num_heads != 0)
        {
            printf("Cannot Split MHA because hidden dim: %i is not divisible by num heads: %i\n", hidden, num_heads);
            std::exit(1);
        }
        head_dim = hidden / num_heads;
    } 
void MultiHeadAttention::save(std::ofstream& f) const{q.save(f); k.save(f); v.save(f); o.save(f);}
void MultiHeadAttention::load(std::ifstream& f)      {q.load(f); k.load(f); v.load(f); o.load(f);}
void MultiHeadAttention::old_save(std::ofstream& f) const{q.old_save(f); k.old_save(f); v.old_save(f); o.old_save(f);}
void MultiHeadAttention::old_load(std::ifstream& f)      {q.old_load(f); k.old_load(f); v.old_load(f); o.old_load(f);}
graph MultiHeadAttention::forward(const graph& X, const int* pos, const bool mask) 
{
    auto Q = RTGraphOperations::HeadifytoChannel(RTGraphOperations::RoPE(q.forward(X), pos),num_heads); 
    auto K = RTGraphOperations::HeadifytoChannel(RTGraphOperations::RoPE(k.forward(X), pos),num_heads);
    auto V = RTGraphOperations::HeadifytoChannel(v.forward(X),num_heads); 
    auto scores = RTGraphOperations::BMMABT(Q, K);
    auto scaled_scores = RTGraphOperations::Scale(scores, 1.0f / sqrtf((float)(head_dim))); 
    auto attn_weights = (mask && scaled_scores->dim[2] > 1) ? RTGraphOperations::SOFTMASK(scaled_scores): RTGraphOperations::SOFTMAX(scaled_scores); 
    auto attn_output = RTGraphOperations::BMM(attn_weights, V);
    auto attn_concat = RTGraphOperations::DeHeadify(attn_output);
    auto output = o.forward(attn_concat);  
    output->op_name = "Multi Head Attention Output";
    return output;

} 
graph MultiHeadAttention::cross_forward(const graph& X, const graph& Y, const int* pos) 
{
        auto Q = RTGraphOperations::HeadifytoChannel(RTGraphOperations::RoPE(q.forward(X), pos), num_heads);
        auto K = RTGraphOperations::HeadifytoChannel(RTGraphOperations::RoPE(k.forward(Y)), num_heads);
        auto V = RTGraphOperations::HeadifytoChannel(v.forward(Y), num_heads);
        auto scores = RTGraphOperations::BMMABT(Q, K);
        auto scaled_scores = RTGraphOperations::Scale(scores,1.0f/sqrtf((float)(head_dim)));
        auto attn_weights =  RTGraphOperations::SOFTMAX(scaled_scores); 
        auto attn_output = RTGraphOperations::BMM(attn_weights, V); 
        auto attn_concat = RTGraphOperations::DeHeadify(attn_output);
        auto output = o.forward(attn_concat);
        output->op_name = " Cross MHA Block Output";
        return output;
}
graph MultiHeadAttention::cached_forward(const graph& X_new, KVCache& cache, bool mask)
{ 
        auto Q_new = RTGraphOperations::RoPE(q.forward(X_new), &cache.pos);  
        auto K_new = RTGraphOperations::RoPE(k.forward(X_new), &cache.pos);  
        auto V_new = v.forward(X_new); 
        cache.append(K_new, V_new, Q_new);

        auto scores =  RTGraphOperations::BMMABT(RTGraphOperations::HeadifytoChannel(Q_new, num_heads), RTGraphOperations::HeadifytoChannel(cache.K, num_heads));
        auto scaled  = RTGraphOperations::Scale(scores, 1.0f / sqrtf((float)head_dim));
        auto weights = mask ? RTGraphOperations::SOFTMASK(scaled, 0, &cache.kv_offset) : RTGraphOperations::SOFTMAX(scaled); 
        auto attn_out = RTGraphOperations::BMM(weights, RTGraphOperations::HeadifytoChannel(cache.V, num_heads));
        auto attn_concat = RTGraphOperations::DeHeadify(attn_out);
        auto output = o.forward(attn_concat);
        output->op_name = "MHA Cached Forward";
        return output;
}
graph MultiHeadAttention::cached_cross_forward(const graph& X_new, KVCache& cache, const int* pos)
{
    auto Q_new = RTGraphOperations::RoPE(q.forward(X_new), pos);   
    auto scores = RTGraphOperations::BMMABT(RTGraphOperations::HeadifytoChannel(Q_new, num_heads), RTGraphOperations::HeadifytoChannel(cache.K, num_heads));
    auto scaled  = RTGraphOperations::Scale(scores, 1.0f / sqrtf((float)head_dim));
    auto weights = RTGraphOperations::SOFTMAX(scaled); 
    auto attn_out = RTGraphOperations::BMM(weights, RTGraphOperations::HeadifytoChannel(cache.V, num_heads));
    auto attn_concat = RTGraphOperations::DeHeadify(attn_out);  
    auto output = o.forward(attn_concat); output->op_name = "SHA output";
    return output;
}

FlashAttention::FlashAttention(const int embed_dim, const int hidden, const int num_heads, const str& name) : 
    hidden(hidden), embed_dim(embed_dim), num_heads(num_heads), name(name),
    q(embed_dim, hidden, name + " Query"), k(embed_dim, hidden, name + " Key"),
    v(embed_dim, hidden, name + " Value"), o(hidden, embed_dim, name + " Output")
    {   
        if(num_heads <= 0 || hidden <= 0 || hidden % num_heads != 0)
        {
            printf("Cannot Split FlashAttention because hidden dim: %i is not divisible by num heads: %i\n", hidden, num_heads);
            std::exit(1);
        }
        head_dim = hidden / num_heads;
    } 
void FlashAttention::save(std::ofstream& f) const{q.save(f); k.save(f); v.save(f); o.save(f);}
void FlashAttention::load(std::ifstream& f)      {q.load(f); k.load(f); v.load(f); o.load(f);}
void FlashAttention::old_save(std::ofstream& f) const{q.old_save(f); k.old_save(f); v.old_save(f); o.old_save(f);}
void FlashAttention::old_load(std::ifstream& f)      {q.old_load(f); k.old_load(f); v.old_load(f); o.old_load(f);}
graph FlashAttention::flash(const graph& Q, const graph& K, const graph& V, const bool mask)
{
    const int batch_size = Q->dim[0], num_heads = Q->dim[1], seq_len_q = Q->dim[2], head_dim = Q->dim[3];
    const int seq_len_kv = K->dim[2];
    if (K->dim[0] != batch_size || K->dim[1] != num_heads || K->dim[3] != head_dim ||
        V->dim[0] != batch_size || V->dim[1] != num_heads || V->dim[2] != seq_len_kv || V->dim[3] != head_dim ||
        (mask && seq_len_q != seq_len_kv))
    {
        std::cerr << "FlashAttention error: Q, K, and V dimensions are incompatible.\n";
        std::exit(1);
    }
    if (batch_size <= 0 || num_heads <= 0 || seq_len_q <= 0 || seq_len_kv <= 0 || head_dim <= 0 ||
        num_heads > 65535 || batch_size > 65535)
    {
        std::cerr << "FlashAttention error: invalid or out-of-range launch extents.\n";
        std::exit(1);
    }
    const int d_per_lane = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
    if (d_per_lane > MAX_D_PER_LANE)
    {
        std::cerr << "FlashAttention error: head_dim=" << head_dim << " needs " << d_per_lane
        << " regs/lane, exceeds MAX_D_PER_LANE=" << MAX_D_PER_LANE
        << ". Add a larger template case and recompile.\n";
        std::exit(1);
    }

    FlashAttnKernelFn kernel = nullptr;
    FlashAttnBackwardKernelFn backward_kernel = nullptr;
    dispatch_kernel<MAX_D_PER_LANE>(d_per_lane, kernel);
    dispatch_backward_kernel<MAX_D_PER_LANE>(d_per_lane, backward_kernel);
    if (kernel == nullptr || backward_kernel == nullptr)
    {
        std::cerr << "FlashAttention error: no dispatch case for d_per_lane=" << d_per_lane << "\n";
        std::exit(1);
    }

    auto node = GraphOperations::like(Q, "Flash Attention Output");
    node->inputs = {Q, K, V};

    int device = 0;
    CheckCuda(cudaGetDevice(&device), "FlashAttention cudaGetDevice");
    cudaDeviceProp prop{};
    CheckCuda(cudaGetDeviceProperties(&prop, device), "FlashAttention cudaGetDeviceProperties");
    size_t max_shmem = prop.sharedMemPerBlockOptin > 0 ? (size_t)prop.sharedMemPerBlockOptin : (size_t)prop.sharedMemPerBlock;
    size_t usable = (size_t)(max_shmem * 0.9);

    const int Br = WARPS_PER_BLOCK;
    const size_t bytes_per_kv_row = 2ull * (size_t)head_dim * sizeof(float);
    int Bc = (int)(usable / bytes_per_kv_row);
    Bc = std::max(1, std::min(Bc, seq_len_kv));

    size_t shmem_bytes = 2ull * (size_t)Bc * (size_t)head_dim * sizeof(float);
    const size_t fwd_limit = configure_flash_shmem((const void*)kernel, device, usable, shmem_bytes);
    const size_t bwd_limit = configure_flash_shmem((const void*)backward_kernel, device, usable, shmem_bytes);
    const size_t eff_limit = std::min(fwd_limit, bwd_limit);
    if (shmem_bytes > eff_limit)
    {
        Bc = std::max(1, (int)(eff_limit / bytes_per_kv_row));
        shmem_bytes = 2ull * (size_t)Bc * (size_t)head_dim * sizeof(float);
    }

    const float scale = 1.0f / sqrtf((float)head_dim);
    dim3 grid((seq_len_q + Br - 1) / Br, num_heads, batch_size);
    dim3 block(Br * WARP_SIZE);

    float* L_stats = nullptr;
    SafeCudaMalloc("L_stats", L_stats, (size_t)batch_size * (size_t)num_heads * (size_t)seq_len_q);

    node->forward = [=]()
    {
        kernel<<<grid, block, shmem_bytes, 0>>>(Q->output, K->output, V->output, node->output, L_stats,
        batch_size, num_heads, seq_len_q, seq_len_kv, 0, head_dim, Bc, scale, mask);
    };

    node->backward = [=]() 
    {            
        backward_kernel<<<grid, block, shmem_bytes, 0>>>(Q->output, K->output, V->output, node->output, node->grad, L_stats,
        Q->grad, K->grad, V->grad, batch_size, num_heads, seq_len_q, seq_len_kv, 0, head_dim, Bc, scale, mask);
    };

    node->zero_grad = [=](const bool also_params) { Zerograd(node); };
    node->free = [=]() {
        node->clear();
        if (L_stats) cudaFree(L_stats);
    };

    return node;
}
graph FlashAttention::rtflash(const graph& Q, const graph& K, const graph& V, const bool mask)
{
    const int cap_batch = Q->dim[0], cap_heads = Q->dim[1], cap_seq_q = Q->dim[2], cap_head_dim = Q->dim[3];
    const int cap_seq_kv = K->dim[2];
    if (cap_batch <= 0 || cap_heads <= 0 || cap_seq_q <= 0 || cap_seq_kv <= 0 || cap_head_dim <= 0)
    {
        std::cerr << "FlashAttention rtflash error: non-positive dimensions\n";
        std::exit(1);
    }
    auto node = GraphOperations::like(Q, "Flash Attention Output");
    node->inputs = {Q, K, V};
    const int d_per_lane = (cap_head_dim + WARP_SIZE - 1) / WARP_SIZE;

    if (d_per_lane > MAX_D_PER_LANE)
    {
        std::cerr << "FlashAttention error: head_dim=" << cap_head_dim << " needs " << d_per_lane
        << " regs/lane, exceeds MAX_D_PER_LANE=" << MAX_D_PER_LANE
        << ". Add a larger template case and recompile.\n";
        std::exit(1);
    }

    FlashAttnKernelFn kernel = nullptr;
    FlashAttnBackwardKernelFn backward_kernel = nullptr;
    dispatch_kernel<MAX_D_PER_LANE>(d_per_lane, kernel);
    dispatch_backward_kernel<MAX_D_PER_LANE>(d_per_lane, backward_kernel);
    if (kernel == nullptr || backward_kernel == nullptr)
    {
        std::cerr << "FlashAttention error: no dispatch case for d_per_lane=" << d_per_lane << "\n";
        std::exit(1);
    }

    int device = 0;
    CheckCuda(cudaGetDevice(&device), "FlashAttention rtflash cudaGetDevice");
    cudaDeviceProp prop{};
    CheckCuda(cudaGetDeviceProperties(&prop, device), "FlashAttention rtflash cudaGetDeviceProperties");
    size_t max_shmem = prop.sharedMemPerBlockOptin > 0 ? (size_t)prop.sharedMemPerBlockOptin : (size_t)prop.sharedMemPerBlock;
    size_t usable = (size_t)(max_shmem * 0.9);

    const int Br = WARPS_PER_BLOCK;
    const size_t bytes_per_kv_row = 2ull * (size_t)cap_head_dim * sizeof(float);

    int Bc_cap = (int)(usable / bytes_per_kv_row);
    Bc_cap = std::max(1, std::min(Bc_cap, cap_seq_kv));
    const size_t shmem_bytes_cap = 2ull * (size_t)Bc_cap * (size_t)cap_head_dim * sizeof(float);
    const size_t fwd_limit = configure_flash_shmem((const void*)kernel, device, usable, shmem_bytes_cap);
    const size_t bwd_limit = configure_flash_shmem((const void*)backward_kernel, device, usable, shmem_bytes_cap);
    const size_t eff_usable = std::min(fwd_limit, bwd_limit);

    float* L_stats = nullptr;
    SafeCudaMalloc("L_stats", L_stats, (size_t)cap_batch * (size_t)cap_heads * (size_t)cap_seq_q);

    struct RTLaunch
    {
        int batch_size = 0, num_heads = 0, seq_len_q = 0, seq_len_kv = 0, head_dim = 0, Bc = 0;
        size_t shmem_bytes = 0;
        dim3 grid, block;
        float scale = 0.0f;
    };

    auto rt = std::make_shared<RTLaunch>();

    node->forward = [=]()
    {
        const int batch_size = Q->dim[0], num_heads = Q->dim[1], seq_len_q = Q->dim[2], head_dim = Q->dim[3];
        const int seq_len_kv = K->dim[2];
        if (K->dim[0] != batch_size || K->dim[1] != num_heads || K->dim[3] != head_dim ||
            V->dim[0] != batch_size || V->dim[1] != num_heads || V->dim[2] != seq_len_kv || V->dim[3] != head_dim ||
            (mask && seq_len_q != seq_len_kv))
        {
            Dimension(Q); Dimension(K); Dimension(V);
            std::cerr << "FlashAttention rtflash runtime error: incompatible Q, K, V dimensions.\n";
            std::exit(1);
        }

        if (batch_size <= 0 || num_heads <= 0 || seq_len_q <= 0 || seq_len_kv <= 0 ||
            batch_size > cap_batch || num_heads > cap_heads || seq_len_q > cap_seq_q ||
            seq_len_kv > cap_seq_kv || head_dim != cap_head_dim)
        {
            printf("Runtime Error: rtflash invalid or exceeded allocated capacity (cap b=%d h=%d sq=%d skv=%d d=%d | got b=%d h=%d sq=%d skv=%d d=%d)\n",
            cap_batch, cap_heads, cap_seq_q, cap_seq_kv, cap_head_dim, batch_size, num_heads, seq_len_q, seq_len_kv, head_dim);
            std::exit(1);
        }
        if (num_heads > 65535 || batch_size > 65535)
        {
            std::cerr << "Runtime Error: rtflash batch or heads exceeds gridDim limit (65535)\n";
            std::exit(1);
        }

        node->dim[0] = batch_size; node->dim[1] = num_heads; node->dim[2] = seq_len_q; node->dim[3] = head_dim;
        node->total = (unsigned long long)batch_size * (unsigned long long)num_heads * (unsigned long long)seq_len_q * (unsigned long long)head_dim;

        int Bc = (int)(eff_usable / bytes_per_kv_row);
        Bc = std::max(1, std::min(Bc, seq_len_kv));
        const size_t shmem_bytes = 2ull * (size_t)Bc * (size_t)head_dim * sizeof(float);
        const float scale = 1.0f / sqrtf((float)head_dim);
        dim3 grid((seq_len_q + Br - 1) / Br, num_heads, batch_size);
        dim3 block(Br * WARP_SIZE);

        rt->batch_size = batch_size; rt->num_heads = num_heads; rt->seq_len_q = seq_len_q; rt->seq_len_kv = seq_len_kv;
        rt->head_dim = head_dim; rt->Bc = Bc; rt->shmem_bytes = shmem_bytes; rt->grid = grid; rt->block = block; rt->scale = scale;

        kernel<<<grid, block, shmem_bytes, 0>>>(Q->output, K->output, V->output, node->output, L_stats,
        batch_size, num_heads, seq_len_q, seq_len_kv, 0, head_dim, Bc, scale, mask);
    };

    node->backward = [=]()
    {
        backward_kernel<<<rt->grid, rt->block, rt->shmem_bytes, 0>>>(
        Q->output, K->output, V->output, node->output, node->grad, L_stats,
        Q->grad, K->grad, V->grad, rt->batch_size, rt->num_heads, rt->seq_len_q, rt->seq_len_kv, 0, rt->head_dim, rt->Bc, rt->scale, mask);
    };

    node->zero_grad = [=](const bool also_params) { Zerograd(node); };
    node->free = [=]()
    {
        node->clear();
        if (L_stats) cudaFree(L_stats);
    };

    return node;
}
graph FlashAttention::rtflash_kv(const graph& Q, const graph& K, const graph& V, const bool mask, int kv_offset_override)
{
    const int cap_batch = Q->dim[0], cap_heads = Q->dim[1], cap_seq_q = Q->dim[2], cap_head_dim = Q->dim[3];
    const int cap_seq_kv = K->dim[2];
    if (cap_batch <= 0 || cap_heads <= 0 || cap_seq_q <= 0 || cap_seq_kv <= 0 || cap_head_dim <= 0)
    {
        std::cerr << "FlashAttention rtflash_kv error: non-positive dimensions\n";
        std::exit(1);
    }

    auto node = GraphOperations::like(Q, "Flash Attention (KV Cache) Output");
    node->inputs = {Q, K, V};
    const int d_per_lane = (cap_head_dim + WARP_SIZE - 1) / WARP_SIZE;

    if (d_per_lane > MAX_D_PER_LANE)
    {
        std::cerr << "FlashAttention error: head_dim=" << cap_head_dim << " needs " << d_per_lane
                   << " regs/lane, exceeds MAX_D_PER_LANE=" << MAX_D_PER_LANE
                   << ". Add a larger template case and recompile.\n";
        std::exit(1);
    }

    FlashAttnKernelFn kernel = nullptr;
    dispatch_kernel<MAX_D_PER_LANE>(d_per_lane, kernel);
    if (kernel == nullptr)
    {
        std::cerr << "FlashAttention error: no dispatch case for d_per_lane=" << d_per_lane << "\n";
        std::exit(1);
    }

    int device = 0;
    CheckCuda(cudaGetDevice(&device), "FlashAttention rtflash_kv cudaGetDevice");
    cudaDeviceProp prop{};
    CheckCuda(cudaGetDeviceProperties(&prop, device), "FlashAttention rtflash_kv cudaGetDeviceProperties");
    size_t max_shmem = prop.sharedMemPerBlockOptin > 0 ? (size_t)prop.sharedMemPerBlockOptin : (size_t)prop.sharedMemPerBlock;
    size_t usable = (size_t)(max_shmem * 0.9);

    const int Br = WARPS_PER_BLOCK;
    const size_t bytes_per_kv_row = 2ull * (size_t)cap_head_dim * sizeof(float);

    int Bc_cap = (int)(usable / bytes_per_kv_row);
    Bc_cap = std::max(1, std::min(Bc_cap, cap_seq_kv));
    const size_t shmem_bytes_cap = 2ull * (size_t)Bc_cap * (size_t)cap_head_dim * sizeof(float);
    const size_t eff_usable = configure_flash_shmem((const void*)kernel, device, usable, shmem_bytes_cap);

    node->forward = [=]()
    {
        const int batch_size = Q->dim[0], num_heads = Q->dim[1], head_dim = Q->dim[3];
        const int seq_len_q  = Q->dim[2];
        const int seq_len_kv = K->dim[2];

        if (seq_len_q <= 0 || seq_len_kv <= 0 ||
            K->dim[0] != batch_size || K->dim[1] != num_heads || K->dim[3] != head_dim ||
            V->dim[0] != batch_size || V->dim[1] != num_heads || V->dim[2] != seq_len_kv || V->dim[3] != head_dim)
        {
            std::cerr << "FlashAttention rtflash_kv runtime error: K and V must match Q's batch/heads/head_dim, "
                       << "and K/V must share the same positive seq_len.\n";
            std::exit(1);
        }
        if (batch_size > cap_batch || num_heads > cap_heads || seq_len_q > cap_seq_q ||
            seq_len_kv > cap_seq_kv || head_dim != cap_head_dim)
        {
            printf("Runtime Error: rtflash_kv exceeded allocated capacity "
                   "(cap b=%d h=%d sq=%d skv=%d d=%d | got b=%d h=%d sq=%d skv=%d d=%d)\n",
                   cap_batch, cap_heads, cap_seq_q, cap_seq_kv, cap_head_dim,
                   batch_size, num_heads, seq_len_q, seq_len_kv, head_dim);
            std::exit(1);
        }
        if (num_heads > 65535 || batch_size > 65535)
        {
            std::cerr << "Runtime Error: rtflash_kv batch or heads exceeds gridDim limit (65535)\n";
            std::exit(1);
        }

        const int kv_offset = (kv_offset_override >= 0) ? kv_offset_override : (mask ? (seq_len_kv - seq_len_q) : 0);
        if (mask && kv_offset < 0)
        {
            std::cerr << "FlashAttention rtflash_kv runtime error: kv cache length (" << seq_len_kv
                       << ") is shorter than the query block (" << seq_len_q << ").\n";
            std::exit(1);
        }

        node->dim[0] = batch_size; node->dim[1] = num_heads; node->dim[2] = seq_len_q; node->dim[3] = head_dim;
        node->total = (unsigned long long)batch_size * (unsigned long long)num_heads * (unsigned long long)seq_len_q * (unsigned long long)head_dim;

        int Bc = (int)(eff_usable / bytes_per_kv_row);
        Bc = std::max(1, std::min(Bc, seq_len_kv));
        const size_t shmem_bytes = 2ull * (size_t)Bc * (size_t)head_dim * sizeof(float);
        const float scale = 1.0f / sqrtf((float)head_dim);
        dim3 grid((seq_len_q + Br - 1) / Br, num_heads, batch_size);
        dim3 block(Br * WARP_SIZE);

        kernel<<<grid, block, shmem_bytes, 0>>>(Q->output, K->output, V->output, node->output, nullptr,
            batch_size, num_heads, seq_len_q, seq_len_kv, kv_offset, head_dim, Bc, scale, mask);
    };

    node->backward = [=]()
    {
        std::cerr << "Error: FlashAttention::rtflash_kv is inference-only and does not support backward()\n";
        std::exit(1);
    };
    node->zero_grad = [=](const bool also_params) { Zerograd(node); };
    node->free = [=]() { node->clear(); };

    return node;
}

graph FlashAttention::forward(const graph& X, const int* pos, const bool mask) 
{
    const int rope_period = per_head_rope ? head_dim : 0;
    auto Q = RTGraphOperations::HeadifytoChannel(RTGraphOperations::RoPE(q.forward(X), pos, rope_period),num_heads); 
    auto K = RTGraphOperations::HeadifytoChannel(RTGraphOperations::RoPE(k.forward(X), pos, rope_period),num_heads);
    auto V = RTGraphOperations::HeadifytoChannel(v.forward(X),num_heads); 
    auto attn_output = rtflash(Q, K, V, mask);
    auto attn_concat = RTGraphOperations::DeHeadify(attn_output);
    auto output = o.forward(attn_concat);  
    output->op_name = "Multi Head Attention Output";
    return output;

} 
graph FlashAttention::cross_forward(const graph& X, const graph& Y, const int* pos) 
{
    const int rope_period = per_head_rope ? head_dim : 0;
    auto Q = RTGraphOperations::HeadifytoChannel(RTGraphOperations::RoPE(q.forward(X), pos, rope_period), num_heads);
    auto K = RTGraphOperations::HeadifytoChannel(RTGraphOperations::RoPE(k.forward(Y), nullptr, rope_period), num_heads);
    auto V = RTGraphOperations::HeadifytoChannel(v.forward(Y), num_heads);
    auto attn_output = rtflash(Q, K, V, false);
    auto attn_concat = RTGraphOperations::DeHeadify(attn_output);
    auto output = o.forward(attn_concat);
    output->op_name = " Cross MHA Block Output";
    return output;
}
graph FlashAttention::cached_forward(const graph& X_new, KVCache& cache, bool mask)
{ 
    const int rope_period = per_head_rope ? head_dim : 0;
    auto Q = RTGraphOperations::RoPE(q.forward(X_new), &cache.pos, rope_period);
    auto K = RTGraphOperations::RoPE(k.forward(X_new), &cache.pos, rope_period);  
    auto V = v.forward(X_new); 
    cache.append(K, V, Q);

    auto Q_new = RTGraphOperations::HeadifytoChannel(Q, num_heads); 
    auto K_new = RTGraphOperations::HeadifytoChannel(cache.K, num_heads);
    auto V_new = RTGraphOperations::HeadifytoChannel(cache.V, num_heads);

    auto attn_out = rtflash_kv(Q_new, K_new, V_new, mask, -1);
    auto attn_concat = RTGraphOperations::DeHeadify(attn_out);
    auto output = o.forward(attn_concat);
    output->op_name = "MHA Cached Forward";
    return output;
}
graph FlashAttention::cached_cross_forward(const graph& X_new, KVCache& cache, const int* pos)
{
    const int rope_period = per_head_rope ? head_dim : 0;
    auto Q_new = RTGraphOperations::HeadifytoChannel(RTGraphOperations::RoPE(q.forward(X_new), pos, rope_period), num_heads);
    auto K_new = RTGraphOperations::HeadifytoChannel(cache.K, num_heads);
    auto V_new = RTGraphOperations::HeadifytoChannel(cache.V, num_heads);
    auto attn_out = rtflash_kv(Q_new, K_new, V_new, false, 0);
    auto attn_concat = RTGraphOperations::DeHeadify(attn_out);  
    auto output = o.forward(attn_concat); output->op_name = "SHA output";
    return output;
}

FixedFlashAttention::FixedFlashAttention(const int embed_dim, const int hidden, const int num_heads, const str& name) : 
    hidden(hidden), embed_dim(embed_dim), num_heads(num_heads), name(name),
    q(embed_dim, hidden, name + " Query"), k(embed_dim, hidden, name + " Key"),
    v(embed_dim, hidden, name + " Value"), o(hidden, embed_dim, name + " Output")
    {   
        if(num_heads <= 0 || hidden <= 0 || hidden % num_heads != 0)
        {
            printf("Cannot Split FixedFlashAttention because hidden dim: %i is not divisible by num heads: %i\n", hidden, num_heads);
            std::exit(1);
        }
        head_dim = hidden / num_heads;
    } 
void FixedFlashAttention::save(std::ofstream& f) const{q.save(f); k.save(f); v.save(f); o.save(f);}
void FixedFlashAttention::load(std::ifstream& f)      {q.load(f); k.load(f); v.load(f); o.load(f);}
void FixedFlashAttention::old_save(std::ofstream& f) const{q.old_save(f); k.old_save(f); v.old_save(f); o.old_save(f);}
void FixedFlashAttention::old_load(std::ifstream& f)      {q.old_load(f); k.old_load(f); v.old_load(f); o.old_load(f);}
graph FixedFlashAttention::flash(const graph& Q, const graph& K, const graph& V, const bool mask)
{
    const int batch_size = Q->dim[0], num_heads = Q->dim[1], seq_len_q = Q->dim[2], head_dim = Q->dim[3];
    const int seq_len_kv = K->dim[2];
    if (K->dim[0] != batch_size || K->dim[1] != num_heads || K->dim[3] != head_dim ||
        V->dim[0] != batch_size || V->dim[1] != num_heads || V->dim[2] != seq_len_kv || V->dim[3] != head_dim ||
        (mask && seq_len_q != seq_len_kv))
    {
        std::cerr << "FlashAttention error: Q, K, and V dimensions are incompatible.\n";
        std::exit(1);
    }
    if (batch_size <= 0 || num_heads <= 0 || seq_len_q <= 0 || seq_len_kv <= 0 || head_dim <= 0 ||
        num_heads > 65535 || batch_size > 65535)
    {
        std::cerr << "FlashAttention error: invalid or out-of-range launch extents.\n";
        std::exit(1);
    }
    const int d_per_lane = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
    if (d_per_lane > MAX_D_PER_LANE)
    {
        std::cerr << "FlashAttention error: head_dim=" << head_dim << " needs " << d_per_lane
        << " regs/lane, exceeds MAX_D_PER_LANE=" << MAX_D_PER_LANE
        << ". Add a larger template case and recompile.\n";
        std::exit(1);
    }

    FlashAttnKernelFn kernel = nullptr;
    FlashAttnBackwardKernelFn backward_kernel = nullptr;
    dispatch_kernel<MAX_D_PER_LANE>(d_per_lane, kernel);
    dispatch_backward_kernel<MAX_D_PER_LANE>(d_per_lane, backward_kernel);
    if (kernel == nullptr || backward_kernel == nullptr)
    {
        std::cerr << "FlashAttention error: no dispatch case for d_per_lane=" << d_per_lane << "\n";
        std::exit(1);
    }

    auto node = GraphOperations::like(Q, "Flash Attention Output");
    node->inputs = {Q, K, V};

    int device = 0;
    CheckCuda(cudaGetDevice(&device), "FixedFlashAttention cudaGetDevice");
    cudaDeviceProp prop{};
    CheckCuda(cudaGetDeviceProperties(&prop, device), "FixedFlashAttention cudaGetDeviceProperties");
    size_t max_shmem = prop.sharedMemPerBlockOptin > 0 ? (size_t)prop.sharedMemPerBlockOptin : (size_t)prop.sharedMemPerBlock;
    size_t usable = (size_t)(max_shmem * 0.9);

    const int Br = WARPS_PER_BLOCK;
    const size_t bytes_per_kv_row = 2ull * (size_t)head_dim * sizeof(float);
    int Bc = (int)(usable / bytes_per_kv_row);
    Bc = std::max(1, std::min(Bc, seq_len_kv));

    size_t shmem_bytes = 2ull * (size_t)Bc * (size_t)head_dim * sizeof(float);
    const size_t fwd_limit = configure_flash_shmem((const void*)kernel, device, usable, shmem_bytes);
    const size_t bwd_limit = configure_flash_shmem((const void*)backward_kernel, device, usable, shmem_bytes);
    const size_t eff_limit = std::min(fwd_limit, bwd_limit);
    if (shmem_bytes > eff_limit)
    {
        Bc = std::max(1, (int)(eff_limit / bytes_per_kv_row));
        shmem_bytes = 2ull * (size_t)Bc * (size_t)head_dim * sizeof(float);
    }

    const float scale = 1.0f / sqrtf((float)head_dim);
    dim3 grid((seq_len_q + Br - 1) / Br, num_heads, batch_size);
    dim3 block(Br * WARP_SIZE);

    float* L_stats = nullptr;
    SafeCudaMalloc("L_stats", L_stats, (size_t)batch_size * (size_t)num_heads * (size_t)seq_len_q);

    node->forward = [=]()
    {
        kernel<<<grid, block, shmem_bytes, 0>>>(Q->output, K->output, V->output, node->output, L_stats,
        batch_size, num_heads, seq_len_q, seq_len_kv, 0, head_dim, Bc, scale, mask);
    };

    node->backward = [=]() 
    {            
        backward_kernel<<<grid, block, shmem_bytes, 0>>>(Q->output, K->output, V->output, node->output, node->grad, L_stats,
        Q->grad, K->grad, V->grad, batch_size, num_heads, seq_len_q, seq_len_kv, 0, head_dim, Bc, scale, mask);
    };

    node->zero_grad = [=](const bool also_params) { Zerograd(node); };
    node->free = [=]() {
        node->clear();
        if (L_stats) cudaFree(L_stats);
    };

    return node;
}
graph FixedFlashAttention::forward(const graph& X, const bool mask) 
{
    const int rope_period = per_head_rope ? head_dim : 0;
    auto Q = GraphOperations::HeadifytoChannel(GraphOperations::RoPE(q.forward(X), nullptr, rope_period),num_heads); 
    auto K = GraphOperations::HeadifytoChannel(GraphOperations::RoPE(k.forward(X), nullptr, rope_period),num_heads);
    auto V = GraphOperations::HeadifytoChannel(v.forward(X),num_heads); 
    auto attn_output = flash(Q, K, V, mask);
    auto attn_concat = GraphOperations::DeHeadify(attn_output);
    auto output = o.forward(attn_concat);  
    output->op_name = "Multi Head Attention Output";
    return output;
} 
