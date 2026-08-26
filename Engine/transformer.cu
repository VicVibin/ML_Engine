#include "transformer.h"
#include "text_loader.h"

void AppendKV(const graph& cache, const graph& input, const int max_len)
{
    cache->inputs = {input};
    cache->forward = [=]()
    {
        const unsigned int d2 = cache->dim[2], d3 = cache->dim[3];
        const unsigned int offset = d2 * d3; 
        const int tpb = THREADSPERBLOCK;
        const int bpg = (d3+tpb-1)/tpb;
        if(cache->dim[2] >= max_len)
        {
            std::cout << "Maximum Cache size reached.. any further writes will cause problems, consider increasing cache size at call \n";
            std::exit(1);
        }
        Write<<<bpg,tpb>>>(input->output, cache->output + offset, d3);
        cache->dim[2] += input->dim[2];
        dim_equate(cache, cache);
    };
}

KVCache::KVCache(int max_len, int hidden) : max_len(max_len), hidden(hidden) 
{
    K = GraphOperations::Make("KVCache K", {1,1,max_len, hidden});
    V = GraphOperations::Make("KVCache V", {1,1,max_len, hidden});
}

void KVCache::free(){K->clear();V->clear();}
void KVCache::reset()
{
    K->dim[2] = 0; V->dim[2] = 0;
    K->total  = 0; V->total  = 0;
}

str TextualEmbedding::preprocessWord(const str& word)
{
        str word_lower = word;
        size_t dot_pos = word.find_last_of('.');
        if (dot_pos != str::npos && dot_pos == word.length() - 1) {word_lower = word.substr(0, dot_pos);}
        std::transform(word_lower.begin(), word_lower.end(),word_lower.begin(), ::tolower);
        
        return word_lower;
};

TextualEmbedding::TextualEmbedding(const int embed_dim, const int batch_size, const int max_c_len, const int max_vocab_size, const bool for_LLM)
    : MAX_BATCH_SIZE(batch_size), MAX_CONTEXT_LEN(max_c_len), MAX_VOCAB_SIZE(max_vocab_size), embed_dim(embed_dim)
{
        const uint64_t seed =  ((uint64_t)rd() << 32) | rd();

        SafeCudaMalloc("EmbedSpace", EmbedSpace, MAX_VOCAB_SIZE * embed_dim);
        SafeCudaMalloc("Encoder Keys", encoder_keys, MAX_BATCH_SIZE * MAX_CONTEXT_LEN);
        SafeCudaMalloc("Decoder Keys", decoder_keys, MAX_BATCH_SIZE * MAX_CONTEXT_LEN);
        SafeCudaMalloc("Targets Keys",  target_keys, MAX_BATCH_SIZE * MAX_CONTEXT_LEN);

        GaussianNoise<<<(embed_dim  * MAX_VOCAB_SIZE+tpb-1)/tpb, tpb>>>(EmbedSpace, 0.f, 1.f, embed_dim * MAX_VOCAB_SIZE, seed);
        fillKernel<<<(MAX_BATCH_SIZE*MAX_CONTEXT_LEN+tpb-1)/tpb, tpb>>>(encoder_keys, INT_MIN, MAX_BATCH_SIZE * MAX_CONTEXT_LEN);
        fillKernel<<<(MAX_BATCH_SIZE*MAX_CONTEXT_LEN+tpb-1)/tpb, tpb>>>(decoder_keys, INT_MIN, MAX_BATCH_SIZE * MAX_CONTEXT_LEN);
        fillKernel<<<(MAX_BATCH_SIZE*MAX_CONTEXT_LEN+tpb-1)/tpb, tpb>>>(target_keys,  INT_MIN, MAX_BATCH_SIZE * MAX_CONTEXT_LEN);
        if (for_LLM) updateVocabulary({"<START>", "<END>", "<UNK>", "<PAD>", "<MASK>"});
};

TextualEmbedding::~TextualEmbedding()
{
    cudaFree(EmbedSpace);
    cudaFree(encoder_keys);
    cudaFree(decoder_keys);
    cudaFree(target_keys);
}

void TextualEmbedding::updateVocabulary(const Text& texts)
{       
        /*
        @author Updates the vocabulary with new words from the input texts. 
        If new words are added, their embeddings are initialized with Gaussian noise.
        */
        std::vector<int> new_indices;
        for(const auto& word : texts) 
        {
            str word_lower = preprocessWord(word);
            if (Vocabulary.find(word_lower) == Vocabulary.end()) {
            int index = WordSpace.size();
            if(index >= MAX_VOCAB_SIZE) 
            {
            std::cout << "Warning: Vocabulary size exceeded maximum limit of "<< MAX_VOCAB_SIZE << ". Skipping word: " << word_lower << "\n";
            continue;
            }

            WordSpace[word_lower] = index;
            KeySpace[index] = word_lower;
            Vocabulary.insert(word_lower);
            new_indices.push_back(index);
        }}
             
};
    
void TextualEmbedding::encodeText(const Text& texts,const str key, const int batch_idx)
{
    /*
    @author Encodes a single text input into its corresponding indices in the embedding space.
    The encoded indices are stored in the keys tensor at the position corresponding to the batch index.
    */
    if(key != "E" && key != "D" && key !="T")
    {
        std::cout << "Warning... Input to TextualEmbedding text encoder MUST be either E D or T... received " << key << " which is invalid \n";
        std::cout << "Failed to Embed and X will be all initial values (most likely 0s) \n";
    }

    if(batch_idx >= MAX_BATCH_SIZE) 
    {
        std::cout << "Error: batch_idx " << batch_idx << " exceeds MAX_BATCH_SIZE " << MAX_BATCH_SIZE << "\n";
        return;
    }
    
    const int offset = batch_idx * MAX_CONTEXT_LEN;
    if (key == "E") fillKernel<<<(MAX_CONTEXT_LEN+tpb-1)/tpb, tpb>>>(encoder_keys + offset, INT_MIN, MAX_CONTEXT_LEN);
    if (key == "D") fillKernel<<<(MAX_CONTEXT_LEN+tpb-1)/tpb, tpb>>>(decoder_keys + offset, INT_MIN, MAX_CONTEXT_LEN);
    if (key == "T") fillKernel<<<(MAX_CONTEXT_LEN+tpb-1)/tpb, tpb>>>(target_keys  + offset, INT_MIN, MAX_CONTEXT_LEN);

    const int num_tokens = std::min((int)texts.size(), MAX_CONTEXT_LEN);
    for(int i = 0; i < num_tokens; ++i)
    {
        str word_lower = preprocessWord(texts[i]);
        if (word_lower == "" || word_lower == " ") continue;
        int index = -1;
        auto it = WordSpace.find(word_lower);
        if(it == WordSpace.end()) it = WordSpace.find("UNK");
        if(it == WordSpace.end()) 
        {
            printf("UNK token met without UNK embedding, update vocabulary of the UNK token.. crashing"); exit(1);
        }
        index = it->second;
        if(key == "E"){ cudaMemcpy(&encoder_keys[offset + i], &index, sizeof(int), cudaMemcpyHostToDevice); continue;}
        if(key == "D"){ cudaMemcpy(&decoder_keys[offset + i], &index, sizeof(int), cudaMemcpyHostToDevice); continue;}
        if(key == "T"){ cudaMemcpy( &target_keys[offset + i], &index, sizeof(int), cudaMemcpyHostToDevice); continue;}
    }
}

void TextualEmbedding::rencodeText(const Text& texts, const str key, const int batch_idx, const int start_idx)
{
    /*
    @author Recursively encodes a single text input into its corresponding indices in the embedding space
    starting from the given start index. The encoded indices are stored in the keys tensor at the position 
    corresponding to the batch index.
    */
    if(key !="E" && key !="D" && key !="T")
    {
            std::cout << "Warning... Input to TextualEmbedding recursive encoder pass MUST be either E D or T... received " << key << " which is invalid \n";
            std::cout << "Failed to Embed and X will be all initial values (most likely 0s) \n";
    }

    if(batch_idx >= MAX_BATCH_SIZE) 
    {
        std::cout << "Error: batch_idx " << batch_idx << " exceeds MAX_BATCH_SIZE " << MAX_BATCH_SIZE << "\n";
        std::exit(1);
    }
    
    const int offset = batch_idx * MAX_CONTEXT_LEN + start_idx;
    const int num_tokens = std::min((int)texts.size(), MAX_CONTEXT_LEN - start_idx);
    
    for(int i = 0; i < num_tokens; ++i)
    {
    str word_lower = preprocessWord(texts[i]);
    int index = -1;
    auto it = WordSpace.find(word_lower);
    if(it != WordSpace.end()) {index = it->second;} 
    else {std::cout << "Warning: Word '" << word_lower << "' not in vocabulary. Using masked value.\n";}
    if(index >= MAX_VOCAB_SIZE || index < 0) {
    std::cout << "Error: Invalid index " << index << " for word: " << word_lower << "\n";continue;}
    if(key == "E") {cudaMemcpy(&encoder_keys[offset + i], &index, sizeof(int), cudaMemcpyHostToDevice); continue;}
    if(key == "D") {cudaMemcpy(&decoder_keys[offset + i], &index, sizeof(int), cudaMemcpyHostToDevice); continue;}
    if(key == "T") {cudaMemcpy(&target_keys[offset + i], &index, sizeof(int), cudaMemcpyHostToDevice); continue;}
    }
    
    //CheckError("Text encoding");
    }

void TextualEmbedding::encodeBatch(const BatchText& batch_texts, const str key)
{
    /* @author 
    Encodes batches of texts into their corresponding indices in the embedding space. 
    The encoded indices are stored in the keys tensor at the position corresponding to the batch index.
    */
    const int batch_size = std::min((int)batch_texts.size(), MAX_BATCH_SIZE);
    for(int b = 0; b < batch_size; ++b) 
    {
        encodeText(batch_texts[b], key,b);
    }}

void TextualEmbedding::forward(const graph&X, const str key) 
{
        /*
        @author Performs the forward pass to retrieve embeddings for the encoded texts.
        It gathers embeddings from the embedding space based on the keys tensor and returns the output tensor matrices.
        */

        if(X->dim[0] > MAX_BATCH_SIZE || X->dim[2] > MAX_CONTEXT_LEN) 
        {
            printf("Dimension Mismatch... Received (Batch x Context): (%i, %i), Max: (%i, %i)", 
            X->dim[0], X->dim[2], MAX_BATCH_SIZE, MAX_CONTEXT_LEN);
            std::exit(1);
        }
        const int bpg = (X->total+tpb-1)/tpb;
        if(key == "E") GatherEmbeddings<<<bpg, tpb>>>(X->output, EmbedSpace, encoder_keys, X->dim[2], MAX_CONTEXT_LEN, embed_dim, X->total);
        if(key == "D") GatherEmbeddings<<<bpg, tpb>>>(X->output, EmbedSpace, decoder_keys, X->dim[2], MAX_CONTEXT_LEN, embed_dim, X->total);
        if(key == "T")
        {
            const int size = X->dim[0] * X->dim[2];
            fillKernel<<<bpg, tpb>>>(X->output, 0.0f, X->total);
            OneHotEmbeddings<<<bpg,tpb>>>(X->output, target_keys, X->dim[2], MAX_CONTEXT_LEN, Vocabulary.size(), size);
        }

    if(key !="E" && key != "D" && key !="T")
    {
            std::cout << "Warning... Input to TextualEmbedding Forward pass MUST be either E D or T... received " << key << " which is invalid \n";
            std::cout << "Failed to Embed and X will be all initial values (most likely 0s) \n";
    }
        //CheckError("Forward pass - gather embeddings");
}

void TextualEmbedding::key_forward(const graph&X, const str key) 
{
        /*
        @author Performs the forward pass to retrieve embeddings for the encoded texts.
        It gathers embeddings from the embedding space based on the keys tensor and returns the output tensor matrices.
        */
       if(X->dim[3] > MAX_CONTEXT_LEN)
       {
        printf("Attempting to load more keys than available in engine.. Increase vocab size or decrease context length");
        Dimension(X); printf("Max Context: %i", MAX_CONTEXT_LEN);
        std::exit(1);
       }

        if(X->dim[0] > MAX_BATCH_SIZE || X->dim[3] > MAX_CONTEXT_LEN) 
        {
            printf("Dimension Mismatch... Received (Batch x Context): (%i, %i), Max: (%i, %i)", 
            X->dim[0], X->dim[2], MAX_BATCH_SIZE, MAX_CONTEXT_LEN);
            std::exit(1);
        }
        const int bpg = (X->total+tpb-1)/tpb;
        if(key=="E") GatherKeys<<<bpg, tpb>>>(X->output, encoder_keys,X->dim[3],MAX_CONTEXT_LEN, X->total);
        else         GatherKeys<<<bpg, tpb>>>(X->output, decoder_keys,X->dim[3],MAX_CONTEXT_LEN, X->total);
        return;
}

void TextualEmbedding::rforward(const graph&X,const str key, const int start_idx)
{
        /*
        @author Performs the recursive forward pass to retrieve embeddings for the encoded texts at the bottom of X.
        It gathers embeddings from the embedding space based on the keys tensor and returns the output tensor matrices.
        It also assumes you're only working on batch 1.
        */
        if(X->dim[0] != 1 || X->dim[2] > MAX_CONTEXT_LEN) 
        {
        printf("Dimension Mismatch... Received (Batch x Context): (%i, %i), Max: (%i, %i), can only recursively call on single batches", 
            X->dim[0], X->dim[2], MAX_BATCH_SIZE, MAX_CONTEXT_LEN);std::exit(1);
        }
        if(key !="E" && key != "D" && key !="T")
        {
            std::cout << "Warning... Input to TextualEmbedding recursive forward pass MUST be either E D or T... received " << key << " which is invalid \n";
            std::cout << "Failed to Embed and X will be all initial values (most likely 0s) \n";
        }

        const int bpg = (embed_dim+tpb-1)/tpb;
        const int xOffset = start_idx * embed_dim;
        if (key == "E") GatherEmbeddings<<<bpg, tpb>>>(X->output + xOffset, EmbedSpace, encoder_keys + start_idx, 1, 1, embed_dim, embed_dim);
        if (key == "D") GatherEmbeddings<<<bpg, tpb>>>(X->output + xOffset, EmbedSpace, decoder_keys + start_idx, 1, 1, embed_dim, embed_dim);
                
        //CheckError("Forward pass - gather embeddings");
    }
        
void TextualEmbedding::EmbeddingUpdate(const graph& X, const str key, const float LEARNING_RATE)
{
        /*
        @author Updates the embedding space using gradients from backpropagation. 
        If custom keys are provided, they are used for the update; otherwise, the internal keys are used
        */
       const int tpb = THREADSPERBLOCK; 
       const int bpg = (X->total+tpb-1)/tpb;
       if(key == "E") KeyUpdate<<<bpg,tpb>>>(EmbedSpace, X->grad, encoder_keys,X->dim[2],MAX_CONTEXT_LEN, embed_dim,LEARNING_RATE,X->total);
       if(key == "D") KeyUpdate<<<bpg,tpb>>>(EmbedSpace, X->grad, decoder_keys,X->dim[2],MAX_CONTEXT_LEN, embed_dim,LEARNING_RATE,X->total);
       //CheckError("Key Update in Embedding Space update in Textual Embedding");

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

    if (magic != 0x54454D42u)
    {
        std::cerr << "TextualEmbedding::load_replace — bad magic number; not a TEMB file\n";
        return;
    }

    int saved_dim = 0, saved_vocab_size = 0;
    f.read(reinterpret_cast<char*>(&saved_dim),        sizeof(saved_dim));
    f.read(reinterpret_cast<char*>(&saved_vocab_size), sizeof(saved_vocab_size));

    if (saved_dim != embed_dim)
    {
        std::cerr << "TextualEmbedding::load_replace — embed_dim mismatch: "
                  << "file=" << saved_dim << " object=" << embed_dim << "\n";
        return;
    }

    // ── read vocab + build word→saved_index map ─────────────
    // We only care about words that exist in the current WordSpace.
    // Collect (local_index, saved_index) pairs for matched words.
    struct IndexPair { int local_idx; int saved_idx; };
    std::vector<IndexPair> matches;

    for (int i = 0; i < saved_vocab_size; ++i)
    {
        uint32_t wlen = 0;
        f.read(reinterpret_cast<char*>(&wlen), sizeof(wlen));

        str word(wlen, '\0');
        f.read(word.data(), wlen);

        int saved_idx = 0;
        f.read(reinterpret_cast<char*>(&saved_idx), sizeof(saved_idx));

        auto it = WordSpace.find(word);
        if (it != WordSpace.end())
            matches.push_back({ it->second, saved_idx });
    }

    if (matches.empty())
    {
        std::cout << "TextualEmbedding::load_replace — no vocabulary overlap found, nothing updated\n";
        return;
    }

    // ── stream embedding rows and copy matched ones ──────────
    // Read the saved embed matrix row by row; when a row index is in our
    // match set, copy that row to the correct local slot on the GPU.
    // Sorting matches by saved_idx lets us seek through the file sequentially.
    std::sort(matches.begin(), matches.end(),
              [](const IndexPair& a, const IndexPair& b){ return a.saved_idx < b.saved_idx; });

    std::vector<float> row(embed_dim);
    int match_cursor = 0;

    for (int s = 0; s < saved_vocab_size && match_cursor < (int)matches.size(); ++s)
    {
        f.read(reinterpret_cast<char*>(row.data()), embed_dim * sizeof(float));
        if (!f.good())
        {
            std::cerr << "TextualEmbedding::load_replace — read error at embedding row " << s << "\n";
            return;
        }

        if (s == matches[match_cursor].saved_idx)
        {
            const int local_idx = matches[match_cursor].local_idx;
            float* dst = EmbedSpace + static_cast<size_t>(local_idx) * embed_dim;

            cudaError_t err = cudaMemcpy(dst, row.data(),
                                         embed_dim * sizeof(float),
                                         cudaMemcpyHostToDevice);
            if (err != cudaSuccess)
                std::cerr << "TextualEmbedding::load_replace — cudaMemcpy failed for word at saved_idx="
                          << s << ": " << cudaGetErrorString(err) << "\n";

            ++match_cursor;
        }
    }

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

    // ── vocabulary ──────────────────────────────────────────
    // Iterate WordSpace so we get (word → index) pairs directly.
    for (const auto& [word, idx] : WordSpace)
    {
        const uint32_t wlen = static_cast<uint32_t>(word.size());
        f.write(reinterpret_cast<const char*>(&wlen), sizeof(wlen));
        f.write(word.data(), wlen);
        f.write(reinterpret_cast<const char*>(&idx), sizeof(idx));
    }

    // ── embedding matrix ────────────────────────────────────
    // Pull the used rows from the GPU (vocab_size rows × embed_dim floats).
    const size_t embed_bytes = static_cast<size_t>(vocab_size) * embed_dim * sizeof(float);
    std::vector<float> host_embed(static_cast<size_t>(vocab_size) * embed_dim);

    cudaError_t err = cudaMemcpy(host_embed.data(), EmbedSpace,
                                 embed_bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess)
    {
        std::cerr << "TextualEmbedding::save — cudaMemcpy D→H failed: "
                  << cudaGetErrorString(err) << "\n";
        return;
    }

    f.write(reinterpret_cast<const char*>(host_embed.data()),
            static_cast<std::streamsize>(embed_bytes));

    if (!f.good())
        std::cerr << "TextualEmbedding::save — write error on '" << filepath << "'\n";
    else
        std::cout << "TextualEmbedding saved: vocab=" << vocab_size
                  << " embed_dim=" << embed_dim
                  << " → '" << filepath << "'\n";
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

    if (magic != 0x54454D42u)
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

    if (saved_dim != embed_dim)
    {
        std::cerr << "TextualEmbedding::load — embed_dim mismatch: "
                  << "file=" << saved_dim << " object=" << embed_dim << "\n";
        return;
    }
    if (vocab_size > MAX_VOCAB_SIZE)
    {
        std::cerr << "TextualEmbedding::load — saved vocab (" << vocab_size
                  << ") exceeds MAX_VOCAB_SIZE (" << MAX_VOCAB_SIZE << ")\n";
        return;
    }

    // ── vocabulary ──────────────────────────────────────────
    WordSpace.clear();
    KeySpace.clear();
    Vocabulary.clear();

    for (int i = 0; i < vocab_size; ++i)
    {
        uint32_t wlen = 0;
        f.read(reinterpret_cast<char*>(&wlen), sizeof(wlen));

        str word(wlen, '\0');
        f.read(word.data(), wlen);

        int idx = 0;
        f.read(reinterpret_cast<char*>(&idx), sizeof(idx));

        WordSpace[word] = idx;
        KeySpace[idx]   = word;
        Vocabulary.insert(word);
    }

    // ── embedding matrix ────────────────────────────────────
    const size_t embed_bytes = static_cast<size_t>(vocab_size) * embed_dim * sizeof(float);
    std::vector<float> host_embed(static_cast<size_t>(vocab_size) * embed_dim);

    f.read(reinterpret_cast<char*>(host_embed.data()),
           static_cast<std::streamsize>(embed_bytes));

    if (!f.good())
    {
        std::cerr << "TextualEmbedding::load — read error on '" << filepath << "'\n";
        return;
    }

    cudaError_t err = cudaMemcpy(EmbedSpace, host_embed.data(),
                                 embed_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess)
    {
        std::cerr << "TextualEmbedding::load — cudaMemcpy H→D failed: "
                  << cudaGetErrorString(err) << "\n";
        return;
    }

    std::cout << "TextualEmbedding loaded: vocab=" << vocab_size
              << " embed_dim=" << embed_dim
              << " ← '" << filepath << "'\n";
}


DataLoading::DataLoading(TextualEmbedding& embed_ref, const Text& db, const int batch, const int context):
    embedder(embed_ref), Database(db), batch_size(batch), context_len(context), gen(std::random_device{}())
{
    if(batch > embedder.MAX_BATCH_SIZE || context > embedder.MAX_CONTEXT_LEN){
        printf("Cannot load data for batches or context > embedders construct.. \n");
        printf("Requested (batch, context): (%i, %i), Maximum: (%i, %i)", batch, context, embedder.MAX_BATCH_SIZE, embedder.MAX_CONTEXT_LEN);
    }
    if(Database.size() < context)
    {
        printf("Context length is larger than your database.. Seg fault incoming \n");
        std::exit(1);
    }
    dist = std::uniform_int_distribution<int>(0, Database.size() - context);
}

BatchTexts DataLoading::load_data()
{
    BatchTexts batch_data(batch_size, context_len);
    used_indices.clear();

    for (int b = 0; b < batch_size; ++b)
    {
        int start_idx;
        do {
            start_idx = dist(gen);
        } while (used_indices.find(start_idx) != used_indices.end());

        used_indices.insert(start_idx);
        batch_data.decoder[b][0] = START_TOKEN;

        for (int i = 0; i < context_len; ++i)
        {
            batch_data.encoder[b][i] = Database[start_idx + i];
            batch_data.decoder[b][i + 1] = Database[start_idx + i];
            batch_data.target[b][i] = Database[start_idx + i];
        }
        batch_data.encoder[b][context_len] = END_TOKEN;
        batch_data.target[b][context_len] =  END_TOKEN;
    }
    return batch_data;
}

BatchTexts DataLoading::load_lm_data()
{
    /*
    @author Decoder-only counterpart to load_data(). Builds the identical decoder/target
    teacher-forcing pair (decoder[i+1] == target[i], shifted by one for <START>) but never
    touches .encoder — there is no encoder in the decoder-only path, so nothing should read it.
    */
    BatchTexts batch_data(batch_size, context_len);
    used_indices.clear();

    for (int b = 0; b < batch_size; ++b)
    {
        int start_idx;
        do {
            start_idx = dist(gen);
        } while (used_indices.find(start_idx) != used_indices.end());

        used_indices.insert(start_idx);
        batch_data.decoder[b][0] = START_TOKEN;

        for (int i = 0; i < context_len; ++i)
        {
            batch_data.decoder[b][i + 1] = Database[start_idx + i];
            batch_data.target[b][i] = Database[start_idx + i];
        }
        batch_data.target[b][context_len] = END_TOKEN;
    }
    return batch_data;
}

BatchText DataLoading::pure_data()
{
    BatchText batch_data(batch_size, Text(context_len));
    used_indices.clear();

    for (int b = 0; b < batch_size; ++b)
    {
        int start_idx;
        do {start_idx = dist(gen);} 
        while (used_indices.find(start_idx) != used_indices.end());
        used_indices.insert(start_idx);
        batch_data[b][0] = START_TOKEN;
        for (int i = 0; i < context_len-1; ++i)batch_data[b][i + 1] = Database[start_idx + i];
    }
    return batch_data;
}

graph DataLoading::forward(std::shared_ptr<BatchTexts> dataset, const str type)
{
    if (type != "E" && type != "D" && type != "T") {
        std::cerr << "Invalid type: " << type << "\n";
        std::exit(1);
    }
    const int batch_size = dataset->encoder.size();
    const int row = context_len + 1;

    const int col = (type != "T") ? embedder.embed_dim : embedder.Vocabulary.size();

    graph node = (type == "T")
        ? std::make_shared<NodeBackProp>("Target One-Hot",    batch_size, 1, row, col, 1)
        : std::make_shared<NodeBackProp>(type + " Embeddings", batch_size, 1, row, col, 1);

    node->inputs = {};
    node->forward = [=]()  
    {
        const BatchText& data = (type == "E") ? dataset->encoder
                              : (type == "D") ? dataset->decoder
                              :                 dataset->target;
        embedder.encodeBatch(data, type);
        embedder.forward(node, type);
    };
    node->free      = [=](){ node->clear(); };
    node->zero_grad = [=](){ Zerograd(node); };
    return node;
}

graph DataLoading::forward(std::shared_ptr<BatchText> dataset)
{
    const int B = dataset->size();
    const int R = context_len;
    const int col = embedder.embed_dim;
    graph node = std::make_shared<NodeBackProp>("Word Embeddings", B, 1, R, col, 1);
    node->inputs = {};
    node->forward = [=]()  
    {
        const BatchText& data = *dataset;
        embedder.encodeBatch(data, "E");
        embedder.forward(node, "E");
    };
    node->free      = [=](){ node->clear(); };
    node->zero_grad = [=](){ Zerograd(node); };
    return node;
}

graph DataLoading::key_forward(std::shared_ptr<BatchText> dataset)
{
    const int B = dataset->size();
    const int R = context_len;
    graph node = GraphOperations::Make("Word Embeddings", {B,1,1,R});
    node->forward = [=]()  
    {
        const BatchText& data = *dataset;
        embedder.encodeBatch(data, "E");
        embedder.key_forward(node, "E");
    };
    return node;
}

MultiHeadAttention::MultiHeadAttention(const int embed_dim, const int hidden, const int num_heads, const str& name) : 
    hidden(hidden), embed_dim(embed_dim), num_heads(num_heads), name(name),
    q(embed_dim, hidden, name + " Query"), k(embed_dim, hidden, name + " Key"),
    v(embed_dim, hidden, name + " Value"), o(hidden, embed_dim, name + " Output")
    {   
        if(hidden % num_heads != 0 )
        {printf("Cannot Split MHA because hidden dim: %i is not divisible by num heads: %i", hidden, num_heads);}
        head_dim = hidden / num_heads;
    } 
void MultiHeadAttention::save(std::ofstream& f) const{q.save(f); k.save(f); v.save(f); o.save(f);}
void MultiHeadAttention::load(std::ifstream& f)      {q.load(f); k.load(f); v.load(f); o.load(f);}
graph MultiHeadAttention::forward(const graph& X, const int* pos, const bool mask) // No cache so GraphOperations is used instead of RTGraphOperations
{
        auto Q = GraphOperations::HeadifytoChannel(GraphOperations::RoPE(q.forward(X), pos),num_heads); 
        auto K = GraphOperations::HeadifytoChannel(GraphOperations::RoPE(k.forward(X), pos),num_heads);
        auto V = GraphOperations::HeadifytoChannel(v.forward(X),num_heads); 
        auto scores = GraphOperations::BMMABT(Q, K);
        auto scaled_scores = GraphOperations::Scale(scores, 1.0f / sqrtf((float)(head_dim))); 
        auto attn_weights = (mask && scaled_scores->dim[2] > 1) ? GraphOperations::SOFTMASK(scaled_scores): GraphOperations::SOFTMAX(scaled_scores); 
        auto attn_output = GraphOperations::BMM(attn_weights, V);
        auto attn_concat = GraphOperations::DeHeadify(attn_output);
        auto output = o.forward(attn_concat);  
        output->op_name = "Multi Head Attention Output";
        return output;

} 
graph MultiHeadAttention::cross_forward(const graph& X, const graph& Y, const int* pos) // No cache so GraphOperations is used instead of RTGraphOperations
{
        auto Q = GraphOperations::HeadifytoChannel(GraphOperations::RoPE(q.forward(X), pos), num_heads);
        auto K = GraphOperations::HeadifytoChannel(GraphOperations::RoPE(k.forward(Y), pos), num_heads);
        auto V = GraphOperations::HeadifytoChannel(v.forward(Y), num_heads);
        auto scores = GraphOperations::BMMABT(Q, K);
        auto scaled_scores = GraphOperations::Scale(scores,1.0f/sqrtf((float)(head_dim)));
        auto attn_weights =  GraphOperations::SOFTMAX(scaled_scores); 
        auto attn_output = GraphOperations::BMM(attn_weights, V); 
        auto attn_concat = GraphOperations::DeHeadify(attn_output);
        auto output = o.forward(attn_concat);
        output->op_name = " Cross MHA Block Output";
        return output;
}
graph MultiHeadAttention::cached_forward(const graph& X_new, KVCache& cache, const int* pos, bool mask)
{ 
        auto K_new = RTGraphOperations::RoPE(k.forward(X_new), pos);  
        auto V_new = v.forward(X_new); 
        AppendKV(cache.K, K_new, cache.max_len);
        AppendKV(cache.V, V_new, cache.max_len);

        auto Q_new  = RTGraphOperations::RoPE(q.forward(X_new), pos);  
        auto scores =  RTGraphOperations::BMMABT(RTGraphOperations::HeadifytoChannel(Q_new, num_heads), RTGraphOperations::HeadifytoChannel(cache.K, num_heads));
        auto scaled  = RTGraphOperations::Scale(scores, 1.0f / sqrtf((float)head_dim));
        auto weights = (mask && scaled->dim[2] > 1) ? RTGraphOperations::SOFTMASK(scaled): RTGraphOperations::SOFTMAX(scaled); 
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
        auto weights = GraphOperations::SOFTMAX(scaled); 
        auto attn_out = RTGraphOperations::BMM(weights, RTGraphOperations::HeadifytoChannel(cache.V, num_heads));
        auto attn_concat = RTGraphOperations::DeHeadify(attn_out);  
        auto output = o.forward(attn_concat); output->op_name = "SHA output";
        return output;
}

LLM::LLM(TextualEmbedding& embed, const Text& Database, int batch, int clen, int hidden_dim, int num_heads) :
    embedder(embed), embed_dim(embed.embed_dim), 
    Dataload(embed, Database, batch, clen), num_heads(num_heads),
    T1(embed_dim, hidden_dim, num_heads),
    T2(embed_dim, hidden_dim, num_heads),
    T3(embed_dim, hidden_dim, num_heads),
    fc1(embed_dim, embed_dim), 
    fc2(embed_dim, embed_dim), proj(embed_dim, embedder.Vocabulary.size(), "Projection")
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
std::tuple<graph, graph, graph> LLM::build_train(std::shared_ptr<BatchTexts> data)
{
    auto encoder_embeds = Dataload.forward(data, "E");
    auto decoder_embeds = Dataload.forward(data, "D");
    
    auto Att1 = T1.forward(encoder_embeds); 
    auto A1 = fc1.forward(Att1); 

    auto AN1 = GraphOperations::VectorNorm(GraphOperations::Add(A1,Att1));
    auto Att2 = T2.forward(decoder_embeds, nullptr, true); 
    auto CrossAtt = T3.cross_forward(Att2, AN1);

    auto A2 = fc2.forward(CrossAtt);
    auto AN2 = GraphOperations::VectorNorm(A2 + CrossAtt);

    auto logits = proj.forward(AN2);
    return {encoder_embeds, decoder_embeds, logits};
}
std::tuple<graph, graph> LLM::build_train_lm(std::shared_ptr<BatchTexts> data)
{
    // Decoder-only: no encoder, no cross-attention. Pure causal self-attention over T2,
    // reusing the same T2/fc2/proj weights and embedding table the seq2seq path uses.
    auto decoder_embeds = Dataload.forward(data, "D");

    auto Att2 = T2.forward(decoder_embeds, nullptr, true); // causally masked self-attention
    auto A2 = fc2.forward(Att2);
    auto AN2 = GraphOperations::VectorNorm(A2 + Att2);

    auto logits = proj.forward(AN2);
    return {decoder_embeds, logits};
}
void LLM::generate(const Text& prompt, const int max_len)
{
        graph encoder_embeds = std::make_shared<NodeBackProp>("Encoder Embeddings", 1, 1, prompt.size(), embed_dim, 1);
        graph decoder_embeds = std::make_shared<NodeBackProp>("Decoder Embeddings", 1, 1, 1, embed_dim, 1);

        embedder.encodeText(prompt, "E");
        embedder.forward(encoder_embeds, "E");
        embedder.encodeText({"<START>"}, "D");
        embedder.forward(decoder_embeds, "D");


        // Encoder ================ //
        auto Att1 = T1.forward(encoder_embeds);
        auto A1 = fc1.forward(Att1);
        auto AN1 = GraphOperations::VectorNorm(GraphOperations::Add(A1,Att1));
        auto K_enc = T3.k.forward(AN1);
        auto V_enc = T3.v.forward(AN1);
        go.forward(go.track({K_enc, V_enc}));
        // ======================= //

        // Initialize the cache and clear
        KVCache kv_T2(embedder.MAX_CONTEXT_LEN, T2.hidden);
        KVCache kv_T3(prompt.size(), T3.hidden);
        Write<<<(K_enc->total+THREADSPERBLOCK-1)/THREADSPERBLOCK,THREADSPERBLOCK>>>(K_enc->output, kv_T3.K->output, K_enc->total);
        Write<<<(V_enc->total+THREADSPERBLOCK-1)/THREADSPERBLOCK,THREADSPERBLOCK>>>(V_enc->output, kv_T3.V->output, V_enc->total);
        go.clear_graph();
        // ==========================//

        // ========= Recursive Decoder =========  //
        auto Att2 = T2.cached_forward(decoder_embeds, kv_T2);
        auto CrossAtt = T3.cached_cross_forward(Att2, kv_T3); 
        auto A2 = fc2.forward(CrossAtt);
        auto AN2 = RTGraphOperations::VectorNorm(RTGraphOperations::Add(A2, CrossAtt));
        auto logits = RTGraphOperations::Last(proj.forward(AN2)); // should be Last
        auto probs = RTGraphOperations::SOFTMAX(logits);
        go.nodes = topological_sort(probs);
        // Reset dimension sizes for proper Runtime Reshaping
        decoder_embeds->dim[2] = 1;
        kv_T2.K->dim[2] = 0; kv_T2.V->dim[2] = 0;
        kv_T3.K->dim[2] = prompt.size(); kv_T3.V->dim[2] = prompt.size();
        // =============================================== //
        std::cout << "Generating text: \n" <<  "\n";
        for (const auto& word : prompt) std::cout << word << "\t";
        while (true)
        {
            go.forward();
            int next_token = TopKSampleToCPU(probs, 10);
            const str next_word = embedder.KeySpace[next_token];
            if (next_word == "<end>" || next_word == "<pad>" || kv_T2.K->dim[2] >= embedder.MAX_CONTEXT_LEN) break;
            std::cout << next_word << "\t ";
            if (max_len != 0 && kv_T2.K->dim[2] >= max_len) break;
            embedder.rencodeText({next_word}, "D");
            embedder.rforward(decoder_embeds, "D");
        }
        std::cout << "\n \n";
        kv_T2.free();
        kv_T3.free();
        decoder_embeds->clear();
}
void LLM::generate_lm(const Text& prompt, const int max_len)
{
        if (prompt.size() + 1 >= (size_t)embedder.MAX_CONTEXT_LEN)
        {
            std::cout << "Warning: prompt length " << prompt.size() << " leaves no room in a "
                       << embedder.MAX_CONTEXT_LEN << "-token cache once <START> is included. Aborting.\n";
            return;
        }

        graph decoder_embeds = std::make_shared<NodeBackProp>("Decoder Embeddings", 1, 1, 1, embed_dim, 1);
        embedder.encodeText({"<START>"}, "D");
        embedder.forward(decoder_embeds, "D");

        KVCache kv_T2(embedder.MAX_CONTEXT_LEN, T2.hidden);

        // ========= Recursive Decoder (no cross-attention) =========  //
        auto Att2 = T2.cached_forward(decoder_embeds, kv_T2);
        auto A2 = fc2.forward(Att2);
        auto AN2 = RTGraphOperations::VectorNorm(RTGraphOperations::Add(A2, Att2));
        auto logits = RTGraphOperations::Last(proj.forward(AN2));
        auto probs = RTGraphOperations::SOFTMAX(logits);
        go.nodes = topological_sort(probs);
        // Reset dimension sizes for proper Runtime Reshaping
        decoder_embeds->dim[2] = 1;
        kv_T2.K->dim[2] = 0; kv_T2.V->dim[2] = 0;
        // =============================================== //
        std::cout << "Priming on prompt: \n" <<  "\n";
        for (const auto& word : prompt) std::cout << word << "\t";
        std::cout << "\nGenerating text: \n" <<  "\n";

        // Prime the cache with the prompt one real token at a time: each go.forward() appends the
        // currently-loaded token, then we load the *next known* prompt word (no sampling yet).
        for (const auto& word : prompt)
        {
            go.forward();
            embedder.rencodeText({word}, "D");
            embedder.rforward(decoder_embeds, "D");
        }

        while (true)
        {
            go.forward();
            int next_token = TopKSampleToCPU(probs, 10);
            const str next_word = embedder.KeySpace[next_token];
            if (next_word == "<end>" || next_word == "<pad>" || kv_T2.K->dim[2] >= embedder.MAX_CONTEXT_LEN) break;
            std::cout << next_word << "\t ";
            if (max_len != 0 && kv_T2.K->dim[2] >= max_len) break;
            embedder.rencodeText({next_word}, "D");
            embedder.rforward(decoder_embeds, "D");
        }
        std::cout << "\n \n";
        kv_T2.free();
        decoder_embeds->clear();
}
void LLM::train(const int num_batches, const int percent, const bool model_save, const str mod_path, const bool embed_save, const str embed_path)
{
    auto batch_data = std::make_shared<BatchTexts>(Dataload.batch_size, embedder.embed_dim);        
    auto [enc, dec, logits] = build_train(batch_data);
    auto target = Dataload.forward(batch_data, "T");
    auto probs = GraphOperations::SOFTMAX(logits);
    auto loss = GraphOperations::CrossEntropy(probs, target, true); 
    go.nodes = topological_sort(loss);
    float curr_loss = FLT_MAX;
    for (int batch_idx = 0; batch_idx < num_batches; ++batch_idx)
    {
        *batch_data = Dataload.load_data(); 
        go.zero_grad();
        if(!(batch_idx % percent))
        {  
            go.forward(nullptr, true);
            isNan(loss);
            const float new_loss = ReadValueAt(loss, 0); 
            printf("Loss: %f | Batch: %i \n", new_loss, batch_idx);
            
            if(!batch_idx && embed_save) embedder.save(embed_path);
            if(model_save && curr_loss > new_loss) {save(mod_path); embedder.save(embed_path); curr_loss = new_loss;}
        } 
        else go.forward();
        go.backward();
        //if(!(batch_idx % percent)) printHeadGPU(enc,1);
        embedder.EmbeddingUpdate(enc, "E", 1e-4f);
        go.ParameterUpdate(nullptr, false, 1e-4f);
    }
    go.clear_graph();
}
void LLM::train_lm(const int num_batches, const int percent, const bool model_save, const str mod_path, const bool embed_save, const str embed_path)
{
    auto batch_data = std::make_shared<BatchTexts>(Dataload.batch_size, embedder.embed_dim);
    auto [dec, logits] = build_train_lm(batch_data);
    auto target = Dataload.forward(batch_data, "T");
    auto probs = GraphOperations::SOFTMAX(logits);
    auto loss = GraphOperations::CrossEntropy(probs, target, true);
    go.nodes = topological_sort(loss);
    float curr_loss = FLT_MAX;
    for (int batch_idx = 0; batch_idx < num_batches; ++batch_idx)
    {
        *batch_data = Dataload.load_lm_data();
        go.zero_grad();
        if(!(batch_idx % percent))
        {
            go.forward(nullptr, true);
            isNan(loss);
            const float new_loss = ReadValueAt(loss, 0);
            printf("LM Loss: %f | Batch: %i \n", new_loss, batch_idx);

            if(!batch_idx && embed_save) embedder.save(embed_path);
            if(model_save && curr_loss > new_loss) {save(mod_path); embedder.save(embed_path); curr_loss = new_loss;}
        }
        else go.forward();
        go.backward();
        embedder.EmbeddingUpdate(dec, "D", 1e-4f);
        go.ParameterUpdate(nullptr, false, 1e-4f);
    }
    go.clear_graph();
}
void LLM::save(const str& filename) const
{
        std::ofstream f(filename, std::ios::binary);
        if (!f) {
            std::cerr << "Error opening file for saving: " << filename << std::endl;
            std::exit(1);
        }
        T1.save(f); T2.save(f); T3.save(f);
        fc1.save(f); fc2.save(f);
        proj.save(f);
        f.close();
        std::cout << "Model saved successfully to " << filename << "\n";
    
}
void LLM::load(const str& filename)
{
        std::ifstream f(filename, std::ios::binary);
        if (!f) {
            std::cerr << "Error opening file for loading: " << filename << std::endl;
            std::exit(1);
        }
        T1.load(f); T2.load(f); T3.load(f); fc1.load(f); fc2.load(f); proj.load(f);
        f.close();
        std::cout << "Model loaded successfully from " << filename << "\n";
}
