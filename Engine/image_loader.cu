#include "image_loader.h"
#include <cmath>
#include <climits>

namespace {
inline uchar float_to_u8(float v)
{
    if (!std::isfinite(v) || v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return static_cast<uchar>(v);
}

size_t checked_image_elems(int n, int c, int h, int w)
{
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0)
    {
        std::cerr << "Invalid image dimensions (" << n << ", " << c << ", " << h << ", " << w << ")\n";
        std::exit(1);
    }
    const size_t sn = (size_t)n, sc = (size_t)c, sh = (size_t)h, sw = (size_t)w;
    if (sn > SIZE_MAX / sc || sn * sc > SIZE_MAX / sh || sn * sc * sh > SIZE_MAX / sw ||
        sn * sc * sh * sw > SIZE_MAX / sizeof(float))
    {
        std::cerr << "Image tensor allocation size overflow\n";
        std::exit(1);
    }
    return sn * sc * sh * sw;
}
}

void BPrintImage(const graph &X, const float delay_s, const int row_size, const int col_size)
{
    auto X_in = std::make_shared<NodeBackProp>(X->op_name, X->dim[0],X->dim[1],X->dim[2],X->dim[3],1);
    Write<<<(X_in->total+THREADSPERBLOCK-1)/THREADSPERBLOCK, THREADSPERBLOCK>>>(X->output, X_in->output, X_in->total);
    CheckError("Memcpy");
    BMinMaxNorm(X_in); // Forces image to be min max normed between 0 and 255;
    CheckError("BatchMinMaxNorm in BPrintImage");
    auto image = Bn2i(X_in);

    if(row_size > 0 && col_size > 0) cv::resize(image, image, cv::Size(col_size * X->dim[0], row_size), 0, 0, cv::INTER_AREA);
    
    cv::imshow(X_in->op_name, image);
    cv::waitKey(static_cast<int>(delay_s * 1e3));
    X_in->clear();
}

void Ipointer::clear()
{
    if (memory) { free(memory); memory = nullptr; }
    for (int i = 0; i < 4; ++i) dimensions[i] = 0;
    total_size = 0;
    labels.clear();
}

Ipointer i2p(const std::string& filepath, int row_size, int col_size) 
{
    Ipointer result;

    cv::Mat img = cv::imread(filepath, cv::IMREAD_COLOR);
    if (img.empty()) 
    {
        std::cerr << "Failed to load image: " << filepath << "\n";
        std::exit(1);
    }

    if (row_size > 0 && col_size > 0) { cv::resize(img, img, cv::Size(col_size, row_size), 0, 0, cv::INTER_AREA); }

    const int channels = img.channels();
    const int rows = img.rows;
    const int cols = img.cols;
    const size_t total = checked_image_elems(1, channels, rows, cols);
    float* P = (float*)malloc(total * sizeof(float));
    if (!P) { std::cerr << "Memory allocation failed in i2p\n"; std::exit(1); }
    
    for (int r = 0; r < rows; r++) {
        const uchar* row_ptr = img.ptr<uchar>(r);
        for (int c = 0; c < cols; c++) {
            for (int ch = 0; ch < channels; ch++) {
                P[(size_t)ch * rows * cols + (size_t)r * cols + c] = (float)row_ptr[(size_t)c * channels + ch];
            }
        }
    }

    result.memory = P;
    result.dimensions[0] = 1;        
    result.dimensions[1] = channels;
    result.dimensions[2] = rows;
    result.dimensions[3] = cols;
    result.total_size = (long long)total;
    result.labels = {filepath};
    return result;
}

Ipointer Bi2p(const str& folder, const int num_images, const int row_size, const int col_size) 
{
    if (row_size <= 0 || col_size <= 0)
    {
        std::cerr << "Bi2p requires positive row_size and col_size\n";
        std::exit(1);
    }
    Text filepaths = FolderPaths(folder, num_images);
    if (filepaths.empty() || (num_images > 0 && (int)filepaths.size() < num_images))
    {
        printf("Requested %d images, but only found %zu in folder %s\n", num_images, filepaths.size(), folder.c_str());
        std::cerr << "Not enough images in folder\n";
        std::exit(1);
    }
    const int nums = (int)filepaths.size();
    const int channels = 3;
    const size_t total = checked_image_elems(nums, channels, row_size, col_size);

    Ipointer result;
    result.dimensions[0] = nums;
    result.dimensions[1] = channels;
    result.dimensions[2] = row_size;
    result.dimensions[3] = col_size;
    result.total_size = (long long)total;
    result.labels = filepaths;

    float* P = (float*)malloc(total * sizeof(float));
    if (!P) { std::cerr << "Memory allocation failed\n"; std::exit(1); }

    const size_t plane = (size_t)row_size * (size_t)col_size;
    const size_t img_stride = (size_t)channels * plane;

    for (int i = 0; i < nums; i++) 
    {
        cv::Mat img = cv::imread(folder + "/" + filepaths[i], cv::IMREAD_COLOR);
        if (img.empty()) 
        {
            std::cerr << "Failed to load image: " << filepaths[i] << "\n";
            free(P);
            std::exit(1);
        }

        cv::resize(img, img, cv::Size(col_size, row_size), 0, 0, cv::INTER_AREA);
        if (img.channels() != channels)
        {
            std::cerr << "Image at path: " << filepaths[i] << " does not have 3 channels\n";
            free(P);
            std::exit(1);
        }

        for (int r = 0; r < row_size; r++) {
            const uchar* row_ptr = img.ptr<uchar>(r);
            for (int c = 0; c < col_size; c++) {
                for (int ch = 0; ch < channels; ch++) {
                    const size_t index = (size_t)i * img_stride + (size_t)ch * plane + (size_t)r * col_size + c;
                    P[index] = (float)row_ptr[(size_t)c * channels + ch];
                }
            }
        }
    }
    result.memory = P;
    return result;
}

graph Bi2n(str filepath,const int num_images, const int row_size , const int col_size)
{
    Ipointer X = Bi2p(filepath, num_images, row_size, col_size);
    std::cout << "Loaded " << X.dimensions[0] << " images from " << X.labels.size() << "\n";
    auto node = std::make_shared<NodeBackProp>(filepath,X.dimensions[0],X.dimensions[1],X.dimensions[2], X.dimensions[3], 1);
    CheckCuda(cudaMemcpy(node->output, X.memory, (size_t)node->total * sizeof(float), cudaMemcpyHostToDevice), "Bi2n copy");
    X.clear();
    return node;
}

graph i2n(std::string filepath, int row_size, int col_size)
{
    Ipointer X = i2p(filepath, row_size, col_size);
    auto node = std::make_shared<NodeBackProp>(filepath,X.dimensions[0],X.dimensions[1],X.dimensions[2], X.dimensions[3], 1);
    CheckCuda(cudaMemcpy(node->output, X.memory, (size_t)node->total * sizeof(float), cudaMemcpyHostToDevice), "i2n copy");
    X.clear();
    return node;
}

cv::Mat p2i(const Ipointer& X)
{
    const int rows = X.dimensions[2];
    const int cols = X.dimensions[3];
    const int channels = X.dimensions[1];
    if (!X.memory || rows <= 0 || cols <= 0 || channels <= 0 || channels > CV_CN_MAX)
    {
        std::cerr << "p2i: invalid Ipointer layout\n";
        std::exit(1);
    }
    const int cvType = CV_MAKETYPE(CV_8U, channels);
    cv::Mat img(rows, cols, cvType);
    const size_t plane = (size_t)rows * (size_t)cols;

    for (int r = 0; r < rows; r++) {
        uchar* row_ptr = img.ptr<uchar>(r);
        for (int c = 0; c < cols; c++) {
            for (int ch = 0; ch < channels; ch++) {
                row_ptr[(size_t)c * channels + ch] = float_to_u8(X.memory[(size_t)ch * plane + (size_t)r * cols + c]);
            }
        }
    }
    return img;
}

cv::Mat n2i(const graph X)
{
    const int rows = X->dim[2];
    const int cols = X->dim[3];
    const int channels = X->dim[1];
    if (!X || !X->output || rows <= 0 || cols <= 0 || channels <= 0 || channels > CV_CN_MAX)
    {
        std::cerr << "n2i: invalid tensor layout\n";
        std::exit(1);
    }
    std::vector<float> cpu_img((size_t)X->total);
    CheckCuda(cudaMemcpy(cpu_img.data(), X->output, (size_t)X->total * sizeof(float), cudaMemcpyDeviceToHost), "n2i copy");
    const int cvType = CV_MAKETYPE(CV_8U, channels);
    cv::Mat img(rows, cols, cvType);
    const size_t plane = (size_t)rows * (size_t)cols;

    for (int r = 0; r < rows; ++r) {
        uchar* row_ptr = img.ptr<uchar>(r);
        for (int c = 0; c < cols; ++c) {
            for (int ch = 0; ch < channels; ++ch) {
                row_ptr[(size_t)c * channels + ch] = float_to_u8(cpu_img[(size_t)ch * plane + (size_t)r * cols + c]);
            }
        }
    }
    return img;
}

cv::Mat Bn2i(const graph X)
{
    const int batch    = X->dim[0];  
    const int channels = X->dim[1];  
    const int rows     = X->dim[2];
    const int cols     = X->dim[3];
    if (!X || !X->output || batch <= 0 || rows <= 0 || cols <= 0 || channels <= 0 || channels > CV_CN_MAX)
    {
        std::cerr << "Bn2i: invalid tensor layout\n";
        std::exit(1);
    }

    std::vector<float> cpu_img((size_t)X->total);
    CheckCuda(cudaMemcpy(cpu_img.data(), X->output, (size_t)X->total * sizeof(float), cudaMemcpyDeviceToHost), "Bn2i copy");
    const int cvType = CV_MAKETYPE(CV_8U, channels);
    cv::Mat img(rows, cols * batch, cvType, cv::Scalar::all(0));
    const size_t plane = (size_t)rows * (size_t)cols;
    const size_t img_stride = (size_t)channels * plane;

    for (int b = 0; b < batch; ++b) {
        for (int r = 0; r < rows; ++r) {
            uchar* row_ptr = img.ptr<uchar>(r);
            for (int c = 0; c < cols; ++c) {
                for (int ch = 0; ch < channels; ++ch) {
                    const size_t idx = (size_t)b * img_stride + (size_t)ch * plane + (size_t)r * cols + c;
                    row_ptr[(size_t)(b * cols + c) * channels + ch] = float_to_u8(cpu_img[idx]);
                }
            }
        }
    }
    return img;
}

ImageLoader::ImageLoader(const str& folder, const int batch_,  const int num_images, const int img_size_) : filepath(folder), 
nums_images(num_images), img_size(img_size_), batch(batch_)
{
    if (batch <= 0 || img_size <= 0)
    {
        std::cerr << "ImageLoader requires positive batch and img_size\n";
        std::exit(1);
    }
}

std::pair<graph, std::shared_ptr<Text>> ImageLoader::load_linear() // Loads linearly through batch
{
    auto base = std::make_shared<Ipointer>(Bi2p(filepath, nums_images, img_size, img_size));
    const int b = batch;
    const int total = base->dimensions[0];
    const int c = base->dimensions[1];
    const int h = img_size;
    if (b > total)
    {
        std::cerr << "ImageLoader::load_linear: batch (" << b << ") exceeds dataset size (" << total << ")\n";
        base->clear();
        std::exit(1);
    }
    const size_t isize = (size_t)c * (size_t)h * (size_t)h;
    auto node = GraphOperations::Make("Loaded Images", {b,c,h,h});
    auto offset = std::make_shared<int>(0);
    auto labels = std::make_shared<Text>(b);
    node->inputs = {};
    node->forward = [=]()
    {
        const int off = *offset;
        for (int i = 0; i < b; ++i)
        {
            const int idx = (off + i) % total;
            (*labels)[i] = base->labels[idx];
            CheckCuda(cudaMemcpy(node->output + (size_t)i * isize, base->memory + (size_t)idx * isize, sizeof(float) * isize, cudaMemcpyHostToDevice), "ImageLoader::load_linear copy");
        }
        *offset = (off + b) % total;
        StandardNorm(node);
    };
    node->backward = [=](){};
    node->free = [=]()
    {
        base->clear();
        node->clear();
    };
    return {node, labels}; 
}

std::pair<graph, std::shared_ptr<Text>> ImageLoader::load_random() // Samples random images with replacement
{
    auto base = std::make_shared<Ipointer>(Bi2p(filepath, nums_images, img_size, img_size));
    const int b = batch;
    const int total = base->dimensions[0];
    const int c = base->dimensions[1];
    const int h = img_size;
    const size_t isize = (size_t)c * (size_t)h * (size_t)h;
    auto node = GraphOperations::Make("Loaded Images", {b,c,h,h});
    auto rng = std::make_shared<std::mt19937>(std::random_device{}());
    std::uniform_int_distribution<int> dist(0, total - 1);
    auto labels = std::make_shared<Text>(b);
    const int n_streams = std::min(b, 4);
    auto streams = std::make_shared<std::vector<cudaStream_t>>(n_streams);
    for (int i = 0; i < n_streams; ++i) CheckCuda(cudaStreamCreate(&(*streams)[i]), "ImageLoader stream create");

    node->inputs = {};
    node->forward = [=]() mutable
    {
        for (int i = 0; i < b; ++i) 
        {
            const int idx = dist(*rng);
            (*labels)[i] = base->labels[idx];
            cudaStream_t s = (*streams)[i % n_streams];
            CheckCuda(cudaMemcpyAsync(node->output + (size_t)i * isize, base->memory + (size_t)idx * isize, sizeof(float) * isize, cudaMemcpyHostToDevice, s), "ImageLoader::load_random copy");
        }
        for (int i = 0; i < n_streams; ++i) CheckCuda(cudaStreamSynchronize((*streams)[i]), "ImageLoader::load_random sync");
        StandardNorm(node);
    };
    node->backward = [=](){};
    node->free = [=]()
    {
        node->clear();
        base->clear();
        for (auto& s : *streams) { if (s) { cudaStreamDestroy(s); s = nullptr; } }
    };
    return {node, labels}; 
}

graph ImageLoader::raw_linear() // Loads linearly through batch
{
    auto base = std::make_shared<Ipointer>(Bi2p(filepath, nums_images, img_size, img_size));
    const int b = batch;
    const int total = base->dimensions[0];
    const int c = base->dimensions[1];
    const int h = img_size;
    if (b > total)
    {
        std::cerr << "ImageLoader::raw_linear: batch (" << b << ") exceeds dataset size (" << total << ")\n";
        base->clear();
        std::exit(1);
    }
    const size_t isize = (size_t)c * (size_t)h * (size_t)h;
    auto node = GraphOperations::Make("Loaded Images", {b,c,h,h});
    auto offset = std::make_shared<int>(0);
    node->inputs = {};
    node->forward = [=]()
    {
        const int off = *offset;
        for (int i = 0; i < b; ++i)
        {
            const int idx = (off + i) % total;
            CheckCuda(cudaMemcpy(node->output + (size_t)i * isize, base->memory + (size_t)idx * isize, sizeof(float) * isize, cudaMemcpyHostToDevice), "ImageLoader::raw_linear copy");
        }
        *offset = (off + b) % total;
        StandardNorm(node);
    };
    node->backward = [=](){};
    node->free = [=](){node->clear(); base->clear();};
    return node; 
}

graph ImageLoader::raw_random() // Samples random images with replacement
{
    auto base = std::make_shared<Ipointer>(Bi2p(filepath, nums_images, img_size, img_size));
    const int b = batch;
    const int total = base->dimensions[0];
    const int c = base->dimensions[1];
    const int h = img_size;
    const size_t isize = (size_t)c * (size_t)h * (size_t)h;
    auto node = GraphOperations::Make("Loaded Images", {b,c,h,h});
    auto rng = std::make_shared<std::mt19937>(std::random_device{}());
    std::uniform_int_distribution<int> dist(0, total - 1);
    const int n_streams = std::min(b, 4);
    auto streams = std::make_shared<std::vector<cudaStream_t>>(n_streams);
    for (int i = 0; i < n_streams; ++i) CheckCuda(cudaStreamCreate(&(*streams)[i]), "ImageLoader raw_random stream create");

    node->inputs = {};
    node->forward = [=]() mutable
    {
        for (int i = 0; i < b; ++i) 
        {
            const int idx = dist(*rng);
            cudaStream_t s = (*streams)[i % n_streams];
            CheckCuda(cudaMemcpyAsync(node->output + (size_t)i * isize, base->memory + (size_t)idx * isize, sizeof(float) * isize, cudaMemcpyHostToDevice, s), "ImageLoader::raw_random copy");
        }
        for (int i = 0; i < n_streams; ++i) CheckCuda(cudaStreamSynchronize((*streams)[i]), "ImageLoader::raw_random sync");
        StandardNorm(node);
    };
    node->backward = [=](){};
    node->free = [=]()
    {
        node->clear();
        base->clear();
        for (auto& s : *streams) { if (s) { cudaStreamDestroy(s); s = nullptr; } }
    };
    return node; 
}

graph ImageLoader::single_load()
{
    auto node = Bi2n(filepath, 1, img_size, img_size);
    StandardNorm(node);
    node->inputs = {};
    node->forward = [=](){};
    node->backward = [=](){};
    node->free = [=](){node->clear();};
    return node; 
}

std::pair<graph,graph> ImageLoader::linear(const int train_size, const int target_size) // Loads linearly through batch
{
    const int b = batch;
    auto train = std::make_shared<Ipointer>(Bi2p(filepath, nums_images, train_size, train_size));
    auto test  = std::make_shared<Ipointer>(Bi2p(filepath, nums_images, target_size, target_size));

    const int c = train->dimensions[1];
    const int total = train->dimensions[0];
    if (b > total || test->dimensions[0] != total)
    {
        std::cerr << "ImageLoader::linear: invalid batch or mismatched paired datasets\n";
        train->clear(); test->clear();
        std::exit(1);
    }

    auto input  = GraphOperations::Make("Loaded Images", {b, c, train_size, train_size});
    auto target = GraphOperations::Make("Loaded Target", {b, c, target_size, target_size});

    const size_t train_isize  = (size_t)c * (size_t)train_size  * (size_t)train_size;
    const size_t target_isize = (size_t)c * (size_t)target_size * (size_t)target_size;
    struct SharedStep { int offset = 0; bool input_done = false; bool target_done = false; };
    auto state = std::make_shared<SharedStep>();

    input->inputs = {};
    target->inputs = {};

    input->forward = [=]()
    {
        const int off = state->offset;
        for (int i = 0; i < b; ++i)
        {
            const int idx = (off + i) % total;
            CheckCuda(cudaMemcpy(input->output + (size_t)i * train_isize, train->memory + (size_t)idx * train_isize, sizeof(float) * train_isize, cudaMemcpyHostToDevice), "ImageLoader::linear input copy");
        }
        StandardNorm(input);
        state->input_done = true;
        if (state->input_done && state->target_done)
        {
            state->offset = (off + b) % total;
            state->input_done = false;
            state->target_done = false;
        }
    };

    target->forward = [=]()
    {
        const int off = state->offset;
        for (int i = 0; i < b; ++i)
        {
            const int idx = (off + i) % total;
            CheckCuda(cudaMemcpy(target->output + (size_t)i * target_isize, test->memory + (size_t)idx * target_isize, sizeof(float) * target_isize, cudaMemcpyHostToDevice), "ImageLoader::linear target copy");
        }
        StandardNorm(target);
        state->target_done = true;
        if (state->input_done && state->target_done)
        {
            state->offset = (off + b) % total;
            state->input_done = false;
            state->target_done = false;
        }
    };

    input->backward = [=](){}; target->backward = [=](){};
    input->free  = [=](){ input->clear();  train->clear(); };
    target->free = [=](){ target->clear(); test->clear();  };
    return {input, target}; 
}