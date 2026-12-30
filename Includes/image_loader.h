#pragma once
#include "engine.h"
#include "dataloader.h"
#include <opencv2/opencv.hpp>

void BPrintImage(const graph &X, const float delay_s, const int row_size =0, const int col_size = 0);

using Text = std::vector<std::string>;

struct Ipointer
{
    float *memory = nullptr;
    int dimensions[4] = {0, 0, 0, 0};
    long long total_size = 0;
    Text labels;
    void clear();
};

Ipointer i2p(const std::string& filepath, int row_size = 0, int col_size = 0);
cv::Mat p2i(const Ipointer& X);
graph i2n(std::string filepath, int row_size = 0, int col_size = 0);
cv::Mat n2i(const graph X);
Ipointer Bi2p(const str& folder, const int num_images, const int row_size, const int col_size);
graph Bi2n(str filepath,const int num_images, const int row_size , const int col_size);
cv::Mat Bn2i(const graph X);

struct ImageLoader
{
    int batch, img_size, nums_images;
    str filepath;
    ImageLoader(const str& folder, const int batch, const int num_images, const int img_size);
    std::pair<graph, std::shared_ptr<Text>> load_linear(); // Loads linearly through batch
    std::pair<graph, std::shared_ptr<Text>> load_random(); // Samples random images with replacement
    std::pair<graph, graph> linear(const int train_size, const int target_size);
    graph single_load();
    graph raw_linear();
    graph raw_random();
};
