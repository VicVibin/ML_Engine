#pragma once
#include "debugging_utils.h"
#include "kernels.h"
#include "engine.h"
#include <iomanip>
#include <functional>
#include <memory>
#include <map>
#include <utility>
#include <random>
#include <unordered_set>
#include <fstream>
#include <sstream>
#include <algorithm>

void dim_equate(const graph& X, const graph& Y);

void dim_equate2(const graph& A, const graph& B, const graph& node);

class RTGraphOperations
{
private:
    void clipNorm(double* global_scale);
    void accumulate(double* global_scale); 

public:
    graph_tree nodes;

    static double GB;
    static float loss;
    
    static graph Constant(const float constant, const bool clearable = true);
    static graph Copy(const graph& X);
    static graph track(const graph_tree& X);
    static graph identity(const graph& X);
    static graph ones_like(const graph& X);
    static graph Constant_like(const graph& X, const float constant);
    static graph identity_like(const graph& X);
    static std::pair<graph, graph> LU_factorize(const graph& X);
    static graph like(const graph& X, const str name = "");
    static graph InverseAug(const graph& X);
    static graph Inverse(const graph& X);
    static graph Determinant(const graph& X);
    static std::tuple<graph, graph, graph> Schurr(const graph& X);
    static graph GaussianNoise_like(const graph& X, const float mean, const float std);
    static graph UniformNoise_like(const graph& X, const float mean, const float std);
    static graph NthRow(const graph& X, const int* row = nullptr);
    static graph NthRow(const graph& X, const int row);
    static graph Last(const graph& X);
    static graph Clamp(const graph& X, const float min, const float max);
    static graph Permute(const graph& X, int i0, int i1, int i2, int i3);
    static graph Dropout(const graph& X, const float drop_prob, const bool eval = false);
    static graph Transpose(const graph& X);
    static graph HeadifytoChannel(const graph& X, const int new_channels);
    static graph DeHeadify(const graph& X);
    static graph PositionalEncoding(const graph &t, const int d_model);
    static graph MatrixPositionalEncoding(const graph& X, const int* start_idx = nullptr);
    static graph RoPE(const graph& X, const int* start_idx = nullptr, const int head_dim = 0); // head_dim > 0: frequencies restart every head_dim columns (per-head RoPE)
    static graph Broadcast_Add(const graph& A, const graph& B);
    static graph Bias_Add(const graph& A, const graph& B);
    static graph Broadcast_Channel(const graph& A, const graph& B);
    static graph Scalar_Multiply(const graph& input, const graph& scale, const bool last = false);
    static graph Scale(const graph& input, const float scale, const bool last = false);
    static graph StandardNorm(const graph& X, const float max = 255.f, const float mean = 0.f, const float std = 1.f);
    static graph RMSNorm(const graph& input, const int type = 0);
    static graph ExpM(const graph& X, const float threshold);
    static graph Add(const graph& A, const graph& B, const bool last = false);
    static graph Subtract(const graph& A, const graph& B, const bool last = false);
    static graph Multiply(const graph& A, const graph& B);
    static graph Exp(const graph& X);
    static graph Log(const graph& X);
    static graph Min(const graph& A, const graph& B);
    static graph Max(const graph& A, const graph& B);
    static graph MeanSquaredError(const graph& prediction, const graph& target, const bool last);
    static graph MeanSquaredError(const graph& prediction, const float* target, const float* target_idx, const bool last);
    static graph NCE(const graph& prediction, const int num_pos, const int num_neg);
    static graph CSInfoNCE(const graph& prediction, const int num_pos, const int num_neg, const float temperature, const bool last);
    static graph CrossEntropy(const graph& prediction, const graph& target, const bool last);
    static graph BinaryCrossEntropy(const graph& prediction, const graph& target, const bool last); // prediction: probabilities in [0,1] (e.g. SIGMOID output)
    static graph ContrastLearningTarget(const int batch);
    static graph Entropy(const graph& X, const bool last = false);
    static graph SoftMaxCrossEntropy(const graph& prediction, const graph& target, const bool last);
    static graph BMM(const graph& A, const graph& B); // m x n, n x p = m x p
    static graph BMMABT(const graph& A, const graph& B); //  m x n, p x n = m x p
    static graph BMMATB(const graph& A, const graph& B); // m x n, m x p = n x p
    static graph BMMT(const graph& A, const graph& B); // m x n, p x m = n x p
    static graph SOFTMAX(const graph& X, const int type = 0); // type 0: row-wise, type 1: column-wise
    static graph SOFTMASK(const graph& X, const int type = 0, const int* kv_offset = nullptr); // type 0: row-wise, type 1: column-wise
    static graph GatherAction(const graph& X, const graph& actions);
    static graph RELU(const graph& input);
    static graph SILU(const graph& input);
    static graph TANH(const graph& input);
    static graph GELU(const graph& input);
    static graph SIGMOID(const graph& input);
    static graph LeakyRELU(const graph& input);
    static graph CopyCrop(const graph& input1, const graph& input2);
    static graph ColConcat(const graph& input1, const graph& input2);
    static graph VecConcat(const graph_tree& inputs);
    static graph RowConcat(const graph_tree& inputs);
    static graph LAYERMEAN(const graph& X);
    static graph BATCHMEAN(const graph& X);
    static graph VectorNorm(const graph& X);
    static graph LayerNorm(const graph& X);
    static graph BatchNorm(const graph& X);
    static graph GroupNorm(const graph& X, const int group=8);
    static graph InstanceNorm(const graph & X);
};

class RTLinear
{ 
private: 
    int in, out;
    const bool bias;
public:
    Parameter W1;
    Parameter B1;
    str op_name = "Linear Layer";
    RTLinear(const int input, const int output, const str name = "", const bool bias = true);
    graph forward(const graph & X);
    void save(std::ofstream& f) const;
    void load(std::ifstream& f);
    void old_save(std::ofstream& f) const;
    void old_load(std::ifstream& f);
    void operator =(const Linear& other);
};

class RTConvolute2D {
public:
    int inp, out, c, d, pad, stride;
    str name;
    Parameter W1, B1;
    /**
     * @brief For standard convolution call C2D (go, inp, out);
     * @param name go: GraphOperations reference
     * @param Input: number of input channels
     * @param Output: number of output channels
     * @param C: kernel size row: (default 3)
     * @param D: kernel size col: (default 3)
     * @param stride: stride size (default 1)
     * @param padding: padding size (default 1)
     * @param param: Name of the operation (default "" )
     */
    RTConvolute2D(int Input, int Output, int C=3, int D=3, int stride = 1, int padding = 1, str param = "");
    void save(std::ofstream& f) const;
    void load(std::ifstream& f);
    void old_save(std::ofstream& f) const;
    void old_load(std::ifstream& f);
    graph forward(const graph& X);
};

class RTConvolute2DT {
private:
    int inp, out, c, d, pad, stride;
public:
    str name;
    Parameter W1, B1;
    
    /**
     * @brief For transposed convolution call C2DT (go, inp, out);
     * @param name go: GraphOperations reference
     * @param Input: number of input channels
     * @param Output: number of output channels
     * @param C: kernel size row: (default 3)
     * @param D: kernel size col: (default 3)
     * @param stride: stride size (default 1)
     * @param padding: padding size (default 1)
     * @param param: Name of the operation (default "" )
     */
    RTConvolute2DT(int Input, int Output, int C=2, int D=2, int stride=2, int padding=0, str param="");
    void save(std::ofstream& f) const;
    void load(std::ifstream& f);
    void old_save(std::ofstream& f) const;
    void old_load(std::ifstream& f);
    graph forward(const graph& X);
};




