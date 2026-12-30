#include "engine.h"
#include <cmath>

// The training graph is built once. Each step only repoints the input and target slots at the next
// window of the series, so no node is rebuilt and nothing is cudaMalloc'd or freed inside the loop.

// A graph leaf that borrows its value: point ->output at existing device memory before a pass (no copy,
// no malloc). It owns only its grad, which Linear's backward writes into, and free() gives back the
// buffer it was made with, never the borrowed one.
graph Slot(const str& name, const std::vector<int>& dim)
{
    auto node = GraphOperations::Make(name, dim, true);
    NodeBackProp* raw = node.get();
    float* own = node->output;
    node->free = [raw, own](){ raw->output = own; raw->clear(); };
    return node;
}

class LSTM
{
    Linear Wf, Wi, Wc, Wo;   // input -> hidden gates (dim3 -> dim4), bias on
    Linear Uf, Ui, Uc, Uo;   // hidden -> hidden gates (dim4 -> dim4), no bias
    Linear readout;          // hidden -> step added to the last input
    graph  h0, c0;           // zero initial hidden / cell state: filled once, no pass writes to them

    // Model state, like the Linear weights: clear_graph leaves it, clean_clear_graph (serious_free) frees it
    static graph ZeroState(const str& name, const int H)
    {
        auto node = GraphOperations::Make(name, {1,1,1,H}, true);
        Fill(node, 0.0f);
        node->free = [=](){};
        node->serious_free = [=](){ node->clear(); };
        return node;
    }

public:
    LSTM(const int input_dim, const int hidden_dim) :
        Wf(input_dim, hidden_dim, "Wf"), Wi(input_dim, hidden_dim, "Wi"),
        Wc(input_dim, hidden_dim, "Wc"), Wo(input_dim, hidden_dim, "Wo"),
        Uf(hidden_dim, hidden_dim, "Uf", false), Ui(hidden_dim, hidden_dim, "Ui", false),
        Uc(hidden_dim, hidden_dim, "Uc", false), Uo(hidden_dim, hidden_dim, "Uo", false),
        readout(hidden_dim, 1, "readout"),
        h0(ZeroState("h0", hidden_dim)), c0(ZeroState("c0", hidden_dim))
    {}

    // Builds the cell unrolled over xs from the zero state and returns the last input plus a step read out
    // of the last hidden state. Build once, then reuse the graph by repointing the slots in xs.
    graph unroll(const graph_tree& xs)
    {
        graph h = h0, c = c0;
        for (const auto& x : xs)
        {
            auto f = GraphOperations::SIGMOID(Wf.forward(x) + Uf.forward(h));
            auto i = GraphOperations::SIGMOID(Wi.forward(x) + Ui.forward(h));
            auto g = GraphOperations::TANH(Wc.forward(x) + Uc.forward(h));
            auto o = GraphOperations::SIGMOID(Wo.forward(x) + Uo.forward(h));
            c = f * c + i * g;
            h = o * GraphOperations::TANH(c);
        }
        return xs.back() + readout.forward(h);   // |h| < 1 bounds the readout, so the residual is what lets the output grow
    }
};

int main()
{
    GraphOperations go;
    const int lookback = 5;          // window: lookback - 1 inputs, then the target
    const int steps = lookback - 1;
    const int N = 30, horizon = 10;  // train on log F(1..N), then extrapolate log F(N+1..N+horizon)

    std::vector<double> fib(N + horizon, 1.0);
    for (int i = 2; i < N + horizon; ++i) fib[i] = fib[i-1] + fib[i-2];
    std::vector<float> raw(N);
    for (int i = 0; i < N; ++i) raw[i] = std::log(fib[i]);

    // The whole series sits on the device once; a window is just an offset into it. The extra horizon
    // slots are filled by the extrapolation at the end, never read by training.
    auto series = GraphOperations::Make("series", {1,1,1,N + horizon});
    cudaMemcpy(series->output, raw.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    const int hidden_dim = 4;
    LSTM lstm(1, hidden_dim);

    graph_tree x;
    for (int t = 0; t < steps; ++t) x.push_back(Slot("x" + std::to_string(t), {1,1,1,1}));
    auto y     = Slot("y", {1,1,1,1});
    auto y_hat = lstm.unroll(x);
    auto loss  = GraphOperations::MeanSquaredError(y_hat, y, true);
    go.nodes   = topological_sort(loss);   // sorted once: the calls below pass nullptr to reuse it

    const int epochs = 3000;
    for (int epoch = 0; epoch < epochs; ++epoch)
    {
        for (int i = 0; i < N - lookback; ++i)   // the last window (i = N - lookback) is held out
        {
            for (int t = 0; t < steps; ++t) x[t]->output = series->output + i + t;
            y->output = series->output + i + steps;

            go.zero_grad();
            go.forward();
            go.backward();
            go.ParameterUpdate(nullptr, false, 1e-3f);
        }
    }

    // Inference reuses the training graph: repoint the inputs and run forward only
    const float log_phi = std::log((1.0 + std::sqrt(5.0)) / 2.0);
    auto predict = [&](const int i)        // window i: inputs series[i .. i+steps-1]
    {
        for (int t = 0; t < steps; ++t) x[t]->output = series->output + i + t;
        go.forward();
        return std::make_pair(ReadValueAt(x[steps-1], 0), ReadValueAt(y_hat, 0));
    };

    auto [last, pred] = predict(N - lookback);
    printf("held out F(%d): predicted %.1f, true %.0f, step %.4f (log phi %.4f)\n",
           N, std::exp(pred), fib[N-1], pred - last, log_phi);

    // Past the end of the series: each prediction is written after it and becomes the next window's last input
    for (int k = 0; k < horizon; ++k)
    {
        auto [last, pred] = predict(N - steps + k);
        cudaMemcpy(series->output + N + k, y_hat->output, sizeof(float), cudaMemcpyDeviceToDevice);
        printf("rollout  F(%d): predicted %.1f, true %.0f, step %.4f\n", N + 1 + k, std::exp(pred), fib[N+k], pred - last);
    }

    go.clear_graph();                      // activations and slots; weights and h0/c0 stay
    series->free();
}
