#include "engine.h"


// Train a neural network to compute the next Fibonacci number given previous 2 inputs

// Network architecture:  (1 x 2) inputs -> linear layer -> (1 x 1) output

class FibNet
{
public:
    Linear l1;
    FibNet() : l1(2, 1, "Linear Layer 1", true) {};
    graph forward(const graph & X)
    {
        graph h1 = l1.forward(X);
        return h1;
    };
    graph forward(const std::vector<float> & input)
    {
        if (input.size() != 2)
        {
            printf("FibNet expects 2 inputs... Received: %zu \n", input.size());
            std::exit(1);
        }
        graph X = GraphOperations::Make("Input", {1, 1, 1, 2}, true);
        cudaMemcpy(X->output, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice);
        return forward(X);
    };
};

std::pair<graph, graph> get_batch(const int batch_size, const int max_size = 10)
{
    auto input = GraphOperations::Make("Input", {batch_size, 1, 1, 2}, true);
    auto target = GraphOperations::Make("Target", {batch_size, 1, 1, 1}, true);
    std::vector<float> input_data(batch_size * 2);
    std::vector<float> target_data(batch_size);
    for (int i = 0; i < batch_size; ++i)
    {
        int a = rand() % max_size;
        int b = rand() % max_size;
        input_data[i * 2] = a;
        input_data[i * 2 + 1] = b;
        target_data[i] = a + b;
    }
    cudaMemcpy(input->output, input_data.data(), input_data.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(target->output, target_data.data(), target_data.size() * sizeof(float), cudaMemcpyHostToDevice);
    return std::make_pair(input, target);
}

int main()
{

    auto [input, target] = get_batch(1000, 100);
    FibNet fib_model;
    GraphOperations go;
    graph output = fib_model.forward(input);
    graph loss = GraphOperations::MeanSquaredError(output, target, true);
    go.nodes = topological_sort(loss);
    for (int epoch = 0; epoch < 50000; ++epoch)
    {
        go.zero_grad();
        go.forward(nullptr, true);
        go.backward();
        go.ParameterUpdate();
        if(epoch % 1000 == 0)
        {
            std::cout << "Epoch: " << epoch << ", Loss: " << ReadValueAt(loss) << std::endl;
            go.printParams();
        }
    }
   
    go.clear_graph();
    auto test = fib_model.forward({5, 8});
    go.forward(test, false, true);
    go.clear_graph();

    return 0;

};