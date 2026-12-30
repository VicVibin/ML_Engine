#include "engine.h"

// M_layer function test : determinant of a random 4 x 4 matrix

class M_Layer 
{    
    LeftLinear T, U, S; // T = [jk x a] U_acyc = [a x cyx] X_yxc = [cyx x 1]
    int f_o, o_2, o_1, flat_dim;
public:
    M_Layer(const int input, const int hidden_1, const int hidden_2, const int output) : 
    f_o(output), o_2(hidden_2), o_1(hidden_1), flat_dim(input),
    T(hidden_2,hidden_1,1,"T"), U(hidden_1, input, 1, "U", false), S(output, hidden_2, 1, "S")
    {
        int n = (int)sqrt(o_2);
        if(n * n != o_2)
        {
            printf("The second hidden dim MUST be a perfect square for expm layer else reshape breaks \n");
            std::exit(1);
        }
    
    }
    graph forward(const graph& X)
    {
        auto n_x = GraphOperations::Copy(X);
        n_x->reshape({X->dim[0], 1, (int)X->total / X->dim[0], 1});
        auto  Ux = U.forward(n_x);
        auto TUx = T.forward(Ux);
        TUx->reshape({X->dim[0],1, (int)sqrt(o_2), (int)sqrt(o_2)});
        
        auto M   = GraphOperations::ExpM(TUx, 1e-5f);
        M->reshape({M->dim[0], 1, (int)M->total / M->dim[0], 1});
        return S.forward(M); 
    }
};

int main()
{
    GraphOperations go;
    auto node = std::make_shared<NodeBackProp>("Test", 10, 1, 4, 4,1);
    auto target = go.Determinant(node);
    target->backward = nullptr;
    node->forward = [=](){Noise(node, -1.f, 1.f, "uniform"); };

    const int flat_dim =  node->dim[1] * node->dim[2] * node->dim[3];
    M_Layer m(flat_dim, 16, 16, 1);
    
    auto out = m.forward(node); 
    auto loss = go.MeanSquaredError(out, target, true);
    go.nodes = topological_sort(loss);
    
    for (int epoch = 0; epoch < 10000; ++epoch)
    {
            go.zero_grad();
            go.forward(nullptr, true);
            go.backward();
            go.ParameterUpdate(nullptr, false, 1e-5f);
            if (epoch % 1000 == 0)  printf("Epoch %i, Loss: %f \n", epoch+1, go.loss);
    }
    printHeadGPU(out); printHeadGPU(target);
    go.clear_graph();
}
