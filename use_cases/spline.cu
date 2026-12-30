#include "engine.h"

__device__ __forceinline__ double ipow(double base, int exp)
{
    double result = 1.0;
    double b = base;
    int e = exp;
    while (e > 0)
    {
        if (e & 1) result *= b;
        b *= b;
        e >>= 1;
    }
    return result;
}

__device__ __forceinline__ double falling_factorial(const unsigned int j, const unsigned int d)
{
    double coeff = 1.0;
    for (int t = 0; t < d; ++t)coeff *= (double)(j - t);
    return coeff;
}

__global__ void spline_matrix_creator(float* __restrict__ matrix, float* __restrict__ result, const float* __restrict__ xy_pairs, const int num_points, const int poly_order)
{
    const long long idx = threadIdx.x + blockDim.x * (long long)blockIdx.x;
    const long long P = poly_order + 1;
    const long long N = num_points - 1;
    const long long H = N * P;
    if (idx >= H * H) return;
    const long long r = idx / H;
    const long long c = idx % H;
    auto xAt = [xy_pairs] __device__ (long long i) -> double { return (double)xy_pairs[2 * i]; };
    auto yAt = [xy_pairs] __device__ (long long i) -> double { return (double)xy_pairs[2 * i + 1]; };
    const long long c_seg   = c / P;
    const long long c_power = c % P;
    const long long num_eval_rows     = 2 * N;
    const long long num_cont_per_knot = (P >= 2) ? (P - 2) : 0;
    const long long num_cont_rows     = (N - 1) * num_cont_per_knot;
    float val = 0.0f;
    
    if (r < num_eval_rows)
    {
        const long long seg    = r / 2;
        const bool      isLeft = (r % 2) == 0;
        const long long pt     = isLeft ? seg : (seg + 1);

        val = (c_seg == seg) ? (float)ipow(xAt(pt) - xAt(seg), (int)c_power) : 0.0f;

        if (c == seg * P)  result[r] = (float)yAt(pt);

    }
    
    else if (r < num_eval_rows + num_cont_rows)
    {
        const long long rr = r - num_eval_rows;
        const long long k  = rr / num_cont_per_knot;
        const long long d  = (rr % num_cont_per_knot) + 1;
        const long long j = c_power;

        if (c_seg == k)
        {
            const double x = xAt(k + 1) - xAt(k);
            val = (j >= d) ? (float)(falling_factorial((int)j, (int)d) * ipow(x, (int)(j - d))) : 0.0f;
        }
        
        else if (c_seg == k + 1) val = (j == d) ? -(float)falling_factorial((int)j, (int)d) : 0.0f;

        else val = 0.0f;


        if (c == k * P) result[r] = 0.0f;
    }
    
    else
    {
        const long long b_idx = r - (num_eval_rows + num_cont_rows);
        const bool isLeftEnd = (b_idx % 2) == 0;
        const long long order = poly_order / 2 + 1 + (b_idx / 2);

        const long long seg = isLeftEnd ? 0 : (N - 1);
        const long long pt  = isLeftEnd ? 0 : N;
        const double x = xAt(pt) - xAt(seg);

        if (c_seg == seg)
        {
            const long long j = c_power;
            val = (j >= order)
                ? (float)(falling_factorial((int)j, (int)order) * ipow(x, (int)(j - order)))
                : 0.0f;
        }
        else val = 0.0f;

        if (c == seg * P) result[r] = 0.0f;
    }

    matrix[r * H + c] = val;
}

std::pair<graph,graph> Spline(const graph& datapoints, const unsigned int order)
{
    if(order < 1) 
    {
        std::cout << "Cannot Spline 0th or less order polynomial";
        std::exit(1);
    }
    if(datapoints->dim[0] != 1 || datapoints->dim[1] != 1 || datapoints->dim[3] != 2)
    {
        printf("Datapoints must be a (1,1,N,2) pairing of X, Y pairs..\n");
        Dimension(datapoints);
        std::exit(1);
    }
    const unsigned int P = order + 1;
    const unsigned int N = datapoints->dim[2] - 1;  // n x 2 matrix;
    const unsigned int H = N * P;
    auto spline = std::make_shared<NodeBackProp>("Matrix Equation", 1, 1, H, H, 1);
    auto solution = std::make_shared<NodeBackProp>("Solutions",     1, 1, H, 1, 1);
    const unsigned int tpb = THREADSPERBLOCK;
    const unsigned int bpg = (spline->total + tpb-1)/tpb;
    spline->inputs = {datapoints};
    solution->inputs = {spline};

    spline->forward = [=]()
    {
        spline_matrix_creator<<<bpg,tpb>>>(spline->output, solution->output, datapoints->output, datapoints->dim[2], order);
        CheckError("Spline");
    };

    spline->free = [=](){spline->clear();}; solution->free = [=](){solution->clear();};
    return {spline, solution};

}

graph Spline_Solver(const graph& datapoints, const unsigned int order)
{
    auto [spline, result] = Spline(datapoints, order);
    auto mat_inv = GraphOperations::InverseAug(spline);
    auto solutions = GraphOperations::BMM(mat_inv, result);
    return solutions;
}

void PrintPolynomial(const graph& coeffs, const graph& datapoints, const unsigned int order)
{
    if(coeffs->dim[0] != 1 || coeffs->dim[1] != 1 || coeffs->dim[3] != 1)
    {
        printf("Coeffs must be a (1,1,N,1) matrix..\n");
        Dimension(coeffs);
        std::exit(1);
    }
    const unsigned int P = order + 1;
    const unsigned int N = coeffs->dim[2];
    if(N % P != 0 || N / P + 1 != datapoints->dim[2])
    {
        printf("Coeffs must have %d coefficients for a %d order polynomial..\n", P, order);
        Dimension(coeffs);
        std::exit(1);
    }

    for(int p = 0; p < N/P; p++)
    {
        const float x_p = ReadValueAt(datapoints, 2*p);
        printf("Polynomial %i on [%.2f, %.2f]: ", p, x_p, ReadValueAt(datapoints, 2*(p+1)));
        for(int i = 0; i < P; i++)
        {
            const float coeff = ReadValueAt(coeffs, p*P + i);
            if(i == 0) {printf("%.3f", coeff); continue;}
            if(fabsf(coeff) < 1e-3f) continue;
            printf(" %c %.3f * (x - %.2f)^%i", coeff >= 0 ? '+' : '-', fabsf(coeff), x_p, i);
        }
        printf("\n");
    }
}

int main()
{
    GraphOperations go;
    const unsigned int order = 3;
    const unsigned int num_points = 15;
    auto datapoints =  GraphOperations::Make("datapoints", {1, 1, num_points, 2});
    for(int i = 0; i < num_points; ++i) 
    {
        WriteValueAt(datapoints, i, 2*i);
        WriteValueAt(datapoints, sinf(i), 2*i+1);
    }
    auto solutions = Spline_Solver(datapoints, order);
    go.forward(solutions);
    PrintPolynomial(solutions, datapoints, order);
    go.clear_graph();
    return 0;
};