#include "rtengine.h"

unsigned long long calc_total(const graph& X)
{
    unsigned long long total = 1;
    for(const auto& dim:X->dim) total *= dim;
    return total;
}

void dim_equate(const graph& X, const graph& Y)
{
    for(int i = 0; i < 4; ++i) Y->dim[i] = X->dim[i];
    X->total = calc_total(X);
    Y->total = X->total;
}

void dim_equate2(const graph& A, const graph& B, const graph& node)
{
    for(int i = 0; i < 4; ++i)
    {
        if(A->dim[i] != B->dim[i])
        {
            std::cout << "Runtime Error: Dimension mismatch in binary elementwise op \n";
            Dimension(A);
            Dimension(B);
            std::exit(1);
        }
        node->dim[i] = A->dim[i];
    }
    node->total = calc_total(node);
}

graph RTGraphOperations::Copy(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const unsigned long long total = X->total;
    auto node = std::make_shared<NodeBackProp>("Copy of " + X->op_name, a,b,c,d,1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward = [=]()
    {
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: Copy has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        Write<<<bpg,tpb>>>(X->output, node->output, node->total);
    };
    node->backward= [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        Accumulate<<<bpg,tpb>>>(node->grad, X->grad, node->total);
    };
    node->zero_grad = [=](){Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
}

graph RTGraphOperations::like(const graph& X, const str name)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const unsigned long long total = X->total;
    auto node = std::make_shared<NodeBackProp>(name,a,b,c,d,1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward = [=]()
    {
        dim_equate(X, node); return;
        if(X->total > total)
        {
            printf("Runtime Error: Like has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
    };
    node->backward= [=](){return;};
    node->zero_grad = [=](){Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
}

graph RTGraphOperations::identity(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const unsigned long long total = X->total;
    auto node = std::make_shared<NodeBackProp>(X->op_name, X->dim[0], X->dim[1], X->dim[2], X->dim[3],1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float)/(1ULL << 30);
    node->forward = [=]()
    {
        dim_equate(X, node); 
        if(X->total > total)
        {
            printf("Runtime Error: Identity has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total + tpb-1)/tpb;
        Write<<<bpg,tpb>>>(X->output, node->output, node->total);
    };
    node->backward= [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total + tpb-1)/tpb;
        Write<<<bpg,tpb>>>(node->grad, X->grad, node->total);
    };
    node->zero_grad = [=](){Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
}

graph RTGraphOperations::ones_like(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];  
    const unsigned long long total = X->total;  
    auto node = std::make_shared<NodeBackProp>("Ones of " + X->op_name, a, b, c, d, 1);
    GB += (double)(node->total) / (1ULL << 30);
    fillKernel<<<(node->total+THREADSPERBLOCK-1)/THREADSPERBLOCK,THREADSPERBLOCK>>>(node->output, 1.0f, node->total);
    CheckError("Ones Like Kernel");
    node->inputs = {X};
    node->forward = [=]()
    {
        dim_equate(X, node); 
        if(X->total > total)
        {
            printf("Runtime Error: Ones like has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }

    };
    node->zero_grad = [=](){Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
}

// ==================== Linear Algebra Ops =================== //

graph RTGraphOperations::identity_like(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const unsigned long long total = X->total;
    if(c != d)
    {
        std::cout << "Build Time Error: Identity_like matrices can only be constructed as squares, input" << X->op_name << " is not a square \n";
        std::exit(1); 
    }
    auto node = std::make_shared<NodeBackProp>("Identity Matrix",a,b,c,d,1);
    GB += (double)(node->total) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    identityKernel<<<bpg,tpb>>>(node->output,a,b,c);
    CheckError("IdentityKernel");
    node->inputs = {X};
    node->forward = [=]()
    {
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: Identity like has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        if(X->dim[2] != X->dim[3])
        {
            std::cout << "Runtime Error: Identity_like matrices can only be constructed as squares, input" << X->op_name << " is not a square \n";
            std::exit(1); 
        }
        const int bp = (node->total+tpb-1)/tpb;
        identityKernel<<<bp,tpb>>>(node->output,X->dim[0],X->dim[1],X->dim[2]);
        CheckError("IdentityKernel");
    };
    node->zero_grad = [=](){Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
}

std::pair<graph, graph> RTGraphOperations::LU_factorize(const graph& X) // Returns LU Matrices;
{
    const int B = X->dim[0], C = X->dim[1], H = X->dim[2], W =  X->dim[3];
    const int l_w = (H > W) ? W : H;
    const int u_h = (H > W) ? W : H;
    auto L = std::make_shared<NodeBackProp>("L of " + X->op_name, B,C,H,l_w,1);
    auto U = std::make_shared<NodeBackProp>("U of " + X->op_name, B,C,u_h,W,1);
    const unsigned long long l_total = calc_total(L);
    const unsigned long long u_total = calc_total(U);
    L->inputs = {X}; U->inputs = {X};
    GB += (double)(2 * X->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);

    L->forward = [=]()
    {
        if(L->forward_called) return; L->forward_called = true; U->forward_called = true;
        const int l = (X->dim[2] > X->dim[3]) ? X->dim[3] : X->dim[2];
        const int u = (X->dim[2] > X->dim[3]) ? X->dim[3] : X->dim[2];
        L->dim[0] = X->dim[0]; L->dim[1] = X->dim[1]; L->dim[2] = l; L->dim[3] = X->dim[3];
        U->dim[0] = X->dim[0]; U->dim[1] = X->dim[1]; U->dim[2] = X->dim[2]; U->dim[3] = u;
        L->total = calc_total(L); U->total = calc_total(U);
        if(L->total > l_total || U->total > u_total)
        {
            printf("Runtime Error: LU Factorization has exceeded memory allocated capacity of (L, U) (%llu, %llu) | assumed (%llu,%llu)", 
                l_total, u_total, (unsigned long long)L->total, (unsigned long long)U->total);
            std::exit(1);
        }
        const int bpg = (X->total+tpb-1)/tpb;
        const int lpg = (L->total+tpb-1)/tpb;
        Write<<<bpg,tpb>>>(X->output, U->output, X->total);
        identityKernel<<<lpg,tpb>>>(L->output, L->dim[0],L->dim[1],L->dim[2]);
        lu_factorization<<<bpg,tpb>>>(L->output, U->output, X->dim[0],X->dim[1],L->dim[2],U->dim[3]);
    };

    U->forward = [=]()
    {
        if(U->forward_called) return; U->forward_called = true; L->forward_called = true;
        const int l = (X->dim[2] > X->dim[3]) ? X->dim[3] : X->dim[2];
        const int u = (X->dim[2] > X->dim[3]) ? X->dim[3] : X->dim[2];
        L->dim[0] = X->dim[0]; L->dim[1] = X->dim[1]; L->dim[2] = l; L->dim[3] = X->dim[3];
        U->dim[0] = X->dim[0]; U->dim[1] = X->dim[1]; U->dim[2] = X->dim[2]; U->dim[3] = u;
        L->total = calc_total(L); U->total = calc_total(U);
        if(L->total > l_total || U->total > u_total)
        {
            printf("Runtime Error: LU Factorization has exceeded memory allocated capacity of (L, U) (%llu, %llu) | assumed (%llu,%llu)", 
                l_total, u_total, (unsigned long long)L->total, (unsigned long long)U->total);
            std::exit(1);
        }
        const int bpg = (X->total+tpb-1)/tpb;
        const int lpg = (L->total+tpb-1)/tpb;
        Write<<<bpg,tpb>>>(X->output, U->output, X->total);
        identityKernel<<<lpg,tpb>>>(L->output, L->dim[0],L->dim[1],L->dim[2]);
        lu_factorization<<<bpg,tpb>>>(L->output, U->output, X->dim[0],X->dim[1],L->dim[2],U->dim[3]);
    };

    U->backward = [=]()
    {
        dim3 grid((U->dim[3]+block.x-1)/block.x,(L->dim[2]+block.y-1)/block.y, X->dim[0]*X->dim[1]);
        bcmm<<<grid,block>>>(L->output, U->grad, X->grad, X->dim[0],X->dim[1],X->dim[2],U->dim[2],U->dim[3],1);
    };

    L->backward = [=]()
    {
        dim3 grid((U->dim[3]+block.x-1)/block.x,(L->dim[2]+block.y-1)/block.y, X->dim[0]*X->dim[1]);
        bcmm<<<grid,block>>>(L->grad, U->output, X->grad, X->dim[0],X->dim[1],X->dim[2], L->dim[2],U->dim[3],1);
    };

    L->free = [=](){L->clear();}; U->free = [=](){U->clear();};
    L->zero_grad = [=]() {Zerograd(L); U->forward_called = false; L->forward_called = false;};
    U->zero_grad = [=](){Zerograd(U); U->forward_called = false; L->forward_called = false;};
    return {L,U};
}

graph RTGraphOperations::Inverse(const graph& X)
{
    if(X->dim[2] != X->dim[3])
    {
        std::cout << "Inverse can only be applied to square matrices, input " << X->op_name << " is not square \n";
        Dimension(X);
        std::exit(1);
    }
    const int B = X->dim[0], C = X->dim[1], H = X->dim[2];
    const unsigned long long total = X->total;
    auto node = std::make_shared<NodeBackProp>("Inverse of " + X->op_name, B, C, H, H, 1);
    auto Y = like(X, "Intermediate for Inverse");
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    float* U;
    SafeCudaMalloc("U", U, X->total);
    node->forward = [=]()
    {
        if(X->dim[2] != X->dim[3])
        {
            std::cout << "Runtime Error: Inverse requires a square matrix, input " << X->op_name << " is not square \n";
            Dimension(X); std::exit(1);
        }
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: Inverse has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int rB = X->dim[0], rC = X->dim[1], rH = X->dim[2];
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        dim3 grid((rH + BLOCK_SIZE - 1) / BLOCK_SIZE, (rH + BLOCK_SIZE - 1) / BLOCK_SIZE, rB*rC);
        Write<<<bpg,tpb>>>(X->output, U, X->total);
        identityKernel<<<bpg,tpb>>>(Y->output, rB,rC,rH);
        lu_factorization<<<bpg,tpb>>>(Y->output, U, rB,rC,rH,rH);
        solveLX<<<bpg,tpb>>>(Y->output, Y->grad, rB, rC, rH);
        solveUy<<<bpg,tpb>>>(U, Y->grad, node->output, rB, rC, rH);    
    };

    node->backward = [=]()
    {
        const int rB = node->dim[0], rC = node->dim[1], rH = node->dim[2];
        dim3 grid((rH + BLOCK_SIZE - 1) / BLOCK_SIZE, (rH + BLOCK_SIZE - 1) / BLOCK_SIZE, rB*rC);
        // Derivation: Z = X^-1, XZ = I, dX*Z + X*dZ = 0, dX = -X*dZ*X
        bcmm<<<grid, block>>>(X->output, node->grad, Y->grad, rB, rC, rH,rH,rH);
        bcmm<<<grid, block>>>(Y->grad, X->output, X->grad,rB, rC, rH,rH,rH,1,3,3,3,-1.0f);
        CheckError("Inverse Backward using bcmm kernels");
    };

    node->free = [=](){node->clear(); Y->clear(); cudaFree(U);};
    return node;
}

graph RTGraphOperations::InverseAug(const graph& X)
{
    if(X->dim[2] != X->dim[3])
    {
        std::cout << "Inverse can only be applied to square matrices, input " << X->op_name << " is not square \n";
        Dimension(X);
        std::exit(1);
    }

    const unsigned long long total = X->total;
    auto node = like(X, "Inverse of " + X->op_name);
    auto    Y = like(X, "Intermediate for Inverse");
    node->inputs = {X}; Y->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    node->forward = [=]()
    {
        if(X->dim[2] != X->dim[3])
        {
            std::cout << "Runtime Error: Inverse requires a square matrix, input " << X->op_name << " is not square \n";
            Dimension(X); std::exit(1);
        }
        // node/Y were built via like(), which reassigns forward -- so we
        // re-derive dims here ourselves since this lambda replaces theirs.
        dim_equate(X, node);
        dim_equate(X, Y);
        if(X->total > total)
        {
            printf("Runtime Error: InverseAug has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int rB = X->dim[0], rC = X->dim[1], rH = X->dim[2];
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        identityKernel<<<bpg,tpb>>>(node->output, rB,rC,rH);
        Write<<<bpg,tpb>>>(X->output, Y->output, X->total);
        augmentedRowReduction<<<(rB*rC+tpb-1)/tpb,tpb>>>(Y->output, node->output, rB, rC, rH);
    };

    node->backward = [=]()
    {
        const int rB = node->dim[0], rC = node->dim[1], rH = node->dim[2];
        dim3 grid((rH + BLOCK_SIZE - 1) / BLOCK_SIZE, (rH + BLOCK_SIZE - 1) / BLOCK_SIZE, rB*rC);
        bcmm<<<grid, block>>>(X->output, node->grad, Y->grad, rB, rC, rH,rH,rH);
        bcmm<<<grid, block>>>(Y->grad, X->output, X->grad,rB, rC, rH,rH,rH,1,3,3,3,-1.0f);
        CheckError("Inverse Backward using bcmm kernels");
    };

    node->free = [=](){node->clear(); Y->clear();};
    return node;
}

graph RTGraphOperations::Determinant(const graph& X)
{    
    if(X->dim[2] != X->dim[3])
    {
        std::cout << "Determinant can only be applied to square matrices, input " << X->op_name << " is not square \n";
        Dimension(X);
        std::exit(1);
    }
    
    const int B = X->dim[0], C = X->dim[1], H = X->dim[2];
    const unsigned long long total = X->total;
    auto node = std::make_shared<NodeBackProp>("Determinant of " + X->op_name, B, C, 1, 1, 1);
    auto L = like(X, "L");
    auto U = like(X, "U");
    auto Y = like(X, "Intermediate for Determinant and Inverse");
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        if(X->dim[2] != X->dim[3])
        {
            std::cout << "Runtime Error: Determinant requires a square matrix, input " << X->op_name << " is not square \n";
            Dimension(X); std::exit(1);
        }
        dim_equate(X, L);
        dim_equate(X, U);
        node->dim[0] = X->dim[0]; node->dim[1] = X->dim[1]; node->dim[2] = 1; node->dim[3] = 1;
        node->total = calc_total(node);
        if(X->total > total)
        {
            printf("Runtime Error: Determinant has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int rB = X->dim[0], rC = X->dim[1], rH = X->dim[2];
        const int tpb = THREADSPERBLOCK;
        const int bpg = (X->total+tpb-1)/tpb;
        identityKernel<<<bpg, tpb>>>(L->output, rB, rC, rH);
        Write<<<bpg,tpb>>>(X->output,U->output, X->total);
        lu_factorization<<<bpg,tpb>>>(L->output, U->output, rB, rC, rH, rH);
        scalar_diagonal_product<<<bpg,tpb>>>(U->output, node->output, rB, rC, rH);
    };

    node->backward = [=]()
    {
        const int rB = X->dim[0], rC = X->dim[1], rH = X->dim[2];
        const int tpb = THREADSPERBLOCK;
        const int bpg = (X->total+tpb-1)/tpb;
        solveLX<<<bpg,tpb>>>(L->output, Y->output, rB, rC, rH);
        solveUy<<<bpg,tpb>>>(U->output, Y->output, U->grad, rB, rC, rH); // (X^-1 stored in U->grad)
        transpose<<<bpg,tpb>>>(U->grad, L->grad, rB, rC, rH, rH); // U->grad = (X^-1) | L->grad = (X^-1)^T
        AccumulateBC<<<bpg,tpb>>>(L->grad, node->output, X->grad, rB, rC, rH, rH); // X->grad += (X^-1)^T * det(X)
    };

    node->free = [=](){node->clear(); L->clear(); U->clear(); Y->clear();};
    node->zero_grad = [=](){Zerograd(node);};      
    return node;
}

std::tuple<graph,graph,graph> RTGraphOperations::Schurr(const graph& X)
{
    if(X->dim[2] != X->dim[3])
    {
        std::cout << "Eigenvalue decomposition can only be applied to square matrices, input " << X->op_name << " is not square \n";
        Dimension(X);
        std::exit(1);
    }
    
    const int B = X->dim[0], C = X->dim[1], H = X->dim[2];
    const unsigned long long total = X->total;
    auto P = RTGraphOperations::like(X, "P of " + X->op_name);
    auto D = RTGraphOperations::like(X, "D of " + X->op_name);
    auto P_inv = RTGraphOperations::like(X, "P inverse of " + X->op_name);
    float *Q, *R, *L, *U, *Y; 
    SafeCudaMalloc("Q", Q, X->total);
    SafeCudaMalloc("R", R, X->total);
    SafeCudaMalloc("L", L, X->total);
    SafeCudaMalloc("U", U, X->total);
    SafeCudaMalloc("Y", Y, X->total);
    
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    GB += (double)(X->total) / (1 << 27); // 8*X / 2^30

    auto compute = [=](int rB, int rC, int rH, const int tpb, const int bpg, dim3 grid)
    {
        const int UPPER_BOUND = 2 * int(log((double)rH)) + 5;
        Write<<<bpg,tpb>>>(X->output, Q, X->total); // X to Q;
        gram_schmidt_cols<<<bpg,tpb>>>(Q, R, rB, rC, rH); // Q, R
        Write<<<bpg, tpb>>>(Q, U, X->total); // U = Q_0
        bcmm<<<grid,block>>>(R, Q, D->output, rB, rC, rH,rH,rH); // D = RQ
        for(int i = 0; i < UPPER_BOUND; ++i)
        {
            Write<<<bpg,tpb>>>(D->output, Q, X->total);
            gram_schmidt_cols<<<bpg,tpb>>>(Q, R, rB, rC, rH);
            bcmm<<<grid,block>>>(U, Q, P->output, rB, rC, rH, rH, rH);
            bcmm<<<grid,block>>>(R, Q, D->output, rB, rC, rH,rH,rH);
            Write<<<bpg,tpb>>>(P->output, U, X->total);
        }
        identityKernel<<<bpg,tpb>>>(L, rB, rC, rH);
        lu_factorization<<<bpg,tpb>>>(L, U, rB, rC, rH, rH);
        solveLX<<<bpg,tpb>>>(L, Y, rB, rC, rH);
        solveUy<<<bpg,tpb>>>(U, Y, P_inv->output,rB, rC,rH);
    };

    P->forward = [=]()
    {
        if(P->forward_called) return;
        if(X->dim[2] != X->dim[3])
        {
            std::cout << "Runtime Error: Schurr requires a square matrix, input " << X->op_name << " is not square \n";
            Dimension(X); std::exit(1);
        }
        dim_equate(X, P); dim_equate(X, D); dim_equate(X, P_inv);
        if(X->total > total)
        {
            printf("Runtime Error: Schurr has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int rB = X->dim[0], rC = X->dim[1], rH = X->dim[2];
        const int tpb = THREADSPERBLOCK;
        const int bpg = (X->total+tpb-1)/tpb;
        dim3 grid((rH+BLOCK_SIZE-1)/BLOCK_SIZE, (rH+BLOCK_SIZE-1)/BLOCK_SIZE, rB * rC);
        compute(rB, rC, rH, tpb, bpg, grid);
        P->forward_called = true; D->forward_called = true; P_inv->forward_called = true;
    };
    
    D->forward = [=]()
    {   
        if(D->forward_called) return;
        if(X->dim[2] != X->dim[3])
        {
            std::cout << "Runtime Error: Schurr requires a square matrix, input " << X->op_name << " is not square \n";
            Dimension(X); std::exit(1);
        }
        dim_equate(X, P); dim_equate(X, D); dim_equate(X, P_inv);
        if(X->total > total)
        {
            printf("Runtime Error: Schurr has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int rB = X->dim[0], rC = X->dim[1], rH = X->dim[2];
        const int tpb = THREADSPERBLOCK;
        const int bpg = (X->total+tpb-1)/tpb;
        dim3 grid((rH+BLOCK_SIZE-1)/BLOCK_SIZE, (rH+BLOCK_SIZE-1)/BLOCK_SIZE, rB * rC);
        compute(rB, rC, rH, tpb, bpg, grid);
        P->forward_called = true; D->forward_called = true; P_inv->forward_called = true;
    };

    P_inv->forward = [=]()
    { 
        if(P_inv->forward_called) return;
        if(X->dim[2] != X->dim[3])
        {
            std::cout << "Runtime Error: Schurr requires a square matrix, input " << X->op_name << " is not square \n";
            Dimension(X); std::exit(1);
        }
        dim_equate(X, P); dim_equate(X, D); dim_equate(X, P_inv);
        if(X->total > total)
        {
            printf("Runtime Error: Schurr has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int rB = X->dim[0], rC = X->dim[1], rH = X->dim[2];
        const int tpb = THREADSPERBLOCK;
        const int bpg = (X->total+tpb-1)/tpb;
        dim3 grid((rH+BLOCK_SIZE-1)/BLOCK_SIZE, (rH+BLOCK_SIZE-1)/BLOCK_SIZE, rB * rC);
        compute(rB, rC, rH, tpb, bpg, grid);
        P->forward_called = true; D->forward_called = true; P_inv->forward_called = true;
    };

    P->backward = [=]()
    {   
        const int rB = P->dim[0], rC = P->dim[1], rH = P->dim[2];
        dim3 grid((rH+BLOCK_SIZE-1)/BLOCK_SIZE, (rH+BLOCK_SIZE-1)/BLOCK_SIZE, rB * rC);
        bcmm<<<grid,block>>>(D->output, P_inv->output, Y, rB, rC, rH, rH, rH);
        bcmm<<<grid,block>>>(P->grad, Y, X->grad, rB, rC, rH, rH, rH, 1);
    };

    D->backward = [=]()
    {   
        const int rB = D->dim[0], rC = D->dim[1], rH = D->dim[2];
        dim3 grid((rH+BLOCK_SIZE-1)/BLOCK_SIZE, (rH+BLOCK_SIZE-1)/BLOCK_SIZE, rB * rC);
        bcmm<<<grid,block>>>(D->grad, P_inv->output, U, rB, rC, rH, rH, rH);
        bcmm<<<grid,block>>>(P->output,  U, X->grad, rB, rC, rH, rH, rH, 1);
    };

    P_inv->backward = [=]()
    {   
        const int rB = P_inv->dim[0], rC = P_inv->dim[1], rH = P_inv->dim[2];
        dim3 grid((rH+BLOCK_SIZE-1)/BLOCK_SIZE, (rH+BLOCK_SIZE-1)/BLOCK_SIZE, rB * rC);
        bcmm<<<grid,block>>>(D->output, P_inv->grad, U, rB, rC, rH, rH, rH);
        bcmm<<<grid,block>>>(P->output,  L, X->grad, rB, rC, rH, rH, rH, 1);
    };

    P->zero_grad   =  [=](){Zerograd(P); P->forward_called = false; D->forward_called = false;  P_inv->forward_called = false;};
    D->zero_grad   =  [=](){Zerograd(D); P->forward_called = false; D->forward_called = false;  P_inv->forward_called = false;};
    P_inv->zero_grad= [=](){Zerograd(P_inv); P->forward_called = false; D->forward_called = false;  P_inv->forward_called = false;};
    
    P->free = [=]()
    {
        P->clear();  cudaFree(Q);
        cudaFree(R); cudaFree(L);
        cudaFree(U); cudaFree(Y);
    };
    return {P,D,P_inv};
}

// ==================== Tensor Ops =================== //

graph RTGraphOperations::StandardNorm(const graph& X, const float max, const float mean, const float std)
{
    auto node = like(X, "Standard Normalization");
    const unsigned long long total = node->total;
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: StandardNorm has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        Write<<<bpg, tpb>>>(X->output, node->output, node->total);
        StdNorm<<<bpg,tpb>>>(node->output, max, mean, std, node->total);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        Accumulate<<<bpg,tpb>>>(node->grad, X->grad, node->total, max * std);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};    
    return node;
}

graph RTGraphOperations::Dropout(const graph& X, const float p, const bool eval)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const unsigned long long total = X->total;
    auto node = std::make_shared<NodeBackProp>("Dropout " + X->op_name, a,b,c,d,1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    std::random_device *rd = new std::random_device();
    float* mask = nullptr;
    if(!eval) SafeCudaMalloc("Dropout Mask", mask, node->total);
    node->forward = [=]()
    {
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: Dropout has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        const uint64_t seed =  ((uint64_t)rd->operator()() << 32) | rd->operator()();
        if (!eval) dropoutKernel<<<bpg,tpb>>>(X->output, mask,node->output, node->total,p, seed);
        else Write<<<bpg,tpb>>>(X->output, node->output, node->total);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        if (!eval) dropoutKernel<<<bpg,tpb>>>(X->output, mask,node->output, node->total,p,0,1);
        else Write<<<bpg,tpb>>>(node->grad, X->grad, node->total);
    };
    node->zero_grad = [=](){Zerograd(node);};
    node->free = [=]()
    {
        delete rd;
        cudaFree(mask);
        node->clear();
    };
    return node;
}

graph RTGraphOperations::HeadifytoChannel(const graph& X, const int heads)
{
    if (X->dim[1] != 1 || X->dim[3] % heads != 0)
    {
        std::cerr << "Headify: channel must be 1 and embed must be divisible by heads\n";
        Dimension(X); std::exit(1);
    }
    const int b = X->dim[0], seq = X->dim[2], embed = X->dim[3], head_dim = embed / heads;
    const unsigned long long total = X->total;
    auto node = std::make_shared<NodeBackProp>("Headified " + X->op_name, b, heads, seq, head_dim, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward  = [=]() mutable
    {
        if (X->dim[1] != 1 || X->dim[3] % heads != 0)
        {
            std::cerr << "Runtime Error: Headify: channel must be 1 and embed must be divisible by heads\n";
            Dimension(X); std::exit(1);
        }
        const int rb = X->dim[0], rseq = X->dim[2], rembed = X->dim[3], rhead_dim = rembed / heads;
        node->dim[0] = rb; node->dim[1] = heads; node->dim[2] = rseq; node->dim[3] = rhead_dim;
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: Headify has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        HeadifyColChannel<<<bpg, tpb>>>(X->output, node->output, rb, heads, rseq, rhead_dim, 0);
    };
    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        HeadifyColChannel<<<bpg, tpb>>>(node->grad, X->grad, node->dim[0], heads, node->dim[2], node->dim[3], 1);
    };
    node->zero_grad = [=](){ Zerograd(node); };
    node->free      = [=](){ node->clear(); };
    return node;
}

graph RTGraphOperations::DeHeadify(const graph& X)
{
    const int b = X->dim[0], heads = X->dim[1], seq = X->dim[2], head_dim = X->dim[3];
    const unsigned long long total = X->total;
    auto node = std::make_shared<NodeBackProp>("Deheadified " + X->op_name, b, 1, seq, heads * head_dim, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward  = [=]()
    {
        const int rb = X->dim[0], rheads = X->dim[1], rseq = X->dim[2], rhead_dim = X->dim[3];
        node->dim[0] = rb; node->dim[1] = 1; node->dim[2] = rseq; node->dim[3] = rheads * rhead_dim;
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: DeHeadify has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        HeadifyColChannel<<<bpg, tpb>>>(X->output, node->output, rb, rheads, rseq, rhead_dim, 2);
    };
    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        // X's dims are still valid here (same forward pass); heads/head_dim
        // must be re-read from X since node doesn't store the pre-merge split.
        HeadifyColChannel<<<bpg, tpb>>>(node->grad, X->grad, node->dim[0], X->dim[1], node->dim[2], X->dim[3], 3);
    };
    node->zero_grad = [=](){ Zerograd(node); };
    node->free      = [=](){ node->clear(); };
    return node;
}

graph RTGraphOperations::Permute(const graph& X, const int i0, const int i1, const int i2, const int i3)
{
    const int a = X->dim[0]; const int pa = X->dim[i0];
    const int b = X->dim[1]; const int pb = X->dim[i1];
    const int c = X->dim[2]; const int pc = X->dim[i2];
    const int d = X->dim[3]; const int pd = X->dim[i3];
    const unsigned long long total = X->total; // permutation preserves element count
    int inv_perm[4];
    int perm[4] = {i0, i1, i2, i3};
    for(int i = 0; i < 4; i++) {inv_perm[perm[i]] = i;}
    auto node = std::make_shared<NodeBackProp>("Permuted " + X->op_name, pa, pb, pc, pd, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        int dims[4] = {ra, rb, rc, rd};
        node->dim[0] = dims[i0]; node->dim[1] = dims[i1]; node->dim[2] = dims[i2]; node->dim[3] = dims[i3];
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: Permute has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1) / tpb;
        permute<<<bpg,tpb>>>(X->output, node->output, ra, rb, rc, rd, i0, i1, i2, i3);
    };
    
    node->backward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1) / tpb;
        permute<<<bpg,tpb>>>(node->grad, X->grad, ra, rb, rc, rd, inv_perm[0], inv_perm[1], inv_perm[2], inv_perm[3]);
    };
    
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Clamp(const graph& X, const float min, const float max)
{
    const int batch = X->dim[0], channels = X->dim[1], a = X->dim[2], b = X->dim[3];
    const unsigned long long total = X->total;

    auto node = std::make_shared<NodeBackProp>("Clamp", batch, channels, a, b, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: Clamp has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        clampKernel<<<bpg,tpb>>>(X->output,nullptr,node->output,min, max, node->total);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        clampKernel<<<bpg,tpb>>>(X->output, node->grad, X->grad,min, max, node->total,1);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::PositionalEncoding(const graph& t, const int d_model)
{ 
     if(d_model < 3)
    {
        std::cout << "D model must be greater than 2 for valid PEncoding, half_dim - 1 will be  < 1 otherwise \n";
        std::exit(1);
    }
    if(t->dim[1] != 1 || t->dim[2] != 1 || t->dim[3] != 1)
    {
        printf("Positional Encoding can only t of dim [B x 1]");
        Dimension(t);
        std::exit(1);
    }
    const unsigned long long total = t->dim[0] * d_model;
    auto node = std::make_shared<NodeBackProp>("SinoSuodalPosEncoding", t->dim[0], 1, 1, d_model, 1);
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->inputs = {};
    node->forward = [=]()
    {
        if(t->dim[1] != 1 || t->dim[2] != 1 || t->dim[3] != 1)
        {
            printf("Runtime Error: Positional Encoding requires t of dim [B x 1 x 1 x 1]");
            Dimension(t);
            std::exit(1);
        }
        node->dim[0] = t->dim[0]; node->dim[1] = 1; node->dim[2] = 1; node->dim[3] = d_model;
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: PositionalEncoding has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1) / tpb;
        PEncoding<<<bpg,tpb>>>(node->output, t->output, node->dim[0], d_model, node->total);
    };
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::MatrixPositionalEncoding(const graph& X, const int* start_idx)
{
    if (X->dim[1] != 1)
    {
        std::cerr << "MatrixPositionalEncoding expects input with channel dimension of 1\n";
        Dimension(X);
        std::exit(1);
    }

    const unsigned int batch = X->dim[0], rows = X->dim[2], cols = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Matrix SinoSuodal Positional Encoding", batch, 1, rows, cols, 1);
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const unsigned long long total = node->total;
    node->inputs = {X};
    node->forward = [=]()
    {
        if (X->dim[1] != 1)
        {
            std::cerr << "Runtime Error: MatrixPositionalEncoding expects input with channel dimension of 1\n";
            Dimension(X); std::exit(1);
        }
        
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: MatrixPositionalEncoding has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }

        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1) / tpb;
        if(!start_idx) MatPEncoding<<<bpg,tpb>>>(X->output, node->output,node->dim[0],node->dim[2],node->dim[3], node->total, 1);
        else MatPEncoding<<<bpg,tpb>>>(X->output, node->output,node->dim[0],node->dim[2],node->dim[3], node->total, *start_idx);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1) / tpb;
        Accumulate<<<bpg,tpb>>>(node->grad, X->grad, node->total);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::RoPE(const graph& X, const int* start_idx)
{
    if (X->dim[1] != 1 || X->dim[3] % 2 != 0)
    {
        std::cerr << "RoPE expects input with channel dimension of 1 and spatial dimension divisible by 2\n";
        Dimension(X);
        std::exit(1);
    }

    const unsigned int batch = X->dim[0], rows = X->dim[2], cols = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("RoPE", batch, 1, rows, cols, 1);
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const unsigned long long total = node->total;
    node->inputs = {X};
    node->forward = [=]()
    {
        if (X->dim[1] != 1 || X->dim[3] % 2 != 0)
        {
            std::cerr << "Runtime Error: RoPE expects input with channel dimension of 1 and spatial dimension divisible by 2\n";
            Dimension(X); std::exit(1);
        }
        
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: RoPE has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }

        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1) / tpb;
        if(!start_idx) RotaryPositionalEncoding<<<bpg,tpb>>>(X->output, node->output,node->dim[0], node->dim[1], node->dim[2],node->dim[3], 1, false);
        else RotaryPositionalEncoding<<<bpg,tpb>>>(X->output, node->output, node->dim[0],node->dim[1],node->dim[2], node->dim[3],*start_idx, false);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1) / tpb;
        if(!start_idx)RotaryPositionalEncoding<<<bpg,tpb>>>(node->grad, X->grad,node->dim[0],node->dim[1],node->dim[2], node->dim[3], 1, true);
        else RotaryPositionalEncoding<<<bpg,tpb>>>(node->grad, X->grad,node->dim[0],node->dim[1],node->dim[2], node->dim[3],*start_idx, true);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Broadcast_Add(const graph& A, const graph& B)
{
    if(A->dim[0] != B->dim[0] || A->dim[1] != B->dim[1])
    {
        std::cout << "Batch or Channel mismatch in broadcast add \n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }
    const int batch = A->dim[0], channels = A->dim[1], a = A->dim[2], b = A->dim[3];
    const int c = B->dim[2], d = B->dim[3];
    if(a % c != 0 || b % d != 0)
    {
        std::cout << "Spatial dimensions not divisible in broadcast add \n";
        std::cout << "A spatial: (" << a << ", " << b << "), B spatial: (" << c << ", " << d << ")\n";
        std::cout << "Requires: A_height % B_height == 0 and A_width % B_width == 0\n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }

    const unsigned long long total = A->total;
    const unsigned long long B_cap = B->total;

    auto node = std::make_shared<NodeBackProp>("Broadcast Add", batch, channels, a, b, 1);
    node->inputs = {A, B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        if(A->dim[0] != B->dim[0] || A->dim[1] != B->dim[1])
        {
            std::cout << "Runtime Error: Batch or Channel mismatch in broadcast add \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        if(A->dim[2] % B->dim[2] != 0 || A->dim[3] % B->dim[3] != 0)
        {
            std::cout << "Runtime Error: Spatial dimensions not divisible in broadcast add \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        dim_equate(A, node);
        if(A->total > total || B->total > B_cap)
        {
            printf("Runtime Error: Broadcast_Add has exceeded memory allocated capacity of (%llu,%llu) | assumed (%llu,%llu)", total, B_cap, (unsigned long long)A->total, (unsigned long long)B->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        broadcast_add_general<<<bpg,tpb>>>(A->output, B->output, node->output, node->dim[0], node->dim[1], node->dim[2], node->dim[3], B->dim[2], B->dim[3]);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        Accumulate<<<bpg,tpb>>>(node->grad, A->grad, node->total);
        const int Bt = B->total;
        broadcast_add_backward<<<(Bt+tpb-1)/tpb, tpb>>>(node->grad, B->grad, node->dim[0], node->dim[1], node->dim[2], node->dim[3], B->dim[2], B->dim[3]);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Bias_Add(const graph& A, const graph& B)
{
    if(B->dim[0] != 1 || B->dim[1] != 1 || B->dim[2] != 1 || A->dim[3] != B->dim[3])
    {
        std::cout << "Dimension mismatch in Bias_Add.. Bias must be a 1D vector matching at dim[3] \n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }

    const int batch = A->dim[0], channels = A->dim[1], a = A->dim[2], b = A->dim[3];
    const unsigned long long total = A->total;

    auto node = std::make_shared<NodeBackProp>("Bias Add", batch, channels, a, b, 1);
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        if(B->dim[0] != 1 || B->dim[1] != 1 || B->dim[2] != 1 || A->dim[3] != B->dim[3])
        {
            std::cout << "Runtime Error: Dimension mismatch in Bias_Add \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        dim_equate(A, node);
        if(A->total > total)
        {
            printf("Runtime Error: Bias_Add has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)A->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        Write<<<bpg,tpb>>>(A->output, node->output, node->total);
        BCumAdd<<<bpg,tpb>>>(node->output, B->output,node->dim[0],node->dim[1],node->dim[2],node->dim[3]);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        Accumulate<<<bpg,tpb>>>(node->grad, A->grad, node->total);
        BCompress<<<node->dim[3], tpb>>>(node->grad, B->grad, node->dim[0], node->dim[1], node->dim[2], node->dim[3]);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Broadcast_Channel(const graph& A, const graph& B)
{
    if(A->dim[1] != B->dim[3] || B->dim[1] != 1 || B->dim[2] != 1)
    {
        std::cout << "Channel mismatch in broadcast channel \n";
        std::cout << "Expected B shape: [B, 1, 1, channels], got ["<<B->dim[0]<<", "<<B->dim[1]<<", "<<B->dim[2]<<", "<<B->dim[3]<<"]\n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }
    
    const int batch = A->dim[0], channels = A->dim[1], a = A->dim[2], b = A->dim[3];
    const unsigned long long total = A->total;

    auto node = std::make_shared<NodeBackProp>("Broadcast Channel", batch, channels, a, b, 1);
    node->inputs = {A, B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        if(A->dim[1] != B->dim[3] || B->dim[1] != 1 || B->dim[2] != 1)
        {
            std::cout << "Runtime Error: Channel mismatch in broadcast channel \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        dim_equate(A, node);
        if(A->total > total)
        {
            printf("Runtime Error: Broadcast_Channel has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)A->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        broadcast_channel_add<<<bpg,tpb>>>(A->output, B->output, node->output, node->dim[0], node->dim[1], node->dim[2], node->dim[3]);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        dim3 grid(node->dim[1], node->dim[0]);
        Accumulate<<<bpg,tpb>>>(node->grad, A->grad, node->total);
        batch_channel_squeeze<<<grid,tpb>>>(node->grad, B->grad, node->dim[0], node->dim[1], node->dim[2], node->dim[3]);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::ExpM(const graph& X, const float threshold)
{
    if(X->dim[2] != X->dim[3])
    {
        std::cout << "Exponentiate Matrix can only be applied to square matrices, input" << X->op_name << " is not a square \n";
        Dimension(X);
        std::exit(1); 
    }

    const int batch = X->dim[0], channels = X->dim[1], a = X->dim[2];
    const unsigned long long total = X->total;
    auto node = std::make_shared<NodeBackProp>("Exponentiate", batch, channels, a, a, 1);
    auto buff = std::make_shared<NodeBackProp>("ExpM Buffer ", batch, channels, a, a, 1);
    auto gnode = std::make_shared<NodeBackProp>("Freschet grad", batch, channels, 2*a, 2*a, 1);
    auto gbuff = std::make_shared<NodeBackProp>("Freschet buff ",batch, channels, 2*a, 2*a, 1);
    const unsigned long long gtotal = gnode->total;

    node->inputs = {X};
    double* scale;
    double  scalar;
    int s, thresh_loop; float val;
    SafeCudaMalloc("Scale", scale, 1);
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);

    node->forward = [=]() mutable
    {   
        if(X->dim[2] != X->dim[3])
        {
            std::cout << "Runtime Error: ExpM requires a square matrix, input " << X->op_name << " is not a square \n";
            Dimension(X); std::exit(1);
        }
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: ExpM has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int rbatch = X->dim[0], rchannels = X->dim[1], ra = X->dim[2];
        buff->dim[0]=rbatch; buff->dim[1]=rchannels; buff->dim[2]=ra; buff->dim[3]=ra; buff->total = calc_total(buff);
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        dim3 grid((ra+BLOCK_SIZE-1)/BLOCK_SIZE,(ra+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels); 

        isNan(X);
        SumSquared<<<bpg,tpb>>>(scale, X->output, X->total);
        isNan<double>("Scale", scale, 1);
        cudaMemcpy(&scalar, scale, sizeof(double), cudaMemcpyDeviceToHost);
        s = max(0.0, ceil(log2(sqrt(scalar))));
        val = .5f;
        thresh_loop = 2;
        while(val > threshold)
        {
            val /= (float)(thresh_loop);
            thresh_loop += 1;
        }
        scalar = 1.0 / (double)(1 << (int)s);
        identityKernel<<<bpg,tpb>>>(node->output, rbatch, rchannels, ra); // I
        Scale_Write<<<bpg,tpb>>>(X->output, buff->output, node->total, scalar); // X / 2^s
        Accumulate<<<bpg,tpb>>>(buff->output, node->output, node->total); // 1 + X / 2^s
        for(int i = 2; i <= thresh_loop; i++)
        {
            bcmm<<<grid,block>>>(X->output, buff->output, buff->grad, rbatch, rchannels, ra, ra, ra, 0, 3, 3, 3, scalar);
            Accumulate<<<bpg,tpb>>>(buff->grad, node->output, node->total, 1.0/std::tgamma(i+1));
            Write<<<bpg,tpb>>>(buff->grad, buff->output, node->total);
        }

        for(int i = 0; i < s; i++)
        {
            bcmm<<<grid,block>>>(node->output, node->output, buff->output, rbatch, rchannels, ra, ra, ra);
            Write<<<bpg,tpb>>>(buff->output, node->output, node->total);
        }
    };

    node->backward = [=]() mutable
    {
        const int rbatch = X->dim[0], rchannels = X->dim[1], ra = X->dim[2];
        gnode->dim[0]=rbatch; gnode->dim[1]=rchannels; gnode->dim[2]=2*ra; gnode->dim[3]=2*ra; gnode->total = calc_total(gnode);
        gbuff->dim[0]=rbatch; gbuff->dim[1]=rchannels; gbuff->dim[2]=2*ra; gbuff->dim[3]=2*ra; gbuff->total = calc_total(gbuff);
        if(gnode->total > gtotal)
        {
            printf("Runtime Error: ExpM backward (Frechet) has exceeded memory allocated capacity of %llu | assumed %llu", gtotal, (unsigned long long)gnode->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        const int nbpg =(gnode->total+tpb-1)/tpb;
        dim3 ggrid((2*ra+BLOCK_SIZE-1)/BLOCK_SIZE,(2*ra+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels); 

        frechet_preparation<<<nbpg, tpb>>>(X->output, node->grad, gnode->output, rbatch, rchannels, ra);
        SumSquared<<<nbpg,tpb>>>(scale, gnode->output, gnode->total);
        cudaMemcpy(&scalar, scale, sizeof(double), cudaMemcpyDeviceToHost);
        s = max(0.0, ceil(log2(sqrt(scalar))));
        val = .5f;
        thresh_loop = 2;
        while(val > threshold) {val /= (float)(thresh_loop); thresh_loop += 1;}
        scalar = 1.0 / (double)(1 << (int)s);

        identityKernel<<<nbpg,tpb>>>(gnode->grad, rbatch, rchannels, 2*ra);
        Scale_Write<<<nbpg,tpb>>>(gnode->output, gbuff->output, gnode->total, scalar);
        Accumulate<<<nbpg,tpb>>>(gbuff->output, gnode->grad,    gnode->total);
        for(int i = 2; i <= thresh_loop; i++)
        {
            bcmm<<<ggrid,block>>>(gnode->output, gbuff->output, gbuff->grad, rbatch, rchannels, 2*ra, 2*ra, 2*ra, 0, 3, 3, 3, scalar);
            Accumulate<<<nbpg,tpb>>>(gbuff->grad, gnode->grad, gnode->total, 1.0/std::tgamma(i+1));
            Write<<<nbpg,tpb>>>(gbuff->grad, gbuff->output, gnode->total);
        }

        for(int i = 0; i < s; i++)
        {
            bcmm<<<ggrid,block>>>(gnode->grad,  gnode->grad, gbuff->output, rbatch, rchannels, 2*ra, 2*ra, 2*ra);
            Write<<<nbpg,  tpb>>>(gbuff->output,gnode->grad, gnode->total);
        }
        
        collect_frechet<<<bpg,tpb>>>(gnode->grad, X->grad, rbatch, rchannels, ra);
    };
    
    node->free = [=](){cudaFree(scale); node->clear(); buff->clear(); gnode->clear(); gbuff->clear();};
    node->zero_grad = [=](){Zerograd(node);};        
    return node;
}

graph RTGraphOperations::Exp(const graph& X)
{
    const int batch = X->dim[0], channels = X->dim[1], a = X->dim[2], b = X->dim[3];
    const unsigned long long total = X->total;

    auto node = std::make_shared<NodeBackProp>("Exponentiate", batch, channels, a, b, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: Exp has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        exponentiate<<<bpg,tpb>>>(X->output,nullptr,node->output, node->total);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        mulKernel<<<bpg,tpb>>>(node->output, node->grad, X->grad, node->total,true);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Log(const graph& X)
{
    const int batch = X->dim[0], channels = X->dim[1], a = X->dim[2], b = X->dim[3];
    const unsigned long long total = X->total;

    auto node = std::make_shared<NodeBackProp>("Logarithm", batch, channels, a, b, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: Log has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        natural_logarithm<<<bpg,tpb>>>(X->output,nullptr,node->output, node->total);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        natural_logarithm<<<bpg,tpb>>>(X->output,node->grad, X->grad, node->total,1);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Add(const graph& A, const graph& B, const bool last)
{
    if(A->dim[0] != B->dim[0] || A->dim[1] != B->dim[1] || A->dim[2] != B->dim[2] || A->dim[3] != B->dim[3])
    {
        std::cout << "Dimension mismatch in Add \n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }

    const unsigned int batch = A->dim[0], channels = A->dim[1], a = A->dim[2], b = A->dim[3];
    auto node = std::make_shared<NodeBackProp>("Add", batch, channels, a, b, 1);
    node->inputs = {A,B};
    const unsigned long long total = node->total;
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        dim_equate2(A, B, node);
        if(node->total > total)
        {
            printf("Runtime Error: Add has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        ScaleAdd<<<bpg,tpb>>>(A->output, B->output, node->output, 1.0, node->total);
        if(last) cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        if(last) fillKernel<<<bpg,tpb>>>(node->grad, 1.0f, node->total);
        Accumulate<<<bpg,tpb>>>(node->grad, A->grad, node->total);
        Accumulate<<<bpg,tpb>>>(node->grad, B->grad, node->total);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};     
    return node;
}

graph RTGraphOperations::Subtract(const graph& A, const graph& B, const bool last)
{
    if(A->dim[0] != B->dim[0] || A->dim[1] != B->dim[1] || A->dim[2] != B->dim[2] || A->dim[3] != B->dim[3])
    {
        std::cout << "Build Time Error: Dimension mismatch in subtract \n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }

    const unsigned int batch = A->dim[0], channels = A->dim[1], a = A->dim[2], b = A->dim[3];
    auto node = std::make_shared<NodeBackProp>(" Subtract", batch, channels, a, b, 1);
    const unsigned long long total = node->total;
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward = [=]()
    {
        dim_equate2(A, B, node);
        if(node->total > total)
        {
            printf("Runtime Error: Subtract has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        ScaleAdd<<<bpg,tpb>>>(A->output, B->output, node->output, -1.f, node->total);
        if(last) cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        if(last) fillKernel<<<bpg,tpb>>>(node->grad, 1.0f, node->total);
        Accumulate<<<bpg,tpb>>>(node->grad, A->grad, node->total,  1.f);
        Accumulate<<<bpg,tpb>>>(node->grad, B->grad, node->total, -1.f);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Multiply(const graph& A, const graph& B)
{
    if(A->dim[0] != B->dim[0] || A->dim[1] != B->dim[1] || A->dim[2] != B->dim[2] || A->dim[3] != B->dim[3])
    {
        std::cout << "Dimension mismatch in Multiply  \n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }

    const unsigned int batch = A->dim[0], channels = A->dim[1], a = A->dim[2], b = A->dim[3];
    auto node = std::make_shared<NodeBackProp>("Multiply", batch, channels, a, b, 1);
    const unsigned long long total = node->total;
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        dim_equate2(A, B, node);
        if(node->total > total)
        {
            printf("Runtime Error: Multiply has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        mulKernel<<<bpg,tpb>>>(A->output, B->output, node->output, node->total);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        mulKernel<<<bpg,tpb>>>(node->grad, B->output, A->grad, node->total, true);
        mulKernel<<<bpg,tpb>>>(node->grad, A->output, B->grad, node->total, true);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Min(const graph& A, const graph& B)
{
    if(A->dim[0] != B->dim[0] || A->dim[1] != B->dim[1] || A->dim[2] != B->dim[2] || A->dim[3] != B->dim[3])
    {
        std::cout << "Dimension mismatch in Add \n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }

    const int batch = A->dim[0], channels = A->dim[1], a = A->dim[2], b = A->dim[3];

    auto node = std::make_shared<NodeBackProp>("Min", batch, channels, a, b, 1);
    const unsigned long long total = node->total;
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    float* mask;
    SafeCudaMalloc("MasK", mask, node->total);
    node->forward = [=]()
    {
        dim_equate2(A, B, node);
        if(node->total > total)
        {
            printf("Runtime Error: Min has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        minKernel<<<bpg,tpb>>>(A->output, B->output,mask,nullptr, nullptr,node->output, node->total);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        minKernel<<<bpg,tpb>>>(A->output, B->output,mask, A->grad, B->grad, node->grad, node->total,1);
    };

    node->free = [=]()
    {
        cudaFree(mask);
        node->clear();
    };
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Max(const graph& A, const graph& B)
{
    if(A->dim[0] != B->dim[0] || A->dim[1] != B->dim[1] || A->dim[2] != B->dim[2] || A->dim[3] != B->dim[3])
    {
        std::cout << "Dimension mismatch in Add \n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }

    const unsigned int batch = A->dim[0], channels = A->dim[1], a = A->dim[2], b = A->dim[3];

    auto node = std::make_shared<NodeBackProp>("Max", batch, channels, a, b, 1);
    const unsigned long long total = node->total;
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    float* mask;
    SafeCudaMalloc("MasK", mask, node->total);
    node->forward = [=]()
    {
        dim_equate2(A, B, node);
        if(node->total > total)
        {
            printf("Runtime Error: Max has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        maxKernel<<<bpg,tpb>>>(A->output, B->output,mask,nullptr, nullptr,node->output, node->total);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        maxKernel<<<bpg,tpb>>>(A->output, B->output,mask, A->grad, B->grad, node->grad, node->total,1);
    };

    node->free = [=]()
    {
        cudaFree(mask);
        node->clear();
    };
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Transpose(const graph& X)
{
    const unsigned int batch = X->dim[0], channels = X->dim[1], a = X->dim[2], b = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Transposed" + X->op_name, batch, channels, b, a, 1);
    const unsigned long long total = node->total;
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward = [=]()
    {
        const int rbatch=X->dim[0], rchannels=X->dim[1], ra=X->dim[2], rb=X->dim[3];
        node->dim[0]=rbatch; node->dim[1]=rchannels; node->dim[2]=rb; node->dim[3]=ra;
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: Transpose has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        transpose<<<bpg,tpb>>>(X->output, node->output, rbatch, rchannels, ra, rb);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        transpose<<<bpg,tpb>>>(node->grad,X->grad,node->dim[0], node->dim[1],node->dim[3],node->dim[2],1);
    };
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::NthRow(const graph& X, const int* row) // 1 based indexing
{
    const unsigned int a = X->dim[0], b = X->dim[1], c = X->dim[2], d= X->dim[3];
    auto node = std::make_shared<NodeBackProp>(X->op_name + " Row", a,b,1,d, 1);
    const unsigned long long total = node->total;
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward = [=]()
    {
        node->dim[0]=X->dim[0]; node->dim[1]=X->dim[1]; node->dim[2]=1; node->dim[3]=X->dim[3];
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: NthRow has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        nth_row_kernel<<<bpg,tpb>>>(X->output, node->output, *row, X->dim[0],X->dim[1],X->dim[2],X->dim[3],false);
    };
    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        nth_row_kernel<<<bpg,tpb>>>(node->grad, X->grad, *row, X->dim[0],X->dim[1],X->dim[2],X->dim[3], true);
    };
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Last(const graph& X) // 1 based indexing
{
    const unsigned int a = X->dim[0], b = X->dim[1], c = X->dim[2], d= X->dim[3];
    auto node = std::make_shared<NodeBackProp>(X->op_name + " Row", a,b,1,d, 1);
    const unsigned long long total = node->total;
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward = [=]()
    {
        node->dim[0]=X->dim[0]; node->dim[1]=X->dim[1]; node->dim[2]=1; node->dim[3]=X->dim[3];
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: NthRow has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        nth_row_kernel<<<bpg,tpb>>>(X->output, node->output, X->dim[2], X->dim[0],X->dim[1],X->dim[2],X->dim[3],false);
    };
    
    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        nth_row_kernel<<<bpg,tpb>>>(node->grad, X->grad, X->dim[2], X->dim[0],X->dim[1],X->dim[2],X->dim[3], true);
    };
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::MeanSquaredError(const graph& prediction, const graph& target, const bool last)
{   
    bool val = true;
    for(int i = 0; i < 4; ++i) {if (prediction->dim[i] != target->dim[i]) {val = false;}}
    if(val == false)
    {
        std::cout << "Dimension mismatch \n MSE dimensions are: \n";
        Dimension(prediction); Dimension(target);
        std::exit(1);
    }

    auto node = std::make_shared<NodeBackProp>("MSE",1,1,1,1,1);
    node->inputs = {prediction, target};
    GB += (double)(prediction->total + target->total + 1) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    
    node->forward = [=]()
    {   
        if(calculate_loss || !last)
        {
            const int bpg = (prediction->total+tpb-1) / tpb;
            WriteValueAt(node, 0.0f, 0);
            scalar_mse_kernel<<<bpg, tpb>>>(prediction->output, target->output, node->output, prediction->total);
            if(last)
            {
                CheckError("Scalar MSE in MSE forward");
                cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
            } 
        }    
    };
    
    node->backward = [=]()
    {   
        const int bpg = (prediction->total+tpb-1) / tpb;
        deriv_mse_kernel<<<bpg,tpb>>>(prediction->output, target->output, node->grad, prediction->grad, target->total, last, false);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Entropy(const graph& X, const bool last)
{
    const unsigned int batch = X->dim[0], channels = X->dim[1], a = X->dim[2], b = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Entropy " + X->op_name,batch,channels,a,b,1);
    const unsigned long long total = node->total;
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const unsigned int max_total = X->total;

    node->forward = [=]()
    {
        dim_equate(X, node);
        if(X->total > total)
        {
            printf("Runtime Error: Entropy has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)X->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpg = (X->total+tpb-1)/tpb;
        e_kernel<<<bpg,tpb>>>(X->output,nullptr,node->output,X->total,last,false);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpg = (X->total+tpb-1)/tpb;
        e_kernel<<<bpg,tpb>>>(X->output, node->grad,node->output,X->total,last,true);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::MeanSquaredError(const graph& prediction, const float* target, const float* target_idx, const bool last)
{   
    if(prediction->dim[1] != 1 or prediction->dim[2] != 1)
    {
        std::cout << "Function defined to work for [B x 1 x 1 x W] \n";
        Dimension(prediction);
    }
    const unsigned long long total = prediction->total;
    auto node = std::make_shared<NodeBackProp>("MSE",1,1,1,1,1);
    node->inputs = {prediction};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    constexpr int tpb = THREADSPERBLOCK;
    
    node->forward = [=]()
    {   
        if(prediction->dim[1] != 1 or prediction->dim[2] != 1)
        {
            std::cout << "Runtime Error: Function defined to work for [B x 1 x 1 x W] \n";
            Dimension(prediction); std::exit(1);
        }
        if(prediction->total > total)
        {
            printf("Runtime Error: MSE (idx) has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)prediction->total);
            std::exit(1);
        }
        const int batch = prediction->dim[0], width = prediction->dim[3];
        const int bpg = (batch + tpb - 1) / tpb;
        WriteValueAt(node, 0.0f, 0);
        idx_mse_kernel<<<bpg,tpb>>>(prediction->output, target, target_idx, node->output, batch,width);  
    };   
    
    node->backward = [=]()
    {   
        const int batch = prediction->dim[0], width = prediction->dim[3];
        const int bpg = (batch + tpb - 1) / tpb;
        idx_mse_backward<<<bpg,tpb>>>(prediction->output, target, target_idx, nullptr, prediction->grad, batch,width,last,false);
    };
    
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);}; 
    return node;
}

graph RTGraphOperations::CrossEntropy(const graph& prediction, const graph& target, const bool last)
{   
    bool val = true;
    for(int i = 0; i < 4; ++i) 
    {
        if (prediction->dim[i] != target->dim[i]) {val = false;}
    }
    
    if(val == false)
    {
        std::cout << "Dimension mismatch \n CrossEntropy dimensions are: \n";
        Dimension(prediction); Dimension(target);
        std::exit(1);
    }
    
    const unsigned long long total = prediction->total;
    auto node = std::make_shared<NodeBackProp>("Cross Entropy Loss",1,1,1,1,1);
    node->inputs = {prediction, target};
    GB += (double)(node->total + target->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {   
        if(calculate_loss || !last)
        {
            for(int i = 0; i < 4; ++i)
            {
                if(prediction->dim[i] != target->dim[i])
                {
                    std::cout << "Runtime Error: Dimension mismatch in CrossEntropy \n";
                    Dimension(prediction); Dimension(target); std::exit(1);
                }
            }
            if(prediction->total > total)
            {
                printf("Runtime Error: CrossEntropy has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)prediction->total);
                std::exit(1);
            }
            const int tpb = THREADSPERBLOCK;
            WriteValueAt(node,0.0f,0);
            scalar_ce_kernel<<<(prediction->total+tpb-1)/tpb, tpb>>>(prediction->output, target->output, node->output, prediction->total);
            ScaleValue(node->output, (float)prediction->dim[3], 1);
            if(last) cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
            else loss = 100.0f;
        }
    };

    node->backward = [=]()
    {   
        const int tpb = THREADSPERBLOCK;
        const int bpg = (prediction->total+tpb-1)/tpb;
        deriv_ce_kernel<<<bpg,tpb>>>(prediction->output,target->output,node->grad,prediction->grad,target->total,last,false);
        isNan(prediction, 1);
        CheckError("derivative of CE in CE backward");
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::SoftMaxCrossEntropy(const graph& prediction, const graph& target, const bool last)
{   
    bool val = true;
    for(int i = 0; i < 4; ++i) {if (prediction->dim[i] != target->dim[i]) {val = false;}}
    if(val == false)
    {
        std::cout << "Dimension mismatch \n CrossEntropy dimensions are: \n";
        Dimension(prediction); Dimension(target);
        std::exit(1);
    }
    
    const int batch = target->dim[0], channels = target->dim[1], c = target->dim[2], d = target->dim[3];
    const unsigned long long total = prediction->total;
    auto node = std::make_shared<NodeBackProp>("SoftMaxCrossEntropy Loss",1,1,1,1,1);
    node->inputs = {prediction, target};
    float* softmax_arr, *maxArr, *softmax;
    SafeCudaMalloc("Softmax array", softmax_arr, batch*channels*c);
    SafeCudaMalloc("Max array", maxArr, batch*channels*c);
    SafeCudaMalloc("SoftMax", softmax, prediction->total); // sized to capacity, not the (1,1,1,1) loss node
    GB += (double)(target->total + 1) * sizeof(float) / (1ULL << 30);
    
    node->forward = [=]()
    {   
        if(calculate_loss || !last)
        {
            for(int i = 0; i < 4; ++i)
            {
                if(prediction->dim[i] != target->dim[i])
                {
                    std::cout << "Runtime Error: Dimension mismatch in SoftMaxCrossEntropy \n";
                    Dimension(prediction); Dimension(target); std::exit(1);
                }
            }
            if(prediction->total > total)
            {
                printf("Runtime Error: SoftMaxCrossEntropy has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)prediction->total);
                std::exit(1);
            }
            const int rbatch = prediction->dim[0], rchannels = prediction->dim[1], rc = prediction->dim[2], rd = prediction->dim[3];
            const int tpb = THREADSPERBLOCK;
            const int bpg = (prediction->total+tpb-1) / tpb;
            SoftMax(prediction->output, softmax_arr, softmax, maxArr, rbatch,rchannels,rc,rd,0);
            WriteValueAt(node,0.0f,0);
            scalar_ce_kernel<<<bpg,tpb>>>(softmax,target->output,node->output,prediction->total);
            if(last) cudaMemcpy(&loss,node->output,sizeof(float),cudaMemcpyDeviceToHost);
        }
    };

    node->backward = [=]()
    {   
        const int tpb = THREADSPERBLOCK;
        const int bpg = (prediction->total+tpb-1) / tpb;
        ScaleAdd<<<bpg,tpb>>>(softmax, target->output, prediction->grad,-1.0f, target->total);
        if(!last) ScalePtr(prediction->grad, node->grad, prediction->total);
        ScaleValue(prediction->grad, (float)prediction->dim[0], prediction->total, 1);
    };

    node->free = [=]()
    {
        node->clear();
        cudaFree(softmax);
        cudaFree(softmax_arr);
        cudaFree(maxArr);
    };
    
    node->zero_grad = [=](){Zerograd(node);};

    return node;
}

graph RTGraphOperations::NCE(const graph& X, const int num_pos, const int num_neg) // []
{
    if(X->dim[1] != 1 || X->dim[2] != 1)
    {
        std::cout << "Function only works on shape [B x 1 x 1 x K] \n ";
        Dimension(X);
    }
    if(1 + num_pos + num_neg != X->dim[3])
    {
        printf("Layout issue in the last dimension... Expected 1 + num_pos: %u + num_neg: %u = %u | Last dim: %u",
        (unsigned int)num_pos, (unsigned int)num_neg, (unsigned int)(1+num_pos+num_neg), (unsigned int)X->dim[3]);
        std::exit(1);
    }
    
    const unsigned long long total = X->dim[0] * num_pos;
    auto node = std::make_shared<NodeBackProp>("NCE", X->dim[0], 1, 1, num_pos, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        if(X->dim[1] != 1 || X->dim[2] != 1 || 1 + num_pos + num_neg != X->dim[3])
        {
            std::cout << "Runtime Error: NCE layout mismatch \n";
            Dimension(X); std::exit(1);
        }
        node->dim[0] = X->dim[0]; node->dim[1]=1; node->dim[2]=1; node->dim[3]=num_pos;
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: NCE has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;
        const int bpgf = (node->total+tpb-1)/tpb;
        nceKernel<<<bpgf,tpb>>>(X->output, node->output, num_pos, num_neg, node->dim[0]);
    };

    node->backward = [=]()
    {
        const int tpb = THREADSPERBLOCK;
        const int bpgb = (node->dim[0]*X->dim[3] +tpb-1)/tpb;
        nceDerivKernel<<<bpgb,tpb>>>(X->output, node->grad, X->grad, num_pos, num_neg, node->dim[0]);
    };
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::CSInfoNCE(const graph& prediction, const int num_pos, const int num_neg, const float temperature, const bool last) 
{        
    // Composed entirely of already-runtime-safe ops above; no direct kernel
    // launches here, so it inherits correct runtime-resize behavior for free.
    auto z_norm  = RMSNorm(prediction, 0);
    auto z_first = NthRow(z_norm, 0);
    auto similarity = Scale(BMMABT(z_first, z_norm), temperature);
    auto infonce = NCE(similarity, num_pos, num_neg);
    return BATCHMEAN(infonce);
}

graph RTGraphOperations::ContrastLearningTarget(const int batch) // Output matrix: [[1,1,-1],[1,1,-1],[-1,-1,1]]
{   
    // `batch` is a compile-time scalar parameter (not read off a graph node),
    // so there is no runtime shape to re-derive here.
    auto node = std::make_shared<NodeBackProp>("Contrastive Learning Target", batch,1,3,3,1);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total + tpb-1) / tpb;
    cl_target<<<bpg,tpb>>>(node->output, batch, node->total); 
    CheckError("Initializing Target");
    node->forward = [=](){return;};
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::BMM(const graph& A, const graph& B)     // m x n * n x p = m x p
{
    if(A->dim[3] != B->dim[2])
    {
        std::cout << "Dimension mismatch in BMM \n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }
    
    const bool batch_compatible = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
    const bool channel_compatible = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
    if (!(batch_compatible && channel_compatible))
    {
        std::cout << "Batch and Channel mismatch in BMM...\n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }

    const int cap_batch = (A->dim[0] > B->dim[0]) ? A->dim[0] : B->dim[0];
    const int cap_channels = (A->dim[1] > B->dim[1]) ? A->dim[1] : B->dim[1];
    const int m = A->dim[2], p = B->dim[3];
    const unsigned long long total = cap_batch * cap_channels * m * p;
    auto node = std::make_shared<NodeBackProp>("BMM", cap_batch, cap_channels, m, p, 1);
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);

    node->forward = [=]()
    {   
        if(A->dim[3] != B->dim[2])
        {
            std::cout << "Runtime Error: Dimension mismatch in BMM \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        const bool rbatch_ok = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
        const bool rchan_ok  = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
        if(!(rbatch_ok && rchan_ok))
        {
            std::cout << "Runtime Error: Batch and Channel mismatch in BMM \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        const int rA_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
        const int rB_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
        const int rC_case = (rA_case > rB_case) ? rA_case : rB_case;
        const int rbatch = (A->dim[0] > B->dim[0]) ? A->dim[0] : B->dim[0];
        const int rchannels = (A->dim[1] > B->dim[1]) ? A->dim[1] : B->dim[1];
        const int rm = A->dim[2], rn = A->dim[3], rp = B->dim[3];
        node->dim[0]=rbatch; node->dim[1]=rchannels; node->dim[2]=rm; node->dim[3]=rp;
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: BMM has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        dim3 grid((rp+BLOCK_SIZE-1)/BLOCK_SIZE,(rm+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);
        bcmm<<<grid, block>>>(A->output, B->output, node->output, rbatch, rchannels, rm, rn, rp, 0, rA_case, rB_case, rC_case);
    };

    node->backward = [=]()
    {
        const int rA_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
        const int rB_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
        const int rC_case = (rA_case > rB_case) ? rA_case : rB_case;
        const int rbatch = node->dim[0], rchannels = node->dim[1], rm = node->dim[2], rp = node->dim[3], rn = A->dim[3];
        dim3 grid_dA((rn+BLOCK_SIZE-1)/BLOCK_SIZE,(rm+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);   
        dim3 grid_dB((rp+BLOCK_SIZE-1)/BLOCK_SIZE,(rn+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);
        bcmmABT<<<grid_dA, block>>>(node->grad, B->output, A->grad, rbatch, rchannels, rm, rp, rn, 1, rC_case, rB_case, rA_case);
        bcmmATB<<<grid_dB, block>>>(A->output, node->grad, B->grad,rbatch, rchannels,  rn, rm, rp, 1, rA_case, rC_case, rB_case);
    };
        
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::BMMABT(const graph& A, const graph& B)  // m x n * p x n = m x p
{
    if(A->dim[3] != B->dim[3])
    {
        std::cout << "Dimension mismatch in BMMABT \n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }

    const bool batch_compatible = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
    const bool channel_compatible = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
    if (!(batch_compatible && channel_compatible))
    {
        std::cout << "Batch and Channel mismatch in BMMABT...\n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }

    const int cap_batch = (A->dim[0] > B->dim[0]) ? A->dim[0] : B->dim[0];
    const int cap_channels = (A->dim[1] > B->dim[1]) ? A->dim[1] : B->dim[1];
    const int m = A->dim[2], p = B->dim[2];
    const unsigned long long total = cap_batch * cap_channels * m * p;
    auto node = std::make_shared<NodeBackProp>("BMMABT", cap_batch, cap_channels, m, p, 1);
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);

    node->forward = [=]()
    {   
        if(A->dim[3] != B->dim[3])
        {
            std::cout << "Runtime Error: Dimension mismatch in BMMABT \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        const bool rbatch_ok = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
        const bool rchan_ok  = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
        if(!(rbatch_ok && rchan_ok))
        {
            std::cout << "Runtime Error: Batch and Channel mismatch in BMMABT \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        const int rA_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
        const int rB_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
        const int rC_case = (rA_case > rB_case) ? rA_case : rB_case;
        const int rbatch = (A->dim[0] > B->dim[0]) ? A->dim[0] : B->dim[0];
        const int rchannels = (A->dim[1] > B->dim[1]) ? A->dim[1] : B->dim[1];
        const int rm = A->dim[2], rn = A->dim[3], rp = B->dim[2];
        node->dim[0]=rbatch; node->dim[1]=rchannels; node->dim[2]=rm; node->dim[3]=rp;
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: BMMABT has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        dim3 grid((rp+BLOCK_SIZE-1)/BLOCK_SIZE,(rm+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);
        bcmmABT<<<grid, block>>>(A->output, B->output, node->output, rbatch,rchannels,rm,rn,rp,0, rA_case, rB_case, rC_case);
    };

    node->backward = [=]()
    {
        const int rA_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
        const int rB_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
        const int rC_case = (rA_case > rB_case) ? rA_case : rB_case;
        const int rbatch = node->dim[0], rchannels = node->dim[1], rm = node->dim[2], rp = node->dim[3], rn = A->dim[3];
        dim3 grid_dA((rn+BLOCK_SIZE-1)/BLOCK_SIZE,(rm+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);   
        dim3 grid_dB((rp+BLOCK_SIZE-1)/BLOCK_SIZE,(rn+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);
        bcmm<<<grid_dA, block>>>(node->grad,B->output,A->grad,rbatch,rchannels,rm,rp,rn,1,rC_case,rB_case,rA_case);
        bcmmT<<<grid_dB, block>>>(A->output,node->grad,B->grad,rbatch,rchannels,rn,rm,rp,1,rA_case,rC_case,rB_case);
    };
        
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::BMMATB(const graph& A, const graph& B)  // n x m * n x p = m x p
{
    if(A->dim[2] != B->dim[2])
    {
        std::cout << "Dimension mismatch in BMM \n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }
    const bool batch_compatible = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
    const bool channel_compatible = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
    if (!(batch_compatible && channel_compatible))
    {
        std::cout << "Batch and Channel mismatch in BMMATB...\n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }

    const int cap_batch = (A->dim[0] > B->dim[0]) ? A->dim[0] : B->dim[0];
    const int cap_channels = (A->dim[1] > B->dim[1]) ? A->dim[1] : B->dim[1];
    const int m = A->dim[3], p = B->dim[3];
    const unsigned long long total = cap_batch * cap_channels * m * p;
    auto node = std::make_shared<NodeBackProp>("BMMATB", cap_batch, cap_channels, m, p, 1);
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);

    node->forward = [=]()
    {   
        if(A->dim[2] != B->dim[2])
        {
            std::cout << "Runtime Error: Dimension mismatch in BMMATB \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        const bool rbatch_ok = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
        const bool rchan_ok  = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
        if(!(rbatch_ok && rchan_ok))
        {
            std::cout << "Runtime Error: Batch and Channel mismatch in BMMATB \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        const int rA_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
        const int rB_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
        const int rC_case = (rA_case > rB_case) ? rA_case : rB_case;
        const int rbatch = (A->dim[0] > B->dim[0]) ? A->dim[0] : B->dim[0];
        const int rchannels = (A->dim[1] > B->dim[1]) ? A->dim[1] : B->dim[1];
        const int rm = A->dim[3], rn = A->dim[2], rp = B->dim[3];
        node->dim[0]=rbatch; node->dim[1]=rchannels; node->dim[2]=rm; node->dim[3]=rp;
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: BMMATB has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        dim3 grid((rp+BLOCK_SIZE-1)/BLOCK_SIZE,(rm+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);
        bcmmATB<<<grid, block>>>(A->output, B->output, node->output,rbatch,rchannels,rm,rn,rp,0, rA_case, rB_case, rC_case);
    };

    node->backward = [=]()
    {
        const int rA_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
        const int rB_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
        const int rC_case = (rA_case > rB_case) ? rA_case : rB_case;
        const int rbatch = node->dim[0], rchannels = node->dim[1], rm = node->dim[2], rp = node->dim[3], rn = A->dim[2];
        dim3 grid_dA((rn+BLOCK_SIZE-1)/BLOCK_SIZE,(rm+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);   
        dim3 grid_dB((rp+BLOCK_SIZE-1)/BLOCK_SIZE,(rn+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);
        bcmmT<<<grid_dA, block>>>(node->grad, B->output, A->grad, rbatch, rchannels, rm, rp, rn, 1, rC_case, rB_case, rA_case);
        bcmm<<<grid_dB, block>>>(A->output, node->grad, B->grad,rbatch, rchannels,   rn, rm, rp, 1, rA_case, rC_case, rB_case);
    };
        
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}
 
graph RTGraphOperations::BMMT(const graph& A, const graph& B) // n x m * p x n = m x p
{
    if(A->dim[2] != B->dim[3])
    {
        std::cout << "Dimension mismatch in BMMT \n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }
    
    const bool batch_compatible = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
    const bool channel_compatible = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
    if (!(batch_compatible && channel_compatible))
    {
        std::cout << "Batch and Channel mismatch in BMMT...\n";
        Dimension(A); Dimension(B);
        std::exit(1);
    }
    
    const int cap_batch = (A->dim[0] > B->dim[0]) ? A->dim[0] : B->dim[0];
    const int cap_channels = (A->dim[1] > B->dim[1]) ? A->dim[1] : B->dim[1];
    const int m = A->dim[3], p = B->dim[2];
    const unsigned long long total = cap_batch * cap_channels * m * p;
    auto node = std::make_shared<NodeBackProp>("BMMT", cap_batch, cap_channels, m, p, 1);
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    
    node->forward = [=]()
    {   
        if(A->dim[2] != B->dim[3])
        {
            std::cout << "Runtime Error: Dimension mismatch in BMMT \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        const bool rbatch_ok = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
        const bool rchan_ok  = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
        if(!(rbatch_ok && rchan_ok))
        {
            std::cout << "Runtime Error: Batch and Channel mismatch in BMMT \n";
            Dimension(A); Dimension(B); std::exit(1);
        }
        const int rA_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
        const int rB_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
        const int rC_case = (rA_case > rB_case) ? rA_case : rB_case;
        const int rbatch = (A->dim[0] > B->dim[0]) ? A->dim[0] : B->dim[0];
        const int rchannels = (A->dim[1] > B->dim[1]) ? A->dim[1] : B->dim[1];
        const int rm = A->dim[3], rn = A->dim[2], rp = B->dim[2];
        node->dim[0]=rbatch; node->dim[1]=rchannels; node->dim[2]=rm; node->dim[3]=rp;
        node->total = calc_total(node);
        if(node->total > total)
        {
            printf("Runtime Error: BMMT has exceeded memory allocated capacity of %llu | assumed %llu", total, (unsigned long long)node->total);
            std::exit(1);
        }
        dim3 grid((rp+BLOCK_SIZE-1)/BLOCK_SIZE,(rm+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);
        bcmmT<<<grid, block>>>(A->output, B->output, node->output,rbatch,rchannels,rm,rn,rp,0, rA_case, rB_case, rC_case);
    };

    node->backward = [=]()
    {
        const int rA_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
        const int rB_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
        const int rC_case = (rA_case > rB_case) ? rA_case : rB_case;
        const int rbatch = node->dim[0], rchannels = node->dim[1], rm = node->dim[2], rp = node->dim[3], rn = A->dim[2];
        dim3 grid_dA((rn+BLOCK_SIZE-1)/BLOCK_SIZE,(rm+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);   
        dim3 grid_dB((rp+BLOCK_SIZE-1)/BLOCK_SIZE,(rn+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);
        bcmmATB<<<grid_dA, block>>>(node->grad, B->output, A->grad, rbatch, rchannels, rm, rp, rn, 1, rC_case, rB_case, rA_case);
        bcmmABT<<<grid_dB, block>>>(A->output, node->grad, B->grad, rbatch, rchannels, rn, rm, rp, 1, rA_case, rC_case, rB_case);
    };
        
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::SOFTMAX(const graph& X, const int type) // type 0: row-wise, type 1: column-wise
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Softmax", a, b, c, d, 1);
    node->inputs = {X};
    const unsigned long long total    = node->total;
    const unsigned int cap_arr_size = (type == 0) ? a*b*c : a*b*d;
    float *arr, *maxArr;
    GB += (double)(total + cap_arr_size + cap_arr_size) * sizeof(float) / (1ULL << 30);
    SafeCudaMalloc("Softmax array", arr, cap_arr_size);
    SafeCudaMalloc("Max array", maxArr, cap_arr_size);

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const unsigned long long rtotal    = X->total;
        const unsigned int r_arr_size = (type == 0) ? ra*rb*rc : ra*rb*rd;
        if (rtotal > total || r_arr_size > cap_arr_size)
        {
            printf("Runtime Error: Softmax has exceeded allocated capacity (total %llu assumed %llu | arr %u assumed %u)\n",
                   total, rtotal, cap_arr_size, r_arr_size);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        //isNan(X);
        SoftMax(X->output, arr, node->output, maxArr, ra, rb, rc, rd, type);
        //CheckError("Softmax forward");
    };

    node->backward = [=]()
    {
        deriv_SoftMax(node->output, node->grad, X->grad, node->dim[0], node->dim[1], node->dim[2], node->dim[3], type);
        //CheckError("Deriv Softmax in Softmax");
    };

    node->free = [=]()
    {
        node->clear();
        cudaFree(arr);
        cudaFree(maxArr);
    };

    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::SOFTMASK(const graph& X, const int type) // type 0: row-wise, type 1: column-wise
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Softmask", a,b,c,d, 1);
    node->inputs = {X};
    const unsigned long long total    = node->total;
    const unsigned int cap_arr_size = (type == 0) ? a*b*c : a*b*d;
    float *arr, *maxArr;
    SafeCudaMalloc("Softmask array", arr, cap_arr_size);
    SafeCudaMalloc("Max array", maxArr, cap_arr_size);
    GB += (double)(total + cap_arr_size + cap_arr_size) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const unsigned long long rtotal    = X->total;
        const unsigned int r_arr_size = (type == 0) ? ra*rb*rc : ra*rb*rd;
        if (rtotal > total || r_arr_size > cap_arr_size)
        {
            printf("Runtime Error: Softmask has exceeded allocated capacity (total %llu assumed %llu | arr %u assumed %u)\n",
                   total, rtotal, cap_arr_size, r_arr_size);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;

        isNan(X);
        SoftMask(X->output, arr, node->output, maxArr, ra, rb, rc, rd, type);
        isNan(node);
        CheckError("Softmask forward");
    };

    node->backward = [=]()
    {
        deriv_SoftMax(node->output, node->grad, X->grad, node->dim[0], node->dim[1], node->dim[2], node->dim[3], type);
        //CheckError("Deriv Softmask in Softmask");
    };

    node->free = [=]()
    {
        node->clear();
        cudaFree(arr);
        cudaFree(maxArr);
    };

    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::GatherAction(const graph& X, const graph& actions) // Actions is a no grad function
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Gathering "+X->op_name+" Actions",a,b,c,1,1);
    node->inputs = {X,actions};
    const unsigned long long total = node->total; // a*b*c
    GB += (double)total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const unsigned long long rtotal = ra*rb*rc;
        if (rtotal > total)
        {
            printf("Runtime Error: GatherAction has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=1;
        node->total = rtotal;
        const int r_total_by_last = X->total / rd;
        const int bpg = (ra+tpb-1)/tpb;
        getactionKernel<<<bpg,tpb>>>(X->output, actions->output, node->output, rd, r_total_by_last, false);
    };

    node->backward = [=]()
    {
        const int ra = node->dim[0];
        const int rd = X->dim[3];
        const int r_total_by_last = X->total / rd;
        const int bpg = (ra+tpb-1)/tpb;
        getactionKernel<<<bpg,tpb>>>(node->grad, actions->output, X->grad, rd, r_total_by_last, true);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Scale(const graph& input, const float scale, const bool last)
{
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    auto node = std::make_shared<NodeBackProp>("Scale", a,b,c,d, 1);
    node->inputs = {input};
    const unsigned long long total = node->total;
    GB += (double)total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;

    node->forward = [=]()
    {
        const int ra = input->dim[0], rb = input->dim[1], rc = input->dim[2], rd = input->dim[3];
        const unsigned long long rtotal = input->total;
        if (rtotal > total)
        {
            printf("Runtime Error: Scale has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;
        //isNan(input);
        Scale_Write<<<bpg,tpb>>>(input->output, node->output, rtotal, scale);
        //CheckError("Scale Value in Scale forward");
    };

    node->backward = [=]()
    {
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;
        if(last) fillKernel<<<bpg,tpb>>>(node->grad, 1.0f, rtotal);
        Accumulate<<<bpg,tpb>>>(node->grad, input->grad, rtotal, scale);
        //CheckError("Deriv Scale in Scale");
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Scalar_Multiply(const graph& input, const graph& scale, const bool last)
{
    bool condition = true;
    for(int i = 1; i < 4; i++) {if(scale->dim[i] != 1) condition  = false;}
    if(!condition) std::cout << "Scalar multiply only works for scale of shape [B x 1] or [1] \n";
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    auto node = std::make_shared<NodeBackProp>("Scale", a,b,c,d, 1);
    node->inputs = {input};
    const unsigned long long total = node->total;
    GB += (double)total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;

    node->forward = [=]()
    {
        const int ra = input->dim[0], rb = input->dim[1], rc = input->dim[2], rd = input->dim[3];
        const unsigned long long rtotal = input->total;
        if (rtotal > total)
        {
            printf("Runtime Error: Scalar_Multiply has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;
        //isNan(input);
        if(ra == 1) Scale_Write<<<bpg,tpb>>>(input->output, node->output, rtotal, scale->output);
        else        Scale_Write<<<bpg,tpb>>>(input->output, node->output, ra, rtotal, scale->output);
        //CheckError("Scale Value in Scale forward");
    };

    node->backward = [=]()
    {
        const int ra = node->dim[0];
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;
        if(last) fillKernel<<<bpg,tpb>>>(node->grad, 1.0f, rtotal);
        if(ra == 1) Accumulate<<<bpg,tpb>>>(node->grad, input->grad, rtotal, scale->output);
        else        AccumulateB<<<bpg,tpb>>>(node->grad, input->grad, scale->output, ra, rtotal);
        //CheckError("Deriv Scale in Scale");
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Constant(const float constant, const bool clearable)
{
    auto node = std::make_shared<NodeBackProp>(std::to_string(constant), 1,1,1,1,1);
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    WriteValueAt(node, constant, 0);
    node->forward = [=](){return;};
    node->backward = [=](){return;};
    node->free =  [=](){if(clearable) node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::Constant_like(const graph& X, const float constant)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Noise", a,b,c,d,1);
    node->inputs = {X};
    const unsigned long long total = node->total;
    GB += (double)total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const unsigned long long rtotal = X->total;
        if (rtotal > total)
        {
            printf("Runtime Error: Constant_like has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;
        fillKernel<<<bpg,tpb>>>(node->output, constant, rtotal);
    };
    node->backward = [=](){return;};
    node->free =  [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::GaussianNoise_like(const graph& X, const float mean, const float std)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Noise", a,b,c,d,1);
    node->inputs = {X};
    const unsigned long long total = node->total;
    GB += (double)total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    std::mt19937 rng{std::random_device{}()};

    node->forward = [=]() mutable
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const unsigned long long rtotal = X->total;
        if (rtotal > total)
        {
            printf("Runtime Error: GaussianNoise_like has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;
        //isNan(X);
        GaussianNoise<<<bpg,tpb>>>(node->output,mean,std,rtotal, (uint64_t)rng());
        //CheckError("Scale Value in Scale forward");
    };
    node->backward = [=](){return;};
    node->free =  [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::UniformNoise_like(const graph& X, const float min, const float max)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Noise", a,b,c,d,1);
    node->inputs = {X};
    const unsigned long long total = node->total;
    GB += (double)total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    std::mt19937 rng{std::random_device{}()};

    node->forward = [=]() mutable
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const unsigned long long rtotal = X->total;
        if (rtotal > total)
        {
            printf("Runtime Error: UniformNoise_like has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;
        //isNan(X);
        UnifNoise<<<bpg,tpb>>>(node->output, min, max, rtotal, (uint64_t)rng());
        //CheckError("Scale Value in Scale forward");
    };
    node->backward = [=](){return;};
    node->free =  [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::RELU(const graph& input)
{
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("ReLU", a,b,c,d, 1);
    node->inputs = {input};
    const unsigned long long total = node->total;
    GB += (double)total * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        const int ra = input->dim[0], rb = input->dim[1], rc = input->dim[2], rd = input->dim[3];
        const unsigned long long rtotal = input->total;
        if (rtotal > total)
        {
            printf("Runtime Error: ReLU has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;
        //isNan(input);
        ReLU<<<bpg,tpb>>>(input->output,node->output, rtotal);
        //CheckError("RELU in RELU forward");
    };

    node->backward = [=]()
    {
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;
        deriv_ReLU<<<bpg,tpb>>>(input->output, node->grad,input->grad,rtotal);
        //CheckError("Deriv ReLU in RELU");
    };

    node->free =  [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::SILU(const graph& input)
{
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("SiLU", a,b,c,d, 1);
    node->inputs = {input};
    const unsigned long long total = node->total;
    GB += (double)total * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        const int ra = input->dim[0], rb = input->dim[1], rc = input->dim[2], rd = input->dim[3];
        const unsigned long long rtotal = input->total;
        if (rtotal > total)
        {
            printf("Runtime Error: SiLU has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;
        //isNan(input);
        SiLU<<<bpg,tpb>>>(input->output,node->output, rtotal);
        //CheckError("RELU in RELU forward");
    };

    node->backward = [=]()
    {
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;
        deriv_SiLU<<<bpg,tpb>>>(input->output, node->grad,input->grad,rtotal);
        //CheckError("Deriv ReLU in RELU");
    };

    node->free =  [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::TANH(const graph& input)
{
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("TANH", a,b,c,d, 1);
    node->inputs = {input};
    const unsigned long long total = node->total;
    GB += (double)total * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        const int ra = input->dim[0], rb = input->dim[1], rc = input->dim[2], rd = input->dim[3];
        const unsigned long long rtotal = input->total;
        if (rtotal > total)
        {
            printf("Runtime Error: TANH has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;
        //isNan(input);
        TaNH<<<bpg,tpb>>>(input->output,node->output, rtotal);
        //CheckError("RELU in RELU forward");
    };

    node->backward = [=]()
    {
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;
        deriv_TaNH<<<bpg,tpb>>>(input->output, node->grad,input->grad,rtotal);
        //CheckError("Deriv ReLU in RELU");
    };

    node->free =  [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::GELU(const graph& input)
{
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("GELU", a,b,c,d, 1);
    node->inputs = {input};
    const unsigned long long total = node->total;
    GB += (double)total * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        const int ra = input->dim[0], rb = input->dim[1], rc = input->dim[2], rd = input->dim[3];
        const unsigned long long rtotal = input->total;
        if (rtotal > total)
        {
            printf("Runtime Error: GELU has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;
        //isNan(input);
        GeLU<<<bpg,tpb>>>(input->output,node->output, rtotal);
        //CheckError("RELU in RELU forward");
    };

    node->backward = [=]()
    {
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;
        deriv_GeLU<<<bpg,tpb>>>(input->output, node->grad,input->grad,rtotal);
        //CheckError("Deriv ReLU in RELU");
    };

    node->free =  [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::SIGMOID(const graph& input)
{
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("Sigmoid", a,b,c,d, 1);
    node->inputs = {input};
    const unsigned long long total = node->total;
    GB += (double)total * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        const int ra = input->dim[0], rb = input->dim[1], rc = input->dim[2], rd = input->dim[3];
        const unsigned long long rtotal = input->total;
        if (rtotal > total)
        {
            printf("Runtime Error: Sigmoid has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;
        //isNan(input);
        Sigmoid<<<bpg,tpb>>>(input->output,node->output, rtotal);
        //CheckError("RELU in RELU forward");
    };

    node->backward = [=]()
    {
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;
        deriv_Sigmoid<<<bpg,tpb>>>(input->output, node->grad,input->grad,rtotal);
        //CheckError("Deriv ReLU in RELU");
    };

    node->free =  [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::LeakyRELU(const graph& input)
{
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("LeakyReLU", a,b,c,d, 1);
    node->inputs = {input};
    const unsigned long long total = node->total;
    GB += (double)total * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        const int ra = input->dim[0], rb = input->dim[1], rc = input->dim[2], rd = input->dim[3];
        const unsigned long long rtotal = input->total;
        if (rtotal > total)
        {
            printf("Runtime Error: LeakyReLU has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;
        //isNan(input);
        LeakyReLU<<<bpg,tpb>>>(input->output,node->output, rtotal);
        //CheckError("LeakyRELU in LeakyRELU forward");
    };

    node->backward = [=]()
    {
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;
        deriv_LeakyReLU<<<bpg,tpb>>>(input->output, node->grad,input->grad,rtotal);
        //CheckError("Deriv LeakyReLU in LeakyRELU");
    };

    node->free = [=]()
    {
        node->clear();
    };

    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::CopyCrop(const graph& input1, const graph& input2) // @Channel wise concatenation with cropping or padding as necessary
{
    const int batch = input2->dim[0];
    const int depth =  input2->dim[1];
    const int d1  = input1->dim[1];
    const int a1 = input1->dim[2];
    const int b1 = input1->dim[3];
    const int a = input2->dim[2];
    const int b = input2->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("CopyNCrop", batch, d1 + depth, a, b, 1);
    node->inputs = {input1, input2};

    const int cap_batch = batch, cap_depth = depth, cap_d1 = d1, cap_a1 = a1, cap_b1 = b1, cap_a = a, cap_b = b;
    const unsigned long long total = node->total;
    float *temp, *tGrad;

    // Whether cropping/padding is required can now change per-iteration (e.g. a1/b1
    // shrinking or growing with input1's runtime shape), so the scratch buffers are
    // always allocated at max capacity rather than only when compile-time shapes
    // mismatched.
    GB += 3 * (double)(total) * sizeof(float) / (1ULL << 30);
    SafeCudaMalloc("Temp of CopyCrop", temp, cap_batch * cap_depth * cap_a * cap_b);
    SafeCudaMalloc("TGrad of CopyCrop", tGrad, cap_batch * cap_depth * cap_a * cap_b);

    node->forward = [=]()
    {
        const int rbatch = input2->dim[0], rdepth = input2->dim[1];
        const int rd1 = input1->dim[1], ra1 = input1->dim[2], rb1 = input1->dim[3];
        const int ra = input2->dim[2], rb = input2->dim[3];
        const bool rcondition = (ra1 != ra || rb1 != rb);
        const unsigned long long rtotal = rbatch * (rd1 + rdepth) * ra * rb;

        if (rtotal > total || rbatch > cap_batch || rdepth > cap_depth ||
            rd1 > cap_d1 || ra1 > cap_a1 || rb1 > cap_b1 || ra > cap_a || rb > cap_b)
        {
            printf("Runtime Error: CopyCrop has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=rbatch; node->dim[1]=rd1+rdepth; node->dim[2]=ra; node->dim[3]=rb;
        node->total = rtotal;

        //isNan(input1); //isNan(input2);
        if(rcondition)
        {
            CopynCrop<<<(tpb+input1->total-1)/tpb, tpb>>>(input1->output, temp, rbatch, rd1, ra1, rb1, ra, rb);
            Channel_Concat<<<(tpb+rtotal-1)/tpb,tpb>>>(temp, input2->output, node->output, rbatch, rd1, rdepth, ra, rb);
            //CheckError("Concatenation in CopynCrop");
        }
        else
        {
            Channel_Concat<<<(tpb+rtotal-1)/tpb,tpb>>>(input1->output, input2->output, node->output, rbatch, rd1, rdepth, ra, rb);
        }
    };

    node->backward= [=]()
    {
        const int rbatch = node->dim[0];
        const int rd1 = input1->dim[1], rdepth = input2->dim[1];
        const int ra = node->dim[2], rb = node->dim[3];
        const int ra1 = input1->dim[2], rb1 = input1->dim[3];
        const bool rcondition = (ra1 != ra || rb1 != rb);
        const int rtotal = node->total;

        if(rcondition)
        {
            Channel_Split<<<(tpb+rtotal-1)/tpb, tpb>>>(tGrad, input2->grad, node->grad, rbatch, rd1, rdepth, ra, rb);
            PaddingCrop<<<(tpb+input1->total-1)/tpb, tpb>>>(tGrad, input1->grad, rbatch, rd1, ra1, rb1, ra, rb);
        }
        else
        {
            Channel_Split<<<(tpb+rtotal-1)/tpb, tpb>>>(input1->grad, input2->grad, node->grad, rbatch, rd1, rdepth, ra, rb);
        }
        //CheckError("Backward CopynCrop");
    };

    node->free = [=]()
    {
        node->clear();
        cudaFree(temp);
        cudaFree(tGrad);
    };

    node->zero_grad = [=]()
    {
        Zerograd(node);
        Zerograd("TGrad", tGrad, cap_batch*cap_depth*cap_a*cap_b);
    };

    return node;
}

graph RTGraphOperations::CopyConcat(const graph& input1, const graph& input2) // @Column wise concatenation without cropping
{
    const int batch = input2->dim[0];
    const int depth =  input2->dim[1];
    const int d1  = input1->dim[1];
    const int a1 = input1->dim[2];
    const int b1 = input1->dim[3];
    const int a = input2->dim[2];
    const int b = input2->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("CopyConcat", batch,depth,a,b+b1,1);
    node->inputs = {input1, input2};
    if (batch != input1->dim[0] || d1 != depth || a1 != a)
    {
        std::cout << "CopyConcat currently only supports concatenation of tensors with the same channels and rowshape \n";
        Dimension(input1);
        Dimension(input2);
        std::exit(1);
    }

    const int cap_batch = batch, cap_depth = depth, cap_a = a, cap_b1 = b1, cap_b = b;
    const unsigned long long total = node->total;
    GB += (double)(total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        const int rbatch = input2->dim[0], rdepth = input2->dim[1];
        const int rd1 = input1->dim[1], ra1 = input1->dim[2], rb1 = input1->dim[3];
        const int ra = input2->dim[2], rb = input2->dim[3];

        if (rbatch != input1->dim[0] || rd1 != rdepth || ra1 != ra)
        {
            std::cout << "Runtime Error: CopyConcat requires matching batch/channels/rowshape \n";
            Dimension(input1);
            Dimension(input2);
            std::exit(1);
        }
        const unsigned long long rtotal = rbatch * rdepth * ra * (rb + rb1);
        if (rtotal > total || rbatch > cap_batch || rdepth > cap_depth ||
            ra > cap_a || rb1 > cap_b1 || rb > cap_b)
        {
            printf("Runtime Error: CopyConcat has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=rbatch; node->dim[1]=rdepth; node->dim[2]=ra; node->dim[3]=rb+rb1;
        node->total = rtotal;

        //isNan(input1); //isNan(input2);
        Column_Concat<<<(tpb+rtotal-1)/tpb,tpb>>>(input1->output,input2->output,node->output,rbatch,rd1,ra,rb1,rb);
        //CheckError("Concatenation in CopyConcat");
    };

    node->backward= [=]()
    {
        const int rbatch = node->dim[0], rdepth = node->dim[1], ra = node->dim[2];
        const int rb1 = input1->dim[3], rb = input2->dim[3];
        const int rtotal = node->total;
        Column_Split<<<(tpb+rtotal-1)/tpb, tpb>>>(input1->grad,input2->grad,node->grad,rbatch,rdepth,ra,rb1,rb);
        //CheckError("Split in CopyConcat");
    };
    node->zero_grad =  [=]() {Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
}

graph RTGraphOperations::VecConcat(const graph_tree& inputs)
{
    const int batch = inputs[0]->dim[0], depth = inputs[0]->dim[1], a = inputs[0]->dim[2];
    int total_b = 0;
    for (const auto& input : inputs)
    {
        if (input->dim[0] != batch || input->dim[1] != depth || input->dim[2] != a)
        {
            std::cout << "VecConcat currently only supports concatenation of tensors with the same batch, channels and rowshape \n";
            Dimension(input);
            std::exit(1);
        }
        total_b += input->dim[3];
    }

    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("VecConcat", batch, depth, a, total_b, 1);
    node->inputs = inputs;

    const int cap_batch = batch, cap_depth = depth, cap_a = a;
    const unsigned long long total = node->total;
    GB += (double)(total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        const int rbatch = inputs[0]->dim[0], rdepth = inputs[0]->dim[1], ra = inputs[0]->dim[2];
        int r_total_b = 0;
        for (const auto& input : inputs)
        {
            if (input->dim[0] != rbatch || input->dim[1] != rdepth || input->dim[2] != ra)
            {
                std::cout << "Runtime Error: VecConcat requires matching batch/channels/rowshape \n";
                Dimension(input);
                std::exit(1);
            }
            r_total_b += input->dim[3];
        }
        const unsigned long long rtotal = rbatch*rdepth*ra*r_total_b;
        if (rtotal > total || rbatch > cap_batch || rdepth > cap_depth || ra > cap_a || r_total_b > total_b)
        {
            printf("Runtime Error: VecConcat has exceeded memory allocated capacity of %llu | assumed %llu\n", total, rtotal);
            std::exit(1);
        }
        node->dim[0]=rbatch; node->dim[1]=rdepth; node->dim[2]=ra; node->dim[3]=r_total_b;
        node->total = rtotal;

        int col_offset = 0;
        for (int i = 0; i < inputs.size(); i++)
        {
            //isNan(inputs[i]);
            Vector_Concat<<<(inputs[i]->total+tpb-1)/tpb,tpb>>>(inputs[i]->output,node->output,rbatch,
                rdepth,ra,inputs[i]->dim[3],r_total_b,col_offset);
            //CheckError("Concatenation in VecConcat");
            col_offset += inputs[i]->dim[3];
        }
    };

    node->backward= [=]()
    {
        const int rbatch = node->dim[0], rdepth = node->dim[1], ra = node->dim[2], r_total_b = node->dim[3];
        int col_offset = 0;
        for(int i = inputs.size()-1; i >= 0; --i)
        {
            Vector_Split<<<(inputs[i]->total+tpb-1)/tpb,tpb>>>(node->grad,inputs[i]->grad,rbatch,
                rdepth,ra,inputs[i]->dim[3],r_total_b,col_offset);
            col_offset += inputs[i]->dim[3];
        }
        //CheckError("Split in VecConcat");
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::LAYERMEAN(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("LayerMean", a,1,1,1,1);
    node->inputs = {X};
    const int cap_a = a; // node capacity == batch capacity here
    GB += (double)node->total * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        if (ra > cap_a)
        {
            printf("Runtime Error: LAYERMEAN has exceeded memory allocated capacity of %i | assumed %i\n", cap_a, ra);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=1; node->dim[2]=1; node->dim[3]=1;
        node->total = ra;
        //isNan(X);
        LayerMean<<<ra,tpb>>>(X->output,node->output,ra,rb,rc,rd);
        //CheckError("LayerMean forward");
    };

    node->backward = [=]()
    {
        const int ra = node->dim[0];
        const int rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const int bpg = (node->total+tpb-1)/tpb;
        LayerMeanGrad<<<bpg,tpb>>>(node->grad,X->grad,ra,rb,rc,rd);
        //CheckError("LayerMean backward");
    };

    node->free =  [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::BATCHMEAN(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("BatchMean", 1,b,1,1,1);
    node->inputs = {X};
    const int cap_b = b; // node capacity == channel capacity here
    GB += (double)node->total * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        if (rb > cap_b)
        {
            printf("Runtime Error: BATCHMEAN has exceeded memory allocated capacity of %i | assumed %i\n", cap_b, rb);
            std::exit(1);
        }
        node->dim[0]=1; node->dim[1]=rb; node->dim[2]=1; node->dim[3]=1;
        node->total = rb;
        //isNan(X);
        BatchMean<<<rb,tpb>>>(X->output,node->output,ra,rb,rc,rd);
        //CheckError("LayerMean forward");
    };

    node->backward = [=]()
    {
        const int rb = node->dim[1];
        const int ra = X->dim[0], rc = X->dim[2], rd = X->dim[3];
        const int bpg = (X->total+tpb-1)/tpb;
        BatchMeanGrad<<<bpg,tpb>>>(node->grad, X->grad, ra, rb, rc, rd);
        //CheckError("LayerMean backward");
    };

    node->free =  [=](){node->clear();};
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::RMSNorm(const graph& X, const int type) 
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("RMSNorm",a,b,c,d,1);
    node->inputs = {X};
    const unsigned long long total    = node->total;
    const unsigned int cap_arr_size = (type == 0) ? a*b*c : a*b*d;
    float *arr;
    GB += (double)(total + cap_arr_size)* sizeof(float) / (1ULL << 30);
    SafeCudaMalloc("Softmax array", arr, cap_arr_size);
    const int tpb = THREADSPERBLOCK;

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const unsigned long long rtotal    = X->total;
        const unsigned int r_arr_size = (type == 0) ? ra*rb*rc : ra*rb*rd;
        if (rtotal > total || r_arr_size > cap_arr_size)
        {
            printf("Runtime Error: RMSNorm has exceeded allocated capacity (total %llu assumed %llu | arr %u assumed %u)\n",
                   total, rtotal, cap_arr_size, r_arr_size);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;

        Write<<<bpg,tpb>>>(X->output, node->output, rtotal);
        if(type == 1) SumSquaredSqrtRows<<<(r_arr_size+tpb-1)/tpb,tpb>>>(node->output,arr,ra,rb,rc,rd);
        else          SumSquaredSqrtCols<<<(r_arr_size+tpb-1)/tpb,tpb>>>(node->output,arr,ra,rb,rc,rd);
        Scale_arr<<<bpg,tpb>>>(node->output,arr,ra,rb,rc,rd,1,type);
    };

    node->backward = [=]()
    {
        const int ra = node->dim[0], rb = node->dim[1], rc = node->dim[2], rd = node->dim[3];
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;
        Accumulate_rmsnorm_kernel<<<bpg, tpb>>>(node->grad, node->output, arr, X->grad, ra, rb, rc, rd, type);
        //CheckError("RMSNorm backward");
    };

    node->free =  [=]()
    {
        node->clear();
        cudaFree(arr);
    };

    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::LayerNorm(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const float gamma = 1.0f, beta = 0.0f, epsilon = 1e-5f;
    auto node = std::make_shared<NodeBackProp>("LayerNorm",a,b,c,d,1);
    const unsigned long long total = node->total;
    const unsigned int cap_a = a;
    float *mean, *std, *ggamma_mean, *ggammanode_mean;
    float *ggamma, *ggammanode;
    const int tpb = THREADSPERBLOCK;

    SafeCudaMalloc("LayerNorm ggamma", ggamma, total);
    SafeCudaMalloc("LayerNorm ggammanode", ggammanode, total);
    SafeCudaMalloc("LayerNorm mean", mean, cap_a);
    SafeCudaMalloc("LayerNorm  std", std,  cap_a);
    SafeCudaMalloc("LayerNorm ggamma_mean", ggamma_mean, cap_a);
    SafeCudaMalloc("LayerNorm ggammanode_mean", ggammanode_mean,  cap_a);
    GB += (double)(3 * total + 4 * cap_a) * sizeof(float) / (1ULL << 30);

    node->inputs = {X};

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const unsigned long long rtotal = X->total;
        if (rtotal > total || ra > cap_a)
        {
            printf("Runtime Error: LayerNorm has exceeded allocated capacity (total %llu assumed %llu | batch %u assumed %u)\n",
                   total, rtotal, cap_a, (unsigned int)ra);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;

        //isNan(X);
        Write<<<bpg,tpb>>>(X->output, node->output, rtotal);
        //CheckError("CudaMemcpy of LayerNorm");

        LayerMean<<<ra, tpb>>>(X->output,mean,ra,rb,rc,rd);
        //CheckError("LayerMean of LayerNorm");

        LayerStd<<<ra, tpb>>>(X->output,mean,std,ra,rb,rc,rd);
        //CheckError("LayerStd of LayerNorm");

        LNorm<<<bpg,tpb>>>(node->output,mean,std,ra,rb,rc,rd,gamma,beta,epsilon);
        //CheckError("LNorm of LayerNorm");
    };

    node->backward = [=]()
    {
        const int ra = node->dim[0], rb = node->dim[1], rc = node->dim[2], rd = node->dim[3];
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;

        //isNan(node, 1);
        Scale_Write<<<bpg,tpb>>>(node->grad, ggamma, rtotal, gamma);

        mulKernel<<<bpg,tpb>>>(ggamma,node->output,ggammanode,rtotal);
        //CheckError("Multiply");

        LayerMean<<<ra, tpb>>>(ggamma, ggamma_mean, ra,rb,rc,rd, false);
        LayerMean<<<ra, tpb>>>(ggammanode, ggammanode_mean, ra,rb,rc,rd, false);
        //CheckError("LayerMean of ggammas");

        LayerBackward<<<bpg,tpb>>>(X->grad,node->output,node->grad,ggamma_mean,ggammanode_mean,std,gamma,epsilon,ra,rb,rc,rd);
        //CheckError("LayerBackward of LayerNorm");
    };

    node->free = [=]()
    {
        node->clear();
        cudaFree(mean);
        cudaFree(std);
        cudaFree(ggamma);
        cudaFree(ggammanode);
        cudaFree(ggamma_mean);
        cudaFree(ggammanode_mean);
    };

    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::BatchNorm(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("BatchNorm",a,b,c,d,1);
    const float gamma = 1.0f, beta = 0.0f, epsilon = 1e-5f;
    const unsigned long long total = node->total;
    const unsigned int cap_b = b;
    float *mean, *std, *ggamma_mean, *ggammanode_mean;
    float *ggamma, *ggammanode;
    const int tpb = THREADSPERBLOCK;

    SafeCudaMalloc("BatchNorm ggamma", ggamma, total);
    SafeCudaMalloc("BatchNorm ggammanode", ggammanode, total);
    SafeCudaMalloc("BatchNorm mean", mean, cap_b);
    SafeCudaMalloc("BatchNorm  std", std,  cap_b);
    SafeCudaMalloc("BatchNorm ggamma_mean", ggamma_mean, cap_b);
    SafeCudaMalloc("BatchNorm ggammanode_mean", ggammanode_mean,  cap_b);
    GB += (double)(3 * total + 4 * cap_b) * sizeof(float) / (1ULL << 30);
    node->inputs = {X};

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const unsigned long long rtotal = X->total;
        if (rtotal > total || rb > cap_b)
        {
            printf("Runtime Error: BatchNorm has exceeded allocated capacity (total %llu assumed %llu | channels %u assumed %u)\n",
                   total, rtotal, cap_b, (unsigned int)rb);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;

        //isNan(X);
        Write<<<bpg,tpb>>>(X->output, node->output, rtotal);
        //CheckError("CudaMemcpy of BatchNorm");

        BatchMean<<<rb,tpb>>>(X->output,mean,ra,rb,rc,rd);
        //CheckError("BatchMean in BatchNorm");

        BatchStd<<<rb, tpb>>>(X->output,mean,std,ra,rb,rc,rd);
        //CheckError("Batch Std in BatchNorm");

        BNorm<<<bpg,tpb>>>(node->output,mean,std,ra,rb,rc,rd,gamma,beta, epsilon);
        //CheckError("BNorm in BatchNorm");
    };

    node->backward = [=]()
    {
        const int ra = node->dim[0], rb = node->dim[1], rc = node->dim[2], rd = node->dim[3];
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;

        //isNan(node,1);
        Scale_Write<<<bpg,tpb>>>(node->grad, ggamma, rtotal, gamma);
        mulKernel<<<bpg,tpb>>>(ggamma, node->output, ggammanode, rtotal);
        //CheckError("Multiply");

        BatchMean<<<rb,tpb>>>(ggamma, ggamma_mean, ra,rb,rc,rd, false);
        BatchMean<<<rb,tpb>>>(ggammanode, ggammanode_mean, ra,rb,rc,rd, false);
        //CheckError("BatchMean of ggammas");
        BatchBackward<<<bpg,tpb>>>(X->grad,node->output,node->grad,ggamma_mean,ggammanode_mean,std,gamma,epsilon,ra,rb,rc,rd);
    };

    node->free = [=]()
    {
        node->clear();
        cudaFree(mean);
        cudaFree(std);
        cudaFree(ggamma_mean);
        cudaFree(ggammanode_mean);
        cudaFree(ggamma);
        cudaFree(ggammanode);
    };

    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::GroupNorm(const graph& X, const int group)
{
    const int a = X->dim[0],b = X->dim[1],c = X->dim[2],d = X->dim[3];

    if(b%group != 0)
    {
        std::cout << "Groups cannot be cleanly split \n";
        Dimension(X); std::exit(1);
    }

    auto node = std::make_shared<NodeBackProp>("GroupNorm",a,b,c,d,1);
    const float gamma = 1.0f, beta = 0.0f, epsilon = 1e-5f;
    float *mean, *std, *ggamma_mean, *ggammanode_mean, *ggamma, *ggammanode;
    const int tpb = THREADSPERBLOCK;
    const unsigned long long total = node->total;
    const unsigned int cap_ag = a*group; // capacity for the a*group-sized aux buffers

    SafeCudaMalloc("GroupNorm ggamma", ggamma, total);
    SafeCudaMalloc("GroupNorm ggammanode", ggammanode, total);
    SafeCudaMalloc("GroupNorm mean", mean, cap_ag);
    SafeCudaMalloc("GroupNorm  std", std,  cap_ag);
    SafeCudaMalloc("GroupNorm ggamma_mean", ggamma_mean, cap_ag);
    SafeCudaMalloc("GroupNorm ggammanode_mean", ggammanode_mean,  cap_ag);
    GB += (double)(3 * total + 4 * cap_ag) * sizeof(float) / (1ULL << 30);

    node->inputs = {X};

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        if(rb%group != 0)
        {
            std::cout << "Runtime Error: Groups cannot be cleanly split \n";
            Dimension(X); std::exit(1);
        }
        const unsigned long long rtotal = ra*rb*rc*rd;
        const unsigned int rag = ra*group;
        if (rtotal > total || rag > cap_ag)
        {
            printf("Runtime Error: GroupNorm has exceeded allocated capacity (total %llu assumed %llu | a*group %u assumed %u)\n",
                   total, rtotal, cap_ag, rag);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;

        //isNan(X);
        Write<<<bpg,tpb>>>(X->output, node->output, rtotal);
        //CheckError("CudaMemcpy of GroupNorm");

        GroupMean<<<rag,tpb>>>(X->output,mean,ra,rb,group,rc,rd);
        //CheckError("GroupMean of GroupNorm");

        GroupStd<<<rag,tpb>>>(X->output,mean,std,ra,rb,group,rc,rd);
        //CheckError("GroupStd of GroupNorm");

        GNorm<<<bpg,tpb>>>(node->output,mean,std,ra,rb,group,rc,rd,gamma, beta, epsilon);
        //CheckError("GNorm of GroupNorm");
    };

    node->backward = [=]()
    {
        const int ra = node->dim[0], rb = node->dim[1], rc = node->dim[2], rd = node->dim[3];
        const int rtotal = node->total;
        const int rag = ra*group;
        const int bpg = (rtotal+tpb-1)/tpb;

        //isNan(node, 1);
        Scale_Write<<<bpg,tpb>>>(node->grad, ggamma, rtotal, gamma);
        //CheckError("Scale in GroupNorm Backward");

        mulKernel<<<bpg,tpb>>>(ggamma, node->output, ggammanode, rtotal);
        //CheckError("Multiply");

        GroupMean<<<rag,tpb>>>(ggamma, ggamma_mean, ra,rb,group,rc,rd,false);
        GroupMean<<<rag,tpb>>>(ggammanode, ggammanode_mean,ra,rb,group,rc,rd,false);
        //CheckError("GroupMean of ggammas");

        GroupBackward<<<bpg, tpb>>>(X->grad,node->output,node->grad,ggamma_mean,ggammanode_mean,std,gamma,epsilon,ra,rb,group,rc,rd);
    };

    node->free = [=]()
    {
        node->clear(); cudaFree(mean); cudaFree(std); cudaFree(ggamma_mean);
        cudaFree(ggammanode_mean); cudaFree(ggamma); cudaFree(ggammanode);
    };

    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::InstanceNorm(const graph & X)
{
    const int a = X->dim[0];
    const int b = X->dim[1];
    const int c = X->dim[2];
    const int d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("InstanceNorm",a,b,c,d,1);
    const float gamma = 1.0f;
    const float beta = 0.0f;
    const float epsilon = 1e-5f;
    float *mean, *std, *ggamma_mean, *ggammanode_mean, *ggamma, *ggammanode;
    const int tpb = THREADSPERBLOCK;
    const unsigned long long total = node->total;
    const unsigned int cap_ab = a*b; // capacity for per-instance aux buffers

    SafeCudaMalloc("InstanceNorm ggamma", ggamma, total);
    SafeCudaMalloc("InstanceNorm ggammanode", ggammanode, total);
    SafeCudaMalloc("InstanceNorm mean", mean, cap_ab);
    SafeCudaMalloc("InstanceNorm  std", std,  cap_ab);
    SafeCudaMalloc("InstanceNorm ggamma_mean", ggamma_mean, cap_ab);
    SafeCudaMalloc("InstanceNorm ggammanode_mean", ggammanode_mean,  cap_ab);
    GB += (double)(3 * total + 4 * cap_ab) * sizeof(float) / (1ULL << 30);

    node->inputs = {X};

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const unsigned long long rtotal = X->total;
        const unsigned int rab = ra*rb;
        if (rtotal > total || rab > cap_ab)
        {
            printf("Runtime Error: InstanceNorm has exceeded allocated capacity (total %llu assumed %llu | a*b %u assumed %u)\n",
                   total, rtotal, cap_ab, rab);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;

        //isNan(X);
        Write<<<bpg,tpb>>>(X->output, node->output, rtotal);
        //CheckError("CudaMemcpy of InstanceNorm");

        InstanceMean<<<rab,tpb>>>(X->output,mean,ra,rb,rc,rd);
        //CheckError("InstanceMean of InstanceNorm");

        InstanceStd<<<rab,tpb>>>(X->output,mean,std,ra,rb,rc,rd);
        //CheckError("InstanceStd of InstanceNorm");

        INorm<<<bpg,tpb>>>(node->output,mean,std,ra,rb,rc,rd,gamma, beta, epsilon);
        //CheckError("INorm of InstanceNorm");
    };

    node->backward = [=]()
    {
        const int ra = node->dim[0], rb = node->dim[1], rc = node->dim[2], rd = node->dim[3];
        const int rtotal = node->total;
        const int rab = ra*rb;
        const int bpg = (rtotal+tpb-1)/tpb;

        //isNan(node,1);
        Scale_Write<<<bpg, tpb>>>(node->grad, ggamma, rtotal, gamma);
        mulKernel<<<bpg,tpb>>>(ggamma, node->output, ggammanode, rtotal);
        //CheckError("Multiply");

        InstanceMean<<<rab,tpb>>>(ggamma, ggamma_mean, ra,rb,rc,rd, false);
        InstanceMean<<<rab,tpb>>>(ggammanode, ggammanode_mean,ra,rb,rc,rd, false);
        //CheckError("Instance Means of ggammas");

        InstanceBackward<<<bpg,tpb>>>(X->grad,node->output,node->grad,ggamma_mean,ggammanode_mean,std,gamma,epsilon,ra,rb,rc,rd);
    };

    node->free = [=]()
    {
        node->clear(); cudaFree(mean); cudaFree(std); cudaFree(ggamma_mean); cudaFree(ggammanode_mean); cudaFree(ggamma); cudaFree(ggammanode);
    };
    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::VectorNorm(const graph& X) // Normalizes over the last dimension
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const float gamma = 1.0f, beta = 0.0f, epsilon = 1e-5f;
    auto node = std::make_shared<NodeBackProp>("VectorNorm",a,b,c,d,1);
    const unsigned long long total = node->total;
    const unsigned int cap_vector = a*b*c;
    float *mean, *std, *ggamma_mean, *ggammanode_mean;
    float *ggamma, *ggammanode;
    constexpr unsigned int tpb = THREADSPERBLOCK;
    constexpr unsigned int wpb = 32;

    SafeCudaMalloc("LayerNorm ggamma", ggamma, total);
    SafeCudaMalloc("LayerNorm ggammanode", ggammanode, total);
    SafeCudaMalloc("LayerNorm mean", mean, cap_vector);
    SafeCudaMalloc("LayerNorm  std", std,  cap_vector);
    SafeCudaMalloc("LayerNorm ggamma_mean", ggamma_mean, cap_vector);
    SafeCudaMalloc("LayerNorm ggammanode_mean", ggammanode_mean,  cap_vector);
    GB += (double)(3 * total + 4 * cap_vector) * sizeof(float) / (1ULL << 30);

    node->inputs = {X};

    node->forward = [=]()
    {
        const int ra = X->dim[0], rb = X->dim[1], rc = X->dim[2], rd = X->dim[3];
        const unsigned long long rtotal = X->total;
        const unsigned int rt_cap = ra * rb * rc;
        if (rtotal > total || rt_cap > cap_vector)
        {
            printf("Runtime Error: VectorNorm has exceeded allocated capacity (total %llu assumed %llu | dim[1:3] %u assumed %u)\n",
            total, rtotal, cap_vector, rt_cap);
            std::exit(1);
        }
        node->dim[0]=ra; node->dim[1]=rb; node->dim[2]=rc; node->dim[3]=rd;
        node->total = rtotal;
        const int bpg = (rtotal+tpb-1)/tpb;

        //isNan(X);
        Write<<<bpg,tpb>>>(X->output, node->output, rtotal);
        //CheckError("CudaMemcpy of LayerNorm");

        VectorMean<<<rt_cap, wpb>>>(X->output,mean,ra,rb,rc,rd);
        //CheckError("VectorMean of VectorNorm");

        VectorStd<<<rt_cap, wpb>>>(X->output,mean,std,ra,rb,rc,rd);
        //CheckError("VectorStd of VectorNorm");

        VNorm<<<bpg,tpb>>>(node->output,mean,std,ra,rb,rc,rd,gamma,beta,epsilon);
        //CheckError("VNorm of VectorNorm");
    };

    node->backward = [=]()
    {
        const int ra = node->dim[0], rb = node->dim[1], rc = node->dim[2], rd = node->dim[3];
        const int rtotal = node->total;
        const int bpg = (rtotal+tpb-1)/tpb;
        const unsigned int rt_cap = ra * rb * rc;

        //isNan(node, 1);
        Scale_Write<<<bpg,tpb>>>(node->grad, ggamma, rtotal, gamma);

        mulKernel<<<bpg,tpb>>>(ggamma, node->output,ggammanode,rtotal);
        //CheckError("Multiply");

        VectorMean<<<rt_cap, wpb>>>(ggamma, ggamma_mean, ra,rb,rc,rd, false);
        VectorMean<<<rt_cap, wpb>>>(ggammanode, ggammanode_mean, ra,rb,rc,rd, false);
        //CheckError("VectorMean of ggammas");

        VectorBackward<<<bpg, tpb>>>(X->grad,node->output,node->grad,ggamma_mean,ggammanode_mean,std,gamma,epsilon,ra,rb,rc,rd);
        //CheckError("LayerBackward of LayerNorm");
    };

    node->free = [=]()
    {
        node->clear();
        cudaFree(mean);
        cudaFree(std);
        cudaFree(ggamma);
        cudaFree(ggammanode);
        cudaFree(ggamma_mean);
        cudaFree(ggammanode_mean);
    };

    node->zero_grad = [=](){Zerograd(node);};
    return node;
}

graph RTGraphOperations::track(const graph_tree& X)  
{
    str name = "Tracking: [";
    for(const auto &p : X) name += (p->op_name + " ");
    name += "]";
    auto node = std::make_shared<NodeBackProp>(name,1,1,1,1,0);
    node->inputs = X;      
    node->free = [=](){node->clear();};
    node->zero_grad = [=](){};   
    return node;

}
  
void RTGraphOperations::clipNorm(double* global_scale) {for(auto&node : nodes) if(node->clipnorm) node->clipnorm(global_scale);}
    
void RTGraphOperations::accumulate(double* global_scale) 
{
        for(auto&node : nodes) if(node->accumulate) node->accumulate(global_scale);
        Sqrt_Scale<<<1,1>>>(global_scale,1.0f,0);
}

void RTGraphOperations::ParameterUpdate(const graph&X, const bool show, const float lr, const bool adamw) 
{
    if(X) nodes = topological_sort(X);
    if(show) std::cout << "Parameter Update of RTGraphOperations begin \n";
    if (nodes.size() == 0)
    {
        printf("Warning... Nodes list is empty and parameter update cannot run.. \n You may have forgotten to topologically sort \n");
        return;
    }

    for(auto&node : nodes) if(node->updateParams){node->updateParams(lr, adamw, show);} 
}

void RTGraphOperations::forward(const graph&X, const bool calc_loss, const bool show, const bool time, const bool check_nan) 
{   
    if(X)nodes = topological_sort(X);
    if(show) std::cout << "Forward Pass of RTGraphOperations begin \n";
    if(calc_loss) calculate_loss = true;
    if (nodes.size() == 0)
    {
        printf("Warning... Nodes list is empty and forward cannot run.. \n You may have forgotten to topologically sort \n");
        return;
    }
    
    for (auto& node : nodes)
    {

        Timing timer(node->op_name + " forward");
        if(time){ CheckError("Before " + node->op_name + " forward"); timer.start();}
        if (node->forward) 
        {  
            if(show) std::cout << "Calling Node: " << node->op_name << "\n";
            node->forward();
            if(check_nan) {isNan(node); CheckError("IsNan of " + node->op_name);}
            if(show) {Dimension(node); printHeadGPU(node);}         
        }

        if(time){ CheckError("After " + node->op_name + " forward"); timer.end();}
    }
    calculate_loss = false;
}

void RTGraphOperations::backward(const graph&X,const bool show, const bool time, const bool check_nan) 
{
    if(X) nodes = topological_sort(X);
    if(show) std::cout << "Backward Pass of RTGraphOperations begin \n";
    if (nodes.size() == 0)
    {
        printf("Warning... Nodes list is empty and bacward cannot run.. \n You may have forgotten to topologically sort \n");
        return;
    }
    for(auto it=nodes.rbegin();it!=nodes.rend();++it)
    {   
        Timing timer((*it)->op_name + " backward");
        if(time){ CheckError("Previous"); timer.start();}
        if((*it)->backward) 
        {
            (*it)->backward(); 
            if(check_nan) {isNan((*it)); CheckError("IsNan of " + (*it)->op_name);}
            if(show) printHeadGPU((*it),1); 
        }
        if(time){ CheckError("After " + (*it)->op_name + " backward"); timer.end();}
    } 
}

void RTGraphOperations::zero_grad(const graph&X, const bool show) 
{
    if(X) nodes = topological_sort(X);
    if (nodes.size() == 0)
    {
        printf("Warning... Nodes list is empty and Zero grad cannot run.. \n You may have forgotten to topologically sort \n");
        return;
    }
    for (auto it = nodes.rbegin(); it != nodes.rend(); ++it){   
    if ((*it)->zero_grad)
    {
        if(show)std::cout << "Zeroing gradient of "+ (*it)->op_name + "\n";
        (*it)->zero_grad();
        if(show) CheckError((*it)->op_name);
    }}
}

void RTGraphOperations::printNodes(const graph&X, const int show) 
{
    for (auto& node : nodes) {
    if (node->zero_grad) 
    {   
    std::cout << "Calling Node: " << node->op_name << "\n"; 
    Dimension(node);
    if (show == 1) printHeadGPU(node);
    if (show == 2) printHeadGPU(node,1);
    }}
}

void RTGraphOperations::printParams(const graph&X, const bool show) 
{
    if(X) nodes = topological_sort(X);
    for (auto& node : nodes) {
    if (node->printparams) node->printparams(show);}
}

void RTGraphOperations::clear_graph(const graph&X, const bool show)
{
    if(X) nodes = topological_sort(X);
    for (auto &node: nodes)
    {
        if(node->free)
        {   
            if(show) std::cout << "Freeing Node: " << node->op_name << "\n";
            node->free();
        }
    }
    nodes.clear();
}

void RTGraphOperations::clean_clear_graph(const graph&X, const bool show)
{
    if(X) nodes = topological_sort(X);
    for (auto &node: nodes)
    {
        if(node->free)
        {
            if(show) std::cout << "Freeing Node: " << node->op_name << "\n";
            node->free();
        }

        if(node->serious_free)
        { 
            if(show) std::cout << "Deleting Parameters for Node: " << node->op_name << "\n";
            node->serious_free();
        }
    }
}

double RTGraphOperations::GB = 0.0; bool RTGraphOperations::calculate_loss = false; float RTGraphOperations::loss = 0.0f;

RTLinear::RTLinear(const int input, const int output, const str name, const bool bias) : in(input), out(output), bias(bias),
W1(name + " W1",1,1,in,out), B1(name + " B1",1,1,1,out)
{
    if (name != "") op_name = name;
}
void RTLinear::save(std::ofstream& f) const{W1.save(f); if(bias) B1.save(f);}
void RTLinear::load(std::ifstream& f){W1.load(f); if(bias) B1.load(f);}
void RTLinear::operator=(const Linear& other) {W1 = other.W1; if(bias) B1 = other.B1;}
graph RTLinear::forward(const graph & X)
{
    if(X->dim[3] != W1.dim[2])
    {
        std::cout << "Shape Mismatch in Linear Layer of " << X->op_name <<": \n";
        std::cout << "Dimensions are input " << X->op_name << "and " << op_name << ":  (" << X->dim[2] << "," << X->dim[3] << ") and (" << W1.dim[2] << ","<<W1.dim[3] << ") \n";
        std::exit(1);
    }

    const int batch = X->dim[0];
    const int channels = X->dim[1];
    const int m = X->dim[2];
    const int n = W1.dim[2]; 
    const int p = out;        
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>(op_name, batch, channels, m, p, 1);
    node->inputs = {X};

    const int cap_batch = batch, cap_channels = channels, cap_m = m;
    const unsigned long long total = node->total;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);

    node->forward = [=]()
    {
        if(X->dim[3] != W1.dim[2])
        {
            std::cout << "Runtime Error: Shape Mismatch in Linear Layer of " << X->op_name <<": \n";
            std::cout << "Dimensions are input " << X->op_name << "and " << op_name << ":  (" << X->dim[2] << "," << X->dim[3] << ") and (" << W1.dim[2] << ","<<W1.dim[3] << ") \n";
            std::exit(1);
        }
        const int rbatch = X->dim[0], rchannels = X->dim[1], rm = X->dim[2];
        const unsigned long long rtotal = rbatch*rchannels*rm*p;
        if (rtotal > total || rbatch > cap_batch || rchannels > cap_channels || rm > cap_m)
        {
            printf("Runtime Error: %s has exceeded memory allocated capacity of %llu | assumed %llu\n", op_name.c_str(), total, rtotal);
            std::exit(1);
        }
        node->dim[0]=rbatch; node->dim[1]=rchannels; node->dim[2]=rm; node->dim[3]=p;
        node->total = rtotal;

        dim3 grid((p+BLOCK_SIZE-1)/BLOCK_SIZE,(rm+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);
        bcmm<<<grid, block>>>(X->output, W1.output, node->output,rbatch,rchannels, rm, n, p, 0, 3, 0, 3);
        //CheckError("MatMul... X*W1 in Linear Layer forward");

        if(bias)
        {
            BCumAdd<<<(tpb+rbatch*rchannels*rm-1)/tpb, tpb>>>(node->output, B1.output,rbatch,rchannels, rm, p);
            //CheckError("Add... X*W1+B1 in Linear Layer forward");
        }
    };

    node->backward= [=]()
    {
        const int rbatch = node->dim[0], rchannels = node->dim[1], rm = node->dim[2];
        dim3 grid_dA((n+BLOCK_SIZE-1)/BLOCK_SIZE,(rm+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);
        dim3 grid_dB((p+BLOCK_SIZE-1)/BLOCK_SIZE,(n+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);

        bcmmABT<<<grid_dA, block>>>(node->grad, W1.output, X->grad, rbatch,rchannels, rm, p, n,1,3,0,3);
        CheckError("MatMul... ∂Z*W^T in " + op_name + " backward");

        bcmmATB<<<grid_dB, block>>>(X->output, node->grad, W1.grad, rbatch,rchannels, n, rm, p,1,3,3,0);
        CheckError("MatMul... X^T*∂Z in " + op_name + " backward");

        if(bias)
        {
            BCompress<<<out, tpb>>>(node->grad, B1.grad, rbatch, rchannels, rm, p);
            //CheckError("Compress... Squeeze(∂Z)->∂b in Lineary Layer backward");
        }
    };

    node->free = [=](){node->clear();};

    node->serious_free = [=]()
    {
        W1.clear();
        B1.clear();
    };

    node->zero_grad = [=]()
    {
        Zerograd(node);
        Zerograd(W1);
        if(bias) Zerograd(B1);
    };

    node->accumulate = [=](double* global_scale)
    {
        W1.accumulate_grad(global_scale);
        if(bias) B1.accumulate_grad(global_scale);
    };

    node->clipnorm = [=](const double* global_scale)
    {
        W1.gradnorm(global_scale);
        if(bias) B1.gradnorm(global_scale);
    };

    node->updateParams = [=](const float lr, const bool adamw, const bool show = false)
    {
        W1.update(lr, adamw);
        if(bias) B1.update(lr, adamw);
        if(show) {printHeadGPU(W1); printHeadGPU(B1);}
    };
    
    node->param_count = [=](unsigned long long *num_params)
    {           
        *num_params += W1.total; 
        if(bias) *num_params += B1.total;
    };

    node->printparams = [=](const bool full)
    {
        if(!full){printHeadGPU(W1);  if (bias) { printHeadGPU(B1); };}
        else {printGPU(W1); if (bias) { printGPU(B1); };};
    };

    return node;
}

class RTLeftLinear  // W * x + b;
{
private:
    int in, out;
    const bool bias;
public:
    AdamParameter W1;
    AdamParameter B1;
    str op_name = "Left Linear Layer";
    RTLeftLinear(const int out_, const int in_, const int X3, const str name, const bool bias = true) : in(in_), out(out_), bias(bias),
    W1(name + " W1",1,1, out_, in_), B1(name + " B1",1,1,1, X3){}
    graph forward(const graph & X)
    {
        if(W1.dim[3] != X->dim[2])
        {
            std::cout << "Shape Mismatch in Linear Layer of " << X->op_name <<": \n";
            Dimension(W1);  Dimension(X);
            std::exit(1);
        }

        if(bias && B1.dim[3] != X->dim[3])
        {
            std::cout << "Shape Mismatch in Linear Layer of " << X->op_name <<": \n";
            Dimension(X); Dimension(B1); std::exit(1);
        }

        const int batch = X->dim[0];
        const int channels = X->dim[1];
        const int m = W1.dim[2]; // fixed by weights
        const int n = W1.dim[3]; // fixed by weights
        const int p = X->dim[3]; // can vary at runtime, bounded by B1's column count when bias is used
        const int tpb = THREADSPERBLOCK;
        auto node = std::make_shared<NodeBackProp>(op_name, batch, channels, m, p, 1);
        node->inputs = {X};

        const int cap_batch = batch, cap_channels = channels, cap_p = p;
        const unsigned long long total = node->total;
        dim3 block(BLOCK_SIZE, BLOCK_SIZE);

        node->forward = [=]()
        {
            if(W1.dim[3] != X->dim[2])
            {
                std::cout << "Runtime Error: Shape Mismatch in Linear Layer of " << X->op_name <<": \n";
                Dimension(W1);  Dimension(X);
                std::exit(1);
            }
            if(bias && B1.dim[3] != X->dim[3])
            {
                std::cout << "Runtime Error: Shape Mismatch in Linear Layer of " << X->op_name <<": \n";
                Dimension(X); Dimension(B1); std::exit(1);
            }
            const int rbatch = X->dim[0], rchannels = X->dim[1], rp = X->dim[3];
            const unsigned long long rtotal = rbatch*rchannels*m*rp;
            if (rtotal > total || rbatch > cap_batch || rchannels > cap_channels || rp > cap_p)
            {
                printf("Runtime Error: %s has exceeded memory allocated capacity of %llu | assumed %llu\n", op_name.c_str(), total, rtotal);
                std::exit(1);
            }
            node->dim[0]=rbatch; node->dim[1]=rchannels; node->dim[2]=m; node->dim[3]=rp;
            node->total = rtotal;

            dim3 grid   ((rp+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);

            isNan(X);
            bcmm<<<grid, block>>>(W1.output, X->output, node->output,rbatch,rchannels, m, n, rp, 0, 0, 3, 3);
            //CheckError("MatMul... X*W1 in Linear Layer forward");

            if(bias)
            {
                BCumAdd<<<(tpb+rbatch*rchannels*m-1)/tpb, tpb>>>(node->output, B1.output,rbatch,rchannels, m, rp);
                //CheckError("Add... W1 * X +B1 in Linear Layer forward");
            }

            isNan(node);
        };

        node->backward= [=]()
        {
            const int rbatch = node->dim[0], rchannels = node->dim[1], rp = node->dim[3];
            dim3 grid_dA((n+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);
            dim3 grid_dB((rp+BLOCK_SIZE-1)/BLOCK_SIZE,(n+BLOCK_SIZE-1)/BLOCK_SIZE,rbatch*rchannels);

            bcmmABT<<<grid_dA, block>>>(node->grad, X->output, W1.grad, rbatch,rchannels, m, rp, n,1,3,3,0);
            CheckError("MatMul... ∂Z*X^T in " + op_name + " backward");

            bcmmATB<<<grid_dB, block>>>(W1.output, node->grad, X->grad, rbatch,rchannels, n, m, rp,1,0,3,3);
            CheckError("MatMul... W^T*∂Z in " + op_name + " backward");

            if(bias)
            {
                BCompress<<<out, tpb>>>(node->grad, B1.grad, rbatch, rchannels, m, rp);
                //CheckError("Compress... Squeeze(∂Z)->∂b in Lineary Layer backward");
            }
        };

        node->free = [=](){node->clear();};

        node->serious_free = [=]()
        {
            W1.clear();
            B1.clear();
        };

        node->zero_grad = [=]()
        {
            Zerograd(node);
            Zerograd(W1);
            if(bias) Zerograd(B1);
        };

        node->accumulate = [=](double* global_scale)
        {
            W1.accumulate_grad(global_scale);
            if(bias) B1.accumulate_grad(global_scale);
        };

        node->clipnorm = [=](const double* global_scale)
        {
            W1.gradnorm(global_scale);
            if(bias) B1.gradnorm(global_scale);
        };

        node->updateParams = [=](const float lr, const bool adamw, const bool show = false)
        {
            W1.update(lr, adamw);
            if(bias) B1.update(lr, adamw);
            if(show) {printHeadGPU(W1); printHeadGPU(B1);}
        };
        
        node->param_count = [=](unsigned long long *num_params)
        {
            *num_params += W1.total; 
            if(bias) *num_params += B1.total;
        };

        node->printparams = [=](const bool full)
        {
        if(!full){printHeadGPU(W1);  if (bias) { printHeadGPU(B1); };}
        else {printGPU(W1); if (bias) { printGPU(B1); };};
        };

        return node;

    }
    void save(std::ofstream& f) const{W1.save(f); if(bias) B1.save(f);}
    void load(std::ifstream& f){W1.load(f); if(bias) B1.load(f);}
};

RTConvolute2D::RTConvolute2D(int Input, int Output, int C, int D, int stride, int padding, str param) : out(Output), inp(Input), c(C), d(D), pad(padding),
    stride(stride), name(param),
    W1(name + " Weight ", out, inp, c, d),
    B1(name + " Bias ",     1, out, 1, 1)
{

}
void RTConvolute2D::save(std::ofstream& f) const{W1.save(f); B1.save(f);}
void RTConvolute2D::load(std::ifstream& f){W1.load(f); B1.load(f);}
graph RTConvolute2D::forward(const graph& X)
{
    if(X->dim[1] != inp)
    {
        std::cout << "Dimension Mismatch! in "<< name <<": \n"; Dimension(X);
        std::cout << "Actual input (Batch x depth): (" << X->dim[0] << "x" << X->dim[1] <<  ") \n";
        std::cout << "Expected input (Batch x depth): (" << X->dim[0] << "x" << inp <<  ") \n"; std::exit(1);
    }

    const int batch = X->dim[0];
    const int a = X->dim[2];
    const int b = X->dim[3];
    const int outR = (2 * pad + a - c) / stride + 1;
    const int outC = (2 * pad + b - d) / stride + 1;

    auto node = std::make_shared<NodeBackProp>(name, batch, out, outR, outC, 1);
    node->inputs = {X};

    // Capacity: the largest batch / input-spatial-size (and thus output-spatial-size)
    // this node can be asked to run at without reallocating.
    const int cap_batch = batch, cap_a = a, cap_b = b, cap_outR = outR, cap_outC = outC;
    const unsigned long long total = node->total;
    GraphOperations::GB += (double)(total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;

    dim3 block_fwd(8, 8, 16);
    dim3 block_wgt(16,16,4);

    node->forward = [=]()
    {
        if(X->dim[1] != inp)
        {
            std::cout << "Runtime Error: Dimension Mismatch! in "<< name <<": \n"; Dimension(X);
            std::cout << "Actual input (Batch x depth): (" << X->dim[0] << "x" << X->dim[1] <<  ") \n";
            std::cout << "Expected input (Batch x depth): (" << X->dim[0] << "x" << inp <<  ") \n"; std::exit(1);
        }
        const int rbatch = X->dim[0];
        const int ra = X->dim[2];
        const int rb = X->dim[3];
        const int routR = (2 * pad + ra - c) / stride + 1;
        const int routC = (2 * pad + rb - d) / stride + 1;
        const unsigned long long rtotal = rbatch*out*routR*routC;

        if (rtotal > total || rbatch > cap_batch || ra > cap_a || rb > cap_b ||
            routR > cap_outR || routC > cap_outC)
        {
            printf("Runtime Error: %s has exceeded memory allocated capacity of %llu | assumed %llu\n", name.c_str(), total, rtotal);
            std::exit(1);
        }
        node->dim[0]=rbatch; node->dim[1]=out; node->dim[2]=routR; node->dim[3]=routC;
        node->total = rtotal;

        dim3 grid_forward((routC + block_fwd.x - 1) / block_fwd.x, (routR + block_fwd.y - 1) / block_fwd.y, (rbatch * out + block_fwd.z - 1) / block_fwd.z);

        //isNan(X);
        CV2D<<<grid_forward, block_fwd>>>(X->output,W1.output,B1.output,node->output,rbatch,out,inp,ra,rb,c,d,pad,stride);
        //CheckError("Forward Convolution in " + name);
    };

    node->backward = [=]()
    {
        const int rbatch = node->dim[0];
        const int routR = node->dim[2], routC = node->dim[3];
        const int ra = X->dim[2], rb = X->dim[3];

        dim3 grid_weight_grad((out + block_wgt.x - 1) / block_wgt.x, (inp + block_wgt.y - 1) / block_wgt.y, (c * d + block_wgt.z - 1) / block_wgt.z);
        dim3 grid_input_grad((rb + block_fwd.x - 1) / block_fwd.x, (ra + block_fwd.y - 1) / block_fwd.y,(rbatch * inp + block_fwd.z - 1) / block_fwd.z);

        //isNan(node, 1);
        GV2D<<<grid_weight_grad, block_wgt>>>(X->output,node->grad,W1.grad,rbatch,out,inp,ra,rb,c,d,pad,stride);
        Channel_Squeeze1D<<<out,tpb>>>(node->grad,B1.grad,rbatch,out,routR,routC);
        CV2D_GradInput<<<grid_input_grad, block_fwd>>>(node->grad,W1.output,X->grad,rbatch,out,inp,ra,rb,c,d,routR, routC,pad, stride);
        //CheckError("Weight + Bias + Input Gradient in " + name);
    };

    node->zero_grad = [=]()
    {
        Zerograd(node);
        Zerograd(W1);
        Zerograd(B1);
    };

    node->free = [=](){node->clear();};

    node->serious_free = [=]()
    {
        W1.clear();
        B1.clear();
    };

    node->accumulate = [=](double* global_scale)
    {
        W1.accumulate_grad(global_scale);
        B1.accumulate_grad(global_scale);
    };

    node->clipnorm = [=](const double* global_scale)
    {
        W1.gradnorm(global_scale);
        B1.gradnorm(global_scale);
    };

    node->updateParams = [=](const float lr, const bool adamw, const bool show= false)
    {
        W1.update(lr, adamw);
        B1.update(lr, adamw);
        if(show) {printHeadGPU(W1); printHeadGPU(B1);}
    };

    node->param_count = [=](unsigned long long *num_params)
    {
        *num_params += W1.total; 
        *num_params += B1.total;
    };

    node->printparams = [=](const bool full)
    {
        if(!full){printHeadGPU(W1); printHeadGPU(B1);}
        else {printGPU(W1); printGPU(B1);};
    };

    return node;
}

RTConvolute2DT::RTConvolute2DT(int Input, int Output, int C, int D, int stride, int padding, str param)
    :out(Output), inp(Input), c(C), d(D), pad(padding), stride(stride), name(param),
    W1(name + " Weight ",  out, inp, c, d), B1(name + " Bias ", 1, out, 1, 1)

{

}
void RTConvolute2DT::save(std::ofstream& f) const{W1.save(f); B1.save(f);}
void RTConvolute2DT::load(std::ifstream& f) {W1.load(f); B1.load(f);}
graph RTConvolute2DT::forward(const graph& X)
{
    if(X->dim[1] != inp)
    {
        std::cout << "Dimension Mismatch! in " << name << ": \n";
        Dimension(X);
        std::cout << "Actual input (Batch x depth): (" << X->dim[0] << "x" << X->dim[1] <<  ") \n";
        std::cout << "Expected input (Batch x depth): (" << X->dim[0] << "x" << inp <<  ") \n";
        std::exit(1);
    }

    const int batch = X->dim[0];
    const int inp_h = X->dim[2];
    const int inp_w = X->dim[3];
    const int out_h = (inp_h - 1) * stride - 2 * pad + c;
    const int out_w = (inp_w - 1) * stride - 2 * pad + d;

    auto node = std::make_shared<NodeBackProp>(name, batch, out, out_h, out_w, 1);
    node->inputs = {X};

    const int cap_batch = batch, cap_inp_h = inp_h, cap_inp_w = inp_w, cap_out_h = out_h, cap_out_w = out_w;
    const unsigned long long total = node->total;
    GraphOperations::GB += (double)(total + W1.total + B1.total) * sizeof(float) / (1ULL << 30);

    const int tpb = THREADSPERBLOCK;
    dim3 block(8, 8, 16);

    node->forward = [=]()
    {
        if(X->dim[1] != inp)
        {
            std::cout << "Runtime Error: Dimension Mismatch! in " << name << ": \n";
            Dimension(X);
            std::cout << "Actual input (Batch x depth): (" << X->dim[0] << "x" << X->dim[1] <<  ") \n";
            std::cout << "Expected input (Batch x depth): (" << X->dim[0] << "x" << inp <<  ") \n";
            std::exit(1);
        }
        const int rbatch = X->dim[0];
        const int rinp_h = X->dim[2];
        const int rinp_w = X->dim[3];
        const int rout_h = (rinp_h - 1) * stride - 2 * pad + c;
        const int rout_w = (rinp_w - 1) * stride - 2 * pad + d;
        const unsigned long long rtotal = rbatch*out*rout_h*rout_w;

        if (rtotal > total || rbatch > cap_batch || rinp_h > cap_inp_h || rinp_w > cap_inp_w ||
            rout_h > cap_out_h || rout_w > cap_out_w)
        {
            printf("Runtime Error: %s has exceeded memory allocated capacity of %llu | assumed %llu\n", name.c_str(), total, rtotal);
            std::exit(1);
        }
        node->dim[0]=rbatch; node->dim[1]=out; node->dim[2]=rout_h; node->dim[3]=rout_w;
        node->total = rtotal;

        dim3 grid_fwd((rout_w + block.x - 1) / block.x, (rout_h + block.y - 1) / block.y,(rbatch * out + block.z - 1) / block.z);

        //isNan(X);
        CVT2D<<<grid_fwd, block>>>(X->output, W1.output, B1.output, node->output, rbatch, out, inp, rinp_h, rinp_w, c, d, pad, stride);
        //CheckError("ConvTranspose2D Forward Kernel");
        //isNan(node);
    };

    node->backward = [=]()
    {
        const int rbatch = node->dim[0];
        const int rout_h = node->dim[2], rout_w = node->dim[3];
        const int rinp_h = X->dim[2], rinp_w = X->dim[3];

        dim3 grid_igrad((rinp_w + block.x - 1)/block.x,(rinp_h + block.y - 1) / block.y, (rbatch * inp + block.z - 1) / block.z);

        GVT2D<<<out,tpb>>>(X->output, node->grad, W1.grad, rbatch, out, inp, rinp_h, rinp_w, c, d, pad, stride);
        Channel_Squeeze1D<<<out,tpb>>>(node->grad, B1.grad, rbatch, out, rout_h, rout_w);
        //CheckError("Gradient w.r.t W and B1 for ConvTranspose2D");

        CVT2D_GradInput<<<grid_igrad, block>>>(node->grad, W1.output, X->grad, rbatch, out, inp, rinp_h, rinp_w, c, d, pad, stride);
        //CheckError("Gradient w.r.t input for ConvTranspose2D");
    };

    node->zero_grad = [=]()
    {
        Zerograd(node);
        Zerograd(W1);
        Zerograd(B1);
    };

    node->free = [=](){node->clear();};

    node->serious_free = [=]() {W1.clear();B1.clear();};

    node->accumulate = [=](double* global_scale)
    {   W1.accumulate_grad(global_scale);
        B1.accumulate_grad(global_scale);
    };

    node->clipnorm = [=](const double* global_scale)
    {
        W1.gradnorm(global_scale);
        B1.gradnorm(global_scale);
    };

    node->updateParams = [=](const float lr, const bool adamw, const bool show = false)
    {
        W1.update(lr, adamw);
        B1.update(lr, adamw);
        if(show) {printHeadGPU(W1); printHeadGPU(B1);}
    };

    node->param_count = [=](unsigned long long *num_params)
    {
        *num_params += W1.total; 
        *num_params += B1.total;
    };

    node->printparams = [=](const bool full)
    {
        if(full){printGPU(W1); printGPU(B1);}
        else {printHeadGPU(W1); printHeadGPU(B1);}
    };

    return node;
}
