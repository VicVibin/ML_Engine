#include "engine.h"

bool dimequate(const graph& A, const graph& B)
{
    bool result = true;
    for(int i = 0; i < 4; ++i) {if(A->dim[i] != B->dim[i]) result = false;}
    return result;
}

float ReadValueAt(const graph& X, const int idx, const bool grad)
{
    if(!X || !X->allocation || X->freed || idx < 0 || idx >= X->total)
    {
        std::cerr << "ReadValueAt: invalid node or index out of bounds\n";
        std::exit(1);
    }
    float out;
    if(!grad) cudaMemcpy(&out, X->output + idx, sizeof(float), cudaMemcpyDeviceToHost);
    else cudaMemcpy(&out, X->grad + idx, sizeof(float), cudaMemcpyDeviceToHost);
    return out;
}

void WriteValueAt(const graph& X, const float value, const int idx, const bool grad)
{
    // @brief: Writes to a graph output for flag 0, and 1 for grad
    if(!X || !X->allocation || X->freed || idx < 0 || idx >= X->total)
    {
        std::cerr << "WriteValueAt: invalid node or index out of bounds\n";
        std::exit(1);
    }
    if (!grad) cudaMemcpy(X->output + idx, &value, sizeof(float), cudaMemcpyHostToDevice);
    else cudaMemcpy(X->grad + idx, &value, sizeof(float), cudaMemcpyHostToDevice);
}

void diffuse(float* input, float* model, float* theta, const long long total, const int t, const int T, const double s, const uint64_t seed)
{
    if (t < 1 || T < 1) return;
    const double t_scale = ((double)t / T) + s;
    const double t_scale_1 = ((double)(t-1.0) / T) + s;
    const double cost_t = cos((t_scale/(1.0+s))*PIBY2);
    const double cost_t_1 = cos((t_scale_1/(1.0+s))*PIBY2);
    const double cost_t_b = cos((s/(1.0 + s))*PIBY2);
    const double alpha_hat = (cost_t*cost_t)/(cost_t_b*cost_t_b); 
    const double alpha_hat_1 = (cost_t_1*cost_t_1)/(cost_t_b*cost_t_b); 
    const double alpha_t = std::max(1e-5, alpha_hat / alpha_hat_1); //  a_t
    const double beta_t = std::min(0.999, std::max(0.0, 1.0 - alpha_t));  // b_t
    const double scale_out = 1.0 / sqrt(alpha_t);
    const double scale_mean = beta_t / sqrt(std::max(1.0 - alpha_hat, 1e-12));
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (tpb + total-1) / tpb;
    const double sqrt_beta = sqrt(beta_t);
    ScaleAdd<<<bpg, tpb>>>(input, model, theta, -scale_mean, total);
    //CheckError("Scale Subtract in Diffuse u_0 = X_t - (B_t / sqrt(1-a_hat))*e_0(X_t,t)");

    ScaleValue(theta, scale_out, total);
    //CheckError(" Scale in Diffuse 1/sqrt(a_t)*u_0");

    if(t > 1) ReplaceNoise<<<bpg, tpb>>>(input, theta, sqrt_beta, total, seed);
    else  Write<<<bpg, tpb>>>(theta, input, total);
    //CheckError(" X_t = U_0(t) + sqrt(b_t)*N(0,1)");
}

NodeBackProp::NodeBackProp(str name, int batch, int d1, int d2, int d3, int allocation) : op_name(name), allocation(allocation)
{
        const unsigned long long tpb = THREADSPERBLOCK;
        dim[0] = batch;
        dim[1] = d1;
        dim[2] = d2;
        dim[3] = d3;
        total = (long long)batch * d1 * d2 * d3;
        fixed_total = total;
        
        if(allocation == 1)
        {

            const unsigned long long bpg = (total+tpb-1)/tpb;
            if(show_allocation) printMem("Pre: " + op_name + " allocation");
            SafeCudaMalloc(op_name, output, total);
            SafeCudaMalloc(op_name, grad, total);
            CheckError("Scale initialization");
            if(show_allocation) printMem("Post: " + op_name + " allocation");
            fillKernel<<<bpg,tpb>>>(grad,0.0f, total);
            //CheckError("Fill Kernel for Gradient");
            
        }

        else
        {
            output = nullptr;
            grad = nullptr;
        }
}

void NodeBackProp::clear()
{
    if(!freed)
    {   
        if(output) cudaFree(output);
        if(grad) cudaFree(grad);
        output = nullptr;
        grad = nullptr;
        freed = true;
        inputs.clear();
        params.clear();
        op_name.clear();
        forward = nullptr;
        backward = nullptr;
        free = nullptr;
        zero_grad = nullptr;
        serious_free = nullptr;
        updateParams = nullptr;
        clipnorm = nullptr;
        accumulate = nullptr;
        printparams = nullptr;
        param_count = nullptr;
    }
}

void NodeBackProp::reshape(std::vector<int> new_dims)
{
    if(new_dims.size() !=4)
    {
        std::cerr << "Reshape only supports 4D tensors\n";
        std::exit(1);
    }
    
    long long new_total = (long long)new_dims[0]*new_dims[1]*new_dims[2]*new_dims[3];
    
    if(new_total != total)
    {
        std::cerr << "Reshape cannot change total size of tensor\n";
        std::cout<< "Dimensions for node: " << op_name << "\n";
        std::cout << "(";for(const auto& d : dim) std::cout << " x " << d <<"\t";std::cout<< ") \n";
        std::cout << "Attempting to reshape to " << "("; for(const auto& d : new_dims) std::cout << " x " << d <<"\t";std::cout<< ") \n";
        std::exit(1);
    }
    
    for(int i=0;i<4;++i){dim[i] = new_dims[i];}
}

void NodeBackProp::reshape(int arr[], const int size)
{
    if(size !=4)
    {
        std::cerr << "Reshape only supports 4D tensors\n";
        std::exit(1);
    }
    
    long long new_total = (long long)arr[0]*arr[1]*arr[2]*arr[3];
    
    if(new_total != total)
    {
        std::cerr << "Reshape cannot change total size of tensor\n";
        std::cout<< "Dimensions for node: " << op_name << "\n";
        std::cout << "(";for(const auto & d : dim) std::cout << " x " << d <<"\t"; std::cout<< ") \n";
        std::cout << "Attempting to reshape to " << "("; for(int i=0; i<size; ++i) std::cout << " x " << arr[i] <<"\t";std::cout<< ") \n";
        std::exit(1);
    }
    
    for(int i=0;i<4;++i){dim[i] = arr[i];}
}

Parameter::Parameter(str n, int out, int in, int row, int col, double norm, int alloc) : NodeBackProp(n, out, in, row, col, alloc), m(nullptr), v(nullptr), t(1), b1(0.9), b2(0.999), epsilon(1e-8), group_norm(norm), weight_decay(0.01f)
{
    if (alloc == 1)
    {
        std::random_device rd;
        const uint64_t seed =  ((uint64_t)rd() << 32) | rd();
        SafeCudaMalloc("M-matrix of Parameter",m,total);
        SafeCudaMalloc("V-matrix of Parameter",v,total);
        const unsigned long long tpb = THREADSPERBLOCK; 
        const unsigned long long bpg = (total+tpb-1) / tpb;
        Standard_Weights<<<bpg,tpb>>>(output, total, sqrtf(XAVIER/((float)in * row * col)), seed); 
        fillKernel<<<bpg,tpb>>>(m,0.0f,total);
        fillKernel<<<bpg,tpb>>>(v,0.0f,total);
    }
}

Parameter::Parameter(const Parameter& other) : NodeBackProp(other.op_name, other.dim[0], other.dim[1], other.dim[2], other.dim[3], other.allocation),
    m(nullptr), v(nullptr), t(other.t), b1(other.b1), b2(other.b2), epsilon(other.epsilon), batch_size(other.batch_size), group_norm(other.group_norm), weight_decay(other.weight_decay)
{
    if (allocation == 1 && !other.freed)
    {
        SafeCudaMalloc("M-matrix of Parameter", m, total);
        SafeCudaMalloc("V-matrix of Parameter", v, total);
        const unsigned long long tpb = THREADSPERBLOCK;
        const unsigned long long bpg = (total + tpb - 1) / tpb;
        Write<<<bpg, tpb>>>(other.output, output, total);
        Write<<<bpg, tpb>>>(other.grad, grad, total);
        Write<<<bpg, tpb>>>(other.m, m, total);
        Write<<<bpg, tpb>>>(other.v, v, total);
    }
    else
    {
        freed = other.freed;
    }
}

Parameter::Parameter(Parameter&& other) noexcept : NodeBackProp(other.op_name, other.dim[0], other.dim[1], other.dim[2], other.dim[3], 0),
    m(other.m), v(other.v), t(other.t), b1(other.b1), b2(other.b2), epsilon(other.epsilon), batch_size(other.batch_size), group_norm(other.group_norm), weight_decay(other.weight_decay)
{
    output = other.output;
    grad = other.grad;
    allocation = other.allocation;
    freed = other.freed;
    other.output = nullptr;
    other.grad = nullptr;
    other.m = nullptr;
    other.v = nullptr;
    other.freed = true;
}

void Parameter::save(std::ofstream& f) const
{
    uint32_t name_len = (uint32_t)op_name.size();
    f.write(reinterpret_cast<const char*>(&name_len), sizeof(uint32_t));
    f.write(op_name.data(), name_len);
    if (!f)
    {
        std::cerr << "File write failed saving parameter name: " << op_name << "\n";
        std::exit(1);
    }

    int64_t total64 = (int64_t)total;
    int32_t step32 = (int32_t)t;
    f.write(reinterpret_cast<const char*>(&total64), sizeof(int64_t));
    f.write(reinterpret_cast<const char*>(&step32), sizeof(int32_t));
    f.write(reinterpret_cast<const char*>(&b1), sizeof(float));
    f.write(reinterpret_cast<const char*>(&b2), sizeof(float));
    f.write(reinterpret_cast<const char*>(&epsilon), sizeof(float));
    f.write(reinterpret_cast<const char*>(&weight_decay), sizeof(float));
    f.write(reinterpret_cast<const char*>(&group_norm), sizeof(float));
    if (!f)
    {
        std::cerr << "File write failed saving parameter metadata: " << op_name << "\n";
        std::exit(1);
    }

    std::vector<float> host(total);

    // Save weights
    cudaMemcpy(host.data(), output, total * sizeof(float), cudaMemcpyDeviceToHost);
    CheckError("cudaMemcpy DeviceToHost weights in save: " + op_name);
    f.write(reinterpret_cast<const char*>(host.data()), total * sizeof(float));
    if (!f)
    {
        std::cerr << "File write failed saving weights: " << op_name << "\n";
        std::exit(1);
    }

    // Save Adam m moment
    cudaMemcpy(host.data(), m, total * sizeof(float), cudaMemcpyDeviceToHost);
    CheckError("cudaMemcpy DeviceToHost m in save: " + op_name);
    f.write(reinterpret_cast<const char*>(host.data()), total * sizeof(float));
    if (!f)
    {
        std::cerr << "File write failed saving m moment: " << op_name << "\n";
        std::exit(1);
    }

    // Save Adam v moment
    cudaMemcpy(host.data(), v, total * sizeof(float), cudaMemcpyDeviceToHost);
    CheckError("cudaMemcpy DeviceToHost v in save: " + op_name);
    f.write(reinterpret_cast<const char*>(host.data()), total * sizeof(float));
    if (!f)
    {
        std::cerr << "File write failed saving v moment: " << op_name << "\n";
        std::exit(1);
    }
}

void Parameter::load(std::ifstream& f){
    uint32_t name_len;
    f.read(reinterpret_cast<char*>(&name_len), sizeof(uint32_t));
    if (!f)
    {
        std::cerr << "File read failed reading name length for: " << op_name << "\n";
        std::exit(1);
    }

    std::string loaded_name(name_len, '\0');
    f.read(const_cast<char*>(loaded_name.data()), name_len);
    if (!f)
    {
        std::cerr << "File read failed reading name for: " << op_name << "\n";
        std::exit(1);
    }

    if (loaded_name != op_name)
    {
        std::cerr << "Parameter name mismatch: expected '" << op_name
                  << "' but got '" << loaded_name << "'\n";
        std::exit(1);
    }

    // Read and validate size
    int64_t loaded_total;
    int32_t loaded_t;
    f.read(reinterpret_cast<char*>(&loaded_total), sizeof(int64_t));
    f.read(reinterpret_cast<char*>(&loaded_t), sizeof(int32_t));
    f.read(reinterpret_cast<char*>(&b1), sizeof(float));
    f.read(reinterpret_cast<char*>(&b2), sizeof(float));
    f.read(reinterpret_cast<char*>(&epsilon), sizeof(float));
    f.read(reinterpret_cast<char*>(&weight_decay), sizeof(float));
    f.read(reinterpret_cast<char*>(&group_norm), sizeof(float));
    if (!f)
    {
        std::cerr << "File read failed reading metadata for: " << op_name << "\n";
        std::exit(1);
    }

    if (loaded_total != total)
    {
        std::cerr << "Parameter size mismatch for '" << op_name << "': expected " << total << " but loaded " << loaded_total << "\n";
        std::exit(1);
    }
    t = (loaded_t > 0) ? (int)loaded_t : 1;

    std::vector<float> host(total);

    // Load weights
    f.read(reinterpret_cast<char*>(host.data()), total * sizeof(float));
    if (!f)
    {
        std::cerr << "File read failed loading weights: " << op_name << "\n";
        std::exit(1);
    }
    cudaMemcpy(output, host.data(), total * sizeof(float), cudaMemcpyHostToDevice);
    CheckError("cudaMemcpy HostToDevice weights in load: " + op_name);

    // Load Adam m moment
    f.read(reinterpret_cast<char*>(host.data()), total * sizeof(float));
    if (!f)
    {
        std::cerr << "File read failed loading m moment: " << op_name << "\n";
        std::exit(1);
    }
    cudaMemcpy(m, host.data(), total * sizeof(float), cudaMemcpyHostToDevice);
    CheckError("cudaMemcpy HostToDevice m in load: " + op_name);

    // Load Adam v moment
    f.read(reinterpret_cast<char*>(host.data()), total * sizeof(float));
    if (!f)
    {
        std::cerr << "File read failed loading v moment: " << op_name << "\n";
        std::exit(1);
    }
    cudaMemcpy(v, host.data(), total * sizeof(float), cudaMemcpyHostToDevice);
    CheckError("cudaMemcpy HostToDevice v in load: " + op_name);
}

void Parameter::fresh_save(std::ofstream& f) const
{
    uint32_t name_len = (uint32_t)op_name.size();
    f.write(reinterpret_cast<const char*>(&name_len), sizeof(uint32_t));
    f.write(op_name.data(), name_len);
    int64_t total64 = (int64_t)total;
    f.write(reinterpret_cast<const char*>(&total64), sizeof(int64_t));
    if (!f)
    {
        std::cerr << "File write failed in fresh_save: " << op_name << "\n";
        std::exit(1);
    }
    std::vector<float> host(total);
    cudaMemcpy(host.data(), output, total * sizeof(float), cudaMemcpyDeviceToHost);
    CheckError("cudaMemcpy DeviceToHost weights in fresh_save: " + op_name);
    f.write(reinterpret_cast<const char*>(host.data()), total * sizeof(float));
    if (!f)
    {
        std::cerr << "File write failed saving weights in fresh_save: " << op_name << "\n";
        std::exit(1);
    }
}

void Parameter::fresh_load(std::ifstream& f)
{
    uint32_t name_len;
    f.read(reinterpret_cast<char*>(&name_len), sizeof(uint32_t));
    if (!f)
    {
        std::cerr << "File read failed reading name length in fresh_load: " << op_name << "\n";
        std::exit(1);
    }
    std::string loaded_name(name_len, '\0');
    f.read(const_cast<char*>(loaded_name.data()), name_len);
    if (!f || loaded_name != op_name)
    {
        std::cerr << "Parameter name mismatch in fresh_load: expected '" << op_name << "' but got '" << loaded_name << "'\n";
        std::exit(1);
    }
    int64_t loaded_total;
    f.read(reinterpret_cast<char*>(&loaded_total), sizeof(int64_t));
    if (!f || loaded_total != total)
    {
        std::cerr << "Parameter size mismatch in fresh_load for '" << op_name << "'\n";
        std::exit(1);
    }
    std::vector<float> host(total);
    f.read(reinterpret_cast<char*>(host.data()), total * sizeof(float));
    if (!f)
    {
        std::cerr << "File read failed loading weights in fresh_load: " << op_name << "\n";
        std::exit(1);
    }
    cudaMemcpy(output, host.data(), total * sizeof(float), cudaMemcpyHostToDevice);
    CheckError("cudaMemcpy HostToDevice weights in fresh_load: " + op_name);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (total + tpb - 1) / tpb;
    fillKernel<<<bpg, tpb>>>(m, 0.0f, total);
    fillKernel<<<bpg, tpb>>>(v, 0.0f, total);
    t = 1;
}

void Parameter::old_save(std::ofstream& f) const
{
    const uint32_t name_len = (uint32_t)op_name.size();
    const int old_total = (int)total;
    f.write(reinterpret_cast<const char*>(&name_len), sizeof(uint32_t));
    f.write(op_name.data(), name_len);
    f.write(reinterpret_cast<const char*>(&old_total), sizeof(int));

    std::vector<float> host(total);
    for (const float* buffer : {output, m, v})
    {
        cudaMemcpy(host.data(), buffer, total * sizeof(float), cudaMemcpyDeviceToHost);
        CheckError("cudaMemcpy DeviceToHost in old_save: " + op_name);
        f.write(reinterpret_cast<const char*>(host.data()), total * sizeof(float));
    }
    if (!f)
    {
        std::cerr << "File write failed in old_save: " << op_name << "\n";
        std::exit(1);
    }
}

void Parameter::old_load(std::ifstream& f)
{
    uint32_t name_len = 0;
    f.read(reinterpret_cast<char*>(&name_len), sizeof(uint32_t));
    std::string loaded_name(f ? std::min(name_len, 256u) : 0, '\0');
    f.read(loaded_name.data(), loaded_name.size());
    if (!f || loaded_name != op_name)
    {
        std::cerr << "Parameter name mismatch in old_load: expected '" << op_name << "' but got '" << loaded_name << "'\n";
        std::exit(1);
    }

    int loaded_total = 0;
    f.read(reinterpret_cast<char*>(&loaded_total), sizeof(int));
    if (!f || loaded_total != total)
    {
        std::cerr << "Parameter size mismatch in old_load for '" << op_name << "': expected " << total << " but loaded " << loaded_total << "\n";
        std::exit(1);
    }

    std::vector<float> host(total);
    for (float* buffer : {output, m, v})
    {
        f.read(reinterpret_cast<char*>(host.data()), total * sizeof(float));
        if (!f)
        {
            std::cerr << "File read failed in old_load: " << op_name << "\n";
            std::exit(1);
        }
        cudaMemcpy(buffer, host.data(), total * sizeof(float), cudaMemcpyHostToDevice);
        CheckError("cudaMemcpy HostToDevice in old_load: " + op_name);
    }
}

Parameter& Parameter::operator=(const Parameter& other)
{
    if (this == &other) return *this;
    if(dim[0] != other.dim[0] || dim[1] != other.dim[1] || dim[2] != other.dim[2] ||  dim[3] != other.dim[3])
    {
        std::cout << "Shape Mismatch in equator operator of Parameter " << this->op_name<< " and " << other.op_name;
        for(int i=0;i<4; ++i){ std::cout << " x " << this->dim[i]<<"\t";} std::cout << ") " << this->op_name << "shape \n";
        for(int i=0;i<4; ++i){ std::cout << " x " << other.dim[i]<<"\t";} std::cout << ") " << other.op_name<< "shape \n";
        std::exit(1);
    }
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (total + tpb - 1) / tpb;
    if (allocation == 1 && other.allocation == 1 && !freed && !other.freed)
    {
        Write<<<bpg, tpb>>>(other.output, output, other.total);
        Write<<<bpg, tpb>>>(other.m, m, other.total);
        Write<<<bpg, tpb>>>(other.v, v, other.total);
        CheckError(this->op_name + " = " + other.op_name);
    }
    t = other.t;
    b1 = other.b1;
    b2 = other.b2;
    epsilon = other.epsilon;
    group_norm = other.group_norm;
    weight_decay = other.weight_decay;
    return *this;
}

Parameter& Parameter::operator=(Parameter&& other) noexcept
{
    if (this == &other) return *this;
    clear();
    op_name = std::move(other.op_name);
    for (int i = 0; i < 4; ++i) dim[i] = other.dim[i];
    total = other.total;
    fixed_total = other.fixed_total;
    allocation = other.allocation;
    freed = other.freed;
    output = other.output;
    grad = other.grad;
    m = other.m;
    v = other.v;
    t = other.t;
    b1 = other.b1;
    b2 = other.b2;
    epsilon = other.epsilon;
    batch_size = other.batch_size;
    group_norm = other.group_norm;
    weight_decay = other.weight_decay;
    other.output = nullptr;
    other.grad = nullptr;
    other.m = nullptr;
    other.v = nullptr;
    other.freed = true;
    return *this;
}

void Parameter::update(const float lr, const OptimizerType W)
{   
        if (!allocation || freed) return;
        const unsigned long long tpb = THREADSPERBLOCK;
        const unsigned long long bpg = (total + tpb - 1) / tpb;
        //isNan("Gradient of " + op_name, grad, total);
        switch(W)
        {
            case OptimizerType::AdamW:
                AdamWUpdate<<<bpg, tpb>>>(output, grad, total, t, m, v, b1, b2,epsilon,weight_decay,lr);
                break;
            case OptimizerType::Adam:
                AdamUpdate<<<bpg, tpb>>>(output, grad, total,t, m, v, b1, b2, epsilon, lr);
                break;
            case OptimizerType::SGD:
                SGDUpdate<<<bpg, tpb>>>(output, grad, total, lr);
                break;
            case OptimizerType::Muon:
                MuonUpdate(output, grad, m, v, b1, lr, dim[2], dim[3]); 
                break;
        }
        //CheckError("Gradient Update in Parameter update");
        t++;
};

void Parameter::clear()
{
    if(!freed)
    {
        if(m) cudaFree(m);
        if(v) cudaFree(v);
        m = nullptr;
        v = nullptr;
        NodeBackProp::clear();
    }
}

void Parameter::accumulate_grad(double* global_scale)
{
        if (!allocation || freed) return;
        const unsigned long long tpb = THREADSPERBLOCK;
        const unsigned long long bpg = (total + tpb - 1) / tpb;
        SumSquared<<<bpg, tpb>>>(global_scale, grad, total);
        //CheckError("SSWarp in Gradient Norm of " + op_name); 
};

void Parameter::gradnorm(const double* global_scale){if (allocation && !freed) ScalePtr(grad, global_scale, total, 1);};

void Dimension(const graph& X)
{   std::cout<< "Dimensions for node: " << X->op_name << " "; printf("(%i x %i x %i x %i) \n", X->dim[0],X->dim[1],X->dim[2],X->dim[3]);
}

void Dimension(const Parameter& X)
{  std::cout<< "Dimensions for node: " << X.op_name << " " ; printf("(%i x %i x %i x %i) \n", X.dim[0],X.dim[1],X.dim[2],X.dim[3]);
}

void Zerograd(const Parameter& X)
{
    if (!X.allocation || X.freed) return;
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (tpb + X.total-1) / tpb;
    fillKernel<<<bpg,tpb>>>(X.grad, 0.0f, X.total);
}

void Zerograd(const graph& X)
{
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long n = (unsigned long long)X->fixed_total;
    const unsigned long long bpg = (tpb + n - 1) / tpb;
    if(X->allocation && !X->freed) fillKernel<<<bpg,tpb>>>(X->grad, 0.0f, n);
}

void isNan(const graph& X, const int type )
{
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (X->total + tpb-1)/tpb;
    if (type == 0) ISNAN<<<bpg,tpb>>>(X->output, X->total);
    else ISNAN<<<bpg,tpb>>>(X->grad, X->total);
    const str val = (type == 0) ? "'s output" : "'s grad";
    CheckError(X->op_name + val + " has nan value");
    return;
}

void isNan(const Parameter& X, const int type )
{
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (X.total + tpb-1)/tpb;
    if (type == 0) ISNAN<<<bpg,tpb>>>(X.output, X.total);
    else ISNAN<<<bpg,tpb>>>(X.grad, X.total);
    const str val = (type == 0) ? "output" : "grad";
    CheckError(X.op_name + val + " has nan value");
    return;
}

void CheckTargetSum(const graph& target, const float tol)
{
    static int* invalid = nullptr;
    if (!invalid) SafeCudaMalloc("CheckTargetSum", invalid, 1);
    const unsigned long long rows = target->total / target->dim[3];
    int count = 0;
    cudaMemset(invalid, 0, sizeof(int));
    SumToOneKernel<<<rows, THREADSPERBLOCK>>>(target->output, invalid, rows, target->dim[3], tol);
    cudaMemcpy(&count, invalid, sizeof(int), cudaMemcpyDeviceToHost);
    CheckError("CheckTargetSum");
    if (count == 0) return;
    printf("Runtime Error: Target does not sum to 1 (%i of %llu rows in %s)\n", count, rows, target->op_name.c_str());
    std::exit(1);
}

void printGPU(const graph& X, const int type)
{
    Dimension(X);
    int batch = X->dim[0];
    int ch     = X->dim[1];
    int rows   = X->dim[2];
    int cols   = X->dim[3];
    long long total  = X->total;
    std::vector<float> CPU(total);
    if (type == 0) cudaMemcpy(CPU.data(), X->output, total * sizeof(float), cudaMemcpyDeviceToHost);
    else cudaMemcpy(CPU.data(), X->grad, total * sizeof(float), cudaMemcpyDeviceToHost);
    
    if (type == 0) std::cout << "Printing dimensions for node " <<X->op_name << "->output \n";
    else std::cout << "Printing dimensions for node " <<X->op_name << "->grad \n";
    for(int b = 0; b < batch; ++b)
    {
    std::cout << "_____________________________________ \n";
    std::cout << " -----BATCH " << b << "-----  \n";

        for (int c = 0; c < ch; ++c){
        std::cout << "Channel " << c << ":\n";
        for (int r = 0; r < rows; ++r){
        for (int col = 0; col < cols; ++col){
        long long idx = ((long long)b*ch*rows*cols) + ((long long)c * rows * cols) + ((long long)r * cols) + col;
        std::cout << CPU[idx] << "\t";
        }
            std::cout << "\n";
        }
        std::cout << "------------------------------\n";
    }
    std::cout << "_____________________________________ \n \n \n";
    }

}

void printGPU(const Parameter& X, const int type)
{
    Dimension(X);
     int batch = X.dim[0];
    int ch     = X.dim[1];
    int rows   = X.dim[2];
    int cols   = X.dim[3];
    long long total  = X.total;

    std::vector<float> CPU(total);

    if (type == 0) cudaMemcpy(CPU.data(), X.output, total * sizeof(float), cudaMemcpyDeviceToHost);
    else cudaMemcpy(CPU.data(), X.grad, total * sizeof(float), cudaMemcpyDeviceToHost);

    
    if (type == 0) std::cout << "Printing dimensions for node " <<X.op_name << "->output \n";
    else std::cout << "Printing dimensions for node " <<X.op_name << "->grad \n";
    for(int b = 0; b < batch; ++b)
    {
    std::cout << "_____________________________________ \n";
    std::cout << " -----BATCH " << b << "-----  \n";

        for (int c = 0; c < ch; ++c){
        std::cout << "Channel " << c << ":\n";
        for (int r = 0; r < rows; ++r){
        for (int col = 0; col < cols; ++col){
        long long idx = ((long long)b*ch*rows*cols) + ((long long)c * rows * cols) + ((long long)r * cols) + col;
        std::cout << CPU[idx] << "\t";
        }
            std::cout << "\n";
        }
        std::cout << "------------------------------\n";
    }
    std::cout << "_____________________________________ \n \n \n";
    }
}

void printHeadGPU(const graph& X, const int type)
{
    Dimension(X);
    int ch     = X->dim[1];
    int rows   = X->dim[2];
    int cols   = X->dim[3];
    long long total  = X->total;

    std::vector<float> CPU(total);
    if (type == 0) cudaMemcpy(CPU.data(), X->output, total * sizeof(float), cudaMemcpyDeviceToHost);
    else cudaMemcpy(CPU.data(), X->grad, total * sizeof(float), cudaMemcpyDeviceToHost);

    if (type == 0) std::cout << "Printing values of node " <<X->op_name << "->output \n";
    else std::cout << "Printing values of node " <<X->op_name << "->grad \n";
    for (int c = 0; c < min(3,ch); ++c)
    {
        std::cout << "Channel " << c << ":\n";
        for (int r = 0; r < min(5,rows); ++r)
        {
            for (int col = 0; col < min(5,cols); ++col)
            {
                long long idx = ((long long)c * rows * cols) + ((long long)r * cols) + col;
                std::cout << CPU[idx] << "\t";
            }
            std::cout << "\n";
        }
        std::cout << "------------------------------\n";
    }
}

void printHeadGPU(const Parameter& X, const int type)
{
    Dimension(X);
    int ch     = X.dim[1];
    int rows   = X.dim[2];
    int cols   = X.dim[3];
    long long total  = X.total;

    std::vector<float> CPU(total);
    if (type == 0) cudaMemcpy(CPU.data(), X.output, total * sizeof(float), cudaMemcpyDeviceToHost);
    else cudaMemcpy(CPU.data(), X.grad, total * sizeof(float), cudaMemcpyDeviceToHost);

    if (type == 0) std::cout << "Printing dimensions for node " <<X.op_name << "->output \n";
    else std::cout << "Printing dimensions for node " <<X.op_name << "->grad \n";
    for (int c = 0; c < min(3,ch); ++c)
    {
        std::cout << "Channel " << c << ":\n";
        for (int r = 0; r < min(5, rows); ++r)
        {
            for (int col = 0; col < min(5, cols); ++col)
            {
                long long idx = ((long long)c * rows * cols) + ((long long)r * cols) + col;
                std::cout << CPU[idx] << "\t";
            }
            std::cout << "\n";
        }
        std::cout << "------------------------------\n";
    }
}

void BMinMaxNorm(const graph &X)
{
    /*
    @brief: Performs Batch Min-Max Normalization on input X for printing purposes. 
    This kernel computes the minimum and maximum values for each batch, normalizes
    the data to the range [0, 255], and prepares it for visualization. 
    It is designed to handle 4D tensors with dimensions (batch_size, channels, height, width) 
    and is optimized for GPU execution.
    */

    const int tpb = THREADSPERBLOCK;
    const int batch_size = X->dim[0];
    const int elements_per_batch = X->total / batch_size;
    
    float* G_max;
    float* G_min;
    SafeCudaMalloc("GPU batch maximum", G_max, batch_size);
    SafeCudaMalloc("GPU batch minimum", G_min, batch_size);

    fillKernel<<<(batch_size + tpb - 1) / tpb, tpb>>>(G_max, -FLT_MAX, batch_size);
    fillKernel<<<(batch_size + tpb - 1) / tpb, tpb>>>(G_min, FLT_MAX, batch_size);

    const int bpg_minmax = (batch_size * X->dim[1] + tpb - 1) / tpb;
    BMax<<<bpg_minmax, tpb>>>(X->output, G_max, batch_size, X->dim[1], elements_per_batch / X->dim[1]);
    BMin<<<bpg_minmax, tpb>>>(X->output, G_min, batch_size, X->dim[1], elements_per_batch / X->dim[1]);
    
    const int bpg_norm = (X->total + tpb - 1) / tpb;
    BatchMinMaxNorm<<<bpg_norm, tpb>>>(X->output, G_max, G_min, batch_size, X->total);
    BatchMinMaxDeNorm<<<bpg_norm, tpb>>>(X->output, 255.0f, 0.0f, batch_size, X->total);
    
    cudaFree(G_max);
    cudaFree(G_min);
    //CheckError("BatchMinMaxNorm Kernel");
}

void BMaxNorm(const graph & X)
{
    float *max, *min;
    const int tpb = THREADSPERBLOCK;
    SafeCudaMalloc("Max", max, X->dim[0]);
    SafeCudaMalloc("Min", min, X->dim[0]);
    fillKernel<<<(X->dim[0]+tpb-1)/tpb,tpb>>>(max,255.0f,X->dim[0]);
    fillKernel<<<(X->dim[0]+tpb-1)/tpb,tpb>>>(min,  0.0f,X->dim[0]);
    BatchMinMaxNorm<<<(X->total+tpb-1)/tpb,tpb>>>(X->output, max,min,X->dim[0], X->total); 
    cudaFree(max);
    cudaFree(min);

}

void StandardNorm(const graph &X, const float img_max, const float mean, const float std)
{
    const int tpb = THREADSPERBLOCK;
    const int bpg = (X->total + tpb - 1) / tpb;
    StdNorm<<<bpg, tpb>>>(X->output, img_max, mean, std, X->total);
    //CheckError("StandardNorm kernel");
}

void StandardDeNorm(const graph &X, const float img_max, const float mean, const float std)
{
    const int tpb = THREADSPERBLOCK;
    const int bpg = (X->total + tpb - 1) / tpb;
    StdDeNorm<<<bpg, tpb>>>(X->output, img_max, mean, std, X->total);
    //CheckError("StandardDeNorm kernel");
}

void prepare(const graph &base, const graph &input, const graph &target, const graph &t, int T, const uint64_t seed)
{
    if (input->total != target->total || t->dim[0] != base->dim[0])
    {
        std::cout << "SHAPE MISMATCH IN PREPARATION \n";
        Dimension(base); Dimension(input); Dimension(target); Dimension(t);
        std::exit(1);
    }

    const int batch = base->dim[0];
    const int tpb = THREADSPERBLOCK;
    const int bpg = (input->total+tpb-1)/tpb;

    Write<<<bpg,tpb>>>(base->output, input->output, input->total);
    GaussianNoise<<<bpg,tpb>>>(target->output, 0.f, 1.f, target->total, seed);
    AddNoise<<<bpg, tpb>>>(input->output, target->output, t->output, T, batch, input->total);
}

int ArgMaxToCPU(const graph& input, int* X)
{
    for(int i = 0; i < 3; i++)
    {if (input->dim[i] != 1)
        {
            printf("Dimension does not match kernel's required (1 x 1 x 1 x D)"); 
            Dimension(input);
            std::exit(1);
        }
    }
    
    ArgMax<<<1,1>>>(input->output, X, input->total);
    int max_id;
    cudaMemcpy(&max_id, X, sizeof(int), cudaMemcpyDeviceToHost);
    return max_id;
}

int TopKSampleToCPU(const graph& input, int* X, const int k)
{
    for (int i = 0; i < 3; ++i){
    if (input->dim[i] != 1)
    {
        printf("TopKSample: dimension mismatch at dim[%d]\n", i);
        Dimension(input);
        std::exit(1);
    }}

    if (k > THREADSPERBLOCK || k < 1)
    {
        printf("TopKSample: k must be in [1, %d], got %d\n", THREADSPERBLOCK, k);
        std::exit(1);
    }
    static std::mt19937 gen(std::random_device{}());
    static std::uniform_real_distribution<float> dist(1e-7f, 1.0f - 1e-7f);
    const float rand_val = dist(gen);
    TopKSampleKernel<<<1, 1>>>(input->output, X, input->total, k, rand_val);
    int sampled_id;
    cudaMemcpy(&sampled_id, X, sizeof(int), cudaMemcpyDeviceToHost);
    return sampled_id;
}

int ArgMaxToCPU(const graph& input)
{
    for(int i = 0; i < 3; i++)
    {if (input->dim[i] != 1)
        {
            printf("Dimension does not match kernel's required (1 x 1 x 1 x D)"); 
            Dimension(input);
            std::exit(1);
        }
    }
    static int* X = [](){ int* p = nullptr; SafeCudaMalloc("ArgMaxToCPU buf", p, 1); return p; }();
    ArgMax<<<1,1>>>(input->output, X, input->total);
    int max_id;
    cudaMemcpy(&max_id, X, sizeof(int), cudaMemcpyDeviceToHost);
    return max_id;
}

int TopKSampleToCPU(const graph& input, const int k)
{
    for (int i = 0; i < 3; ++i){
    if (input->dim[i] != 1)
    {
        printf("TopKSample: dimension mismatch at dim[%d]\n", i);
        Dimension(input);
        std::exit(1);
    }}

    if (k > THREADSPERBLOCK || k < 1)
    {
        printf("TopKSample: k must be in [1, %d], got %d\n", THREADSPERBLOCK, k);
        std::exit(1);
    }
    static int* X = [](){ int* p = nullptr; SafeCudaMalloc("TopKSampleToCPU buf", p, 1); return p; }();
    static std::mt19937 gen(std::random_device{}());
    static std::uniform_real_distribution<float> dist(1e-7f, 1.0f - 1e-7f);
    const float rand_val = dist(gen);
    TopKSampleKernel<<<1, 1>>>(input->output, X, input->total, k, rand_val);
    int sampled_id;
    cudaMemcpy(&sampled_id, X, sizeof(int), cudaMemcpyDeviceToHost);
    return sampled_id;
}

graph_tree topological_sort(const graph& root) 
{
    std::unordered_set<NodeBackProp*> visited;
    graph_tree result;
    
    std::function<void(const graph&)> dfs = [&](const graph& node) 
    {
        if (!node || visited.count(node.get())) return;
        
        visited.insert(node.get());
        for (const auto& input : node->inputs) 
        {
            dfs(input);
        }
        result.push_back(node);
    };
    
    dfs(root);

 
    return result;
}

graph_tree topological_sort_stop(const graph& root, const graph_tree& end_nodes) 
{
    std::unordered_set<NodeBackProp*> visited;
    for(const auto& node : end_nodes) visited.insert(node.get());    
    graph_tree result;
    
    std::function<void(const graph&)> dfs = [&](const graph& node) 
    {
        if (!node || visited.count(node.get())) return;
        visited.insert(node.get());
        for (const auto& input : node->inputs) {dfs(input);}
        result.push_back(node);
    };
    
    dfs(root);

 
    return result;
}

graph GraphOperations::Make(const str& name, const std::vector<int>& dim, const bool allocate)
{
    if(dim.size() != 4)
    {
        printf("GraphOperations::Make: Requires dimsize to be 4... Received: %lu \n", dim.size());
        std::exit(1);
    }
    auto node = std::make_shared<NodeBackProp>(name, dim[0], dim[1], dim[2], dim[3], allocate);
    node->inputs = {};
    GB += allocate * (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    node->forward = [=](){};
    node->backward= [=](){};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
}

graph GraphOperations::Copy(const graph& X)
{
    auto node = std::make_shared<NodeBackProp>("Copy of " + X->op_name, X->dim[0], X->dim[1], X->dim[2], X->dim[3],1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    node->forward = [=](){Write<<<bpg,tpb>>>(X->output, node->output, node->total);};
    node->backward= [=](){Accumulate<<<bpg,tpb>>>(node->grad, X->grad, node->total);};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
}

// ================= Utils  =================  //

graph GraphOperations::Route(const graph_tree& X, const graph& probs)
{
    const int tree_size = X.size(); 
    if(tree_size < 1 || probs->dim[3] != tree_size)
    {
        std::cout << "Mismatch between number of routed kernels and the probabilities of routes \n";
        std::cout << "Expected: " << tree_size << "\n";
        Dimension(probs);
        exit(1);
    }

    for(int i = 1; i < X.size(); i++)
    {
        if (!same_dim(X[0], X[i]))
        {
            std::cout << "Routing function requires the same size buffers for gradients to flow through \n";
            Dimension(X[0]); Dimension(X[i]);
            exit(1);
        }   
    }

    
    const str name = "Router";
    auto node = GraphOperations::like(X[0], name);
    node->inputs = X;
    node->inputs.push_back(probs);
    auto active_branch = std::make_shared<graph>(X[0]);
    
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total + tpb - 1) / tpb;
    
    node->forward = [=]() mutable 
    {
        int idx = TopKSampleToCPU(probs, tree_size);
        graph current_input = X[idx];
        *active_branch = current_input; 
        Write<<<bpg, tpb>>>(current_input->output, node->output, node->total);
        node->op_name = "Routed to " + current_input->op_name + "| Prob: " + std::to_string(ReadValueAt(probs, idx)) + " }";
    };
    node->backward = [=](){Accumulate<<<bpg, tpb>>>(node->grad, (*active_branch)->grad, node->total);};
    node->zero_grad = [=](const bool also_params) { Zerograd(node); };
    node->free = [=]() { node->clear(); };
    
    return node;
}


graph GraphOperations::Route(const graph& A, const graph& B, const float prob)
{
    if (!same_dim(A, B))
    {
        std::cout << "Routing function requires the same size buffers for gradients to flow through \n";
        exit(1);
    }
    
    const str name = "Route: {" + A->op_name + " , " + B->op_name + "} at build";
    auto node = GraphOperations::like(A, name);
    node->inputs = {A, B};
    auto active_branch = std::make_shared<graph>(A);
    static std::mt19937 gen(std::random_device{}());
    static std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total + tpb - 1) / tpb;
    
    node->forward = [=]() mutable 
    {
        float roll = dist(gen);
        graph current_input = (roll < prob) ? B : A;
        *active_branch = current_input; 
        Write<<<bpg, tpb>>>(current_input->output, node->output, node->total);
        node->op_name =  "Route: {" + A->op_name + " , " + B->op_name + "| Prob:" + std::to_string(roll) + " }";
    };
    node->backward = [=]() {Accumulate<<<bpg, tpb>>>(node->grad, (*active_branch)->grad, node->total);};
    node->zero_grad = [=](const bool also_params) { Zerograd(node); };
    node->free = [=]() { node->clear(); };
    
    return node;
}

graph GraphOperations::like(const graph& X, const str name) // Does not track X ==== Made to track X last night... Big Change
{
    auto node = std::make_shared<NodeBackProp>(name, X->dim[0], X->dim[1], X->dim[2], X->dim[3],1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward = [=](){return;};
    node->backward= [=](){return;};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
}

graph GraphOperations::identity(const graph& X) // Does not track X;
{
    auto node = std::make_shared<NodeBackProp>(X->op_name, X->dim[0], X->dim[1], X->dim[2], X->dim[3],1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float)/(1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total + tpb-1)/tpb;
    node->forward = [=](){Write<<<bpg,tpb>>>(X->output, node->output, node->total);};
    node->backward= [=](){Accumulate<<<bpg,tpb>>>(node->grad, X->grad, node->total);};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
}

// ==================== Linear Algebra Ops =================== //

graph GraphOperations::identity_like(const graph& X)
{

    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    if(c != d)
    {
        std::cout << "Identity_like matrices can only be constructed as squares, input" << X->op_name << " is not a square \n";
        std::exit(1); 
    }
    auto node = std::make_shared<NodeBackProp>("Identity Matrix",a,b,c,d,1);
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1)/tpb;
    identityKernel<<<bpg,tpb>>>(node->output,a,b,c);
    CheckError("IdentityKernel");
    node->inputs = {X};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
}

std::pair<graph, graph> GraphOperations::LU_factorize(const graph& X) // Returns LU Matrices;
{
    if(X->dim[2] != X->dim[3])
    {
        std::cout << "LU_factorize requires square matrices, input " << X->op_name << " is not square \n";
        Dimension(X); std::exit(1);
    }
    const int B = X->dim[0], C = X->dim[1], H = X->dim[2];
    auto L = std::make_shared<NodeBackProp>("L of " + X->op_name, B,C,H,H,1);
    auto U = std::make_shared<NodeBackProp>("U of " + X->op_name, B,C,H,H,1);
    L->inputs = {X}; U->inputs = {X};
    GB += (double)(L->total + U->total) * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (X->total+tpb-1)/tpb;
    const unsigned long long bc_bpg = ((unsigned long long)B * C + tpb - 1) / tpb;
    const unsigned long long bch_bpg = ((unsigned long long)B * C * H + tpb - 1) / tpb;
    const unsigned long long k2_total = (unsigned long long)B * C * H * H;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid_kk((H + block.x - 1) / block.x, (H + block.y - 1) / block.y, B * C);

    struct LUScratch {
        float *Lt_dL, *dU_Ut, *M, *Linv, *Uinv, *Y_id, *tmp;
        int *piv;
        uint64_t last_fwd_step;
        bool backward_done;
        ~LUScratch() {
            if(Lt_dL) cudaFree(Lt_dL); if(dU_Ut) cudaFree(dU_Ut); if(M) cudaFree(M);
            if(Linv) cudaFree(Linv); if(Uinv) cudaFree(Uinv); if(Y_id) cudaFree(Y_id); if(tmp) cudaFree(tmp);
            if(piv) cudaFree(piv);
        }
    };
    auto sc = std::make_shared<LUScratch>(LUScratch{nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,UINT64_MAX,false});
    SafeCudaMalloc("LU Lt_dL", sc->Lt_dL, k2_total);
    SafeCudaMalloc("LU dU_Ut", sc->dU_Ut, k2_total);
    SafeCudaMalloc("LU M",     sc->M,     k2_total);
    SafeCudaMalloc("LU Linv",  sc->Linv,  k2_total);
    SafeCudaMalloc("LU Uinv",  sc->Uinv,  k2_total);
    SafeCudaMalloc("LU Y_id",  sc->Y_id,  k2_total);
    SafeCudaMalloc("LU tmp",   sc->tmp,   k2_total);
    SafeCudaMalloc("LU piv",   sc->piv,   (unsigned long long)B * C * H);

    auto run_forward = [=]()
    {
        if(sc->last_fwd_step == GraphOperations::forward_step) return;
        Write<<<bpg,tpb>>>(X->output, U->output, X->total);
        identityKernel<<<bpg,tpb>>>(L->output, B, C, H);
        lu_factorization_pivoted<<<bc_bpg,tpb>>>(L->output, U->output, sc->piv, nullptr, B, C, H, H);
        sc->last_fwd_step = GraphOperations::forward_step;
        sc->backward_done = false;
    };

    auto run_backward_L = [=]()
    {
        bcmmATB<<<grid_kk, block>>>(L->output, L->grad, sc->Lt_dL, B, C, H, H, H, 0, 3, 3, 3);
        tril_triu_combine_kernel<<<bpg, tpb>>>(sc->Lt_dL, nullptr, sc->M, B, C, H);
        solveLX<<<bch_bpg, tpb>>>(L->output, sc->Linv, B, C, H);
        identityKernel<<<bpg, tpb>>>(sc->Y_id, B, C, H);
        solveUy<<<bch_bpg, tpb>>>(U->output, sc->Y_id, sc->Uinv, B, C, H);
        bcmmATB<<<grid_kk, block>>>(sc->Linv, sc->M, sc->tmp, B, C, H, H, H, 0, 3, 3, 3);
        bcmmABT<<<grid_kk, block>>>(sc->tmp, sc->Uinv, sc->Y_id, B, C, H, H, H, 0, 3, 3, 3);
        permute_rows_add_kernel<<<bpg, tpb>>>(sc->Y_id, X->grad, sc->piv, B, C, H);
    };

    auto run_backward_U = [=]()
    {
        bcmmABT<<<grid_kk, block>>>(U->grad, U->output, sc->dU_Ut, B, C, H, H, H, 0, 3, 3, 3);
        tril_triu_combine_kernel<<<bpg, tpb>>>(nullptr, sc->dU_Ut, sc->M, B, C, H);
        solveLX<<<bch_bpg, tpb>>>(L->output, sc->Linv, B, C, H);
        identityKernel<<<bpg, tpb>>>(sc->Y_id, B, C, H);
        solveUy<<<bch_bpg, tpb>>>(U->output, sc->Y_id, sc->Uinv, B, C, H);
        bcmmATB<<<grid_kk, block>>>(sc->Linv, sc->M, sc->tmp, B, C, H, H, H, 0, 3, 3, 3);
        bcmmABT<<<grid_kk, block>>>(sc->tmp, sc->Uinv, sc->Y_id, B, C, H, H, H, 0, 3, 3, 3);
        permute_rows_add_kernel<<<bpg, tpb>>>(sc->Y_id, X->grad, sc->piv, B, C, H);
    };

    L->forward = run_forward;
    U->forward = run_forward;
    L->backward = run_backward_L;
    U->backward = run_backward_U;

    L->free = [=](){L->clear();}; U->free = [=](){U->clear();};
    L->zero_grad = [=](const bool also_params) {Zerograd(L); sc->backward_done = false;};
    U->zero_grad = [=](const bool also_params) {Zerograd(U); sc->backward_done = false;};
    return {L,U};
}

graph GraphOperations::Inverse(const graph& X)
{
    if(X->dim[2] != X->dim[3])
    {
        std::cout << "Inverse can only be applied to square matrices, input " << X->op_name << " is not square \n";
        Dimension(X);
        std::exit(1);
    }
    const int B = X->dim[0], C = X->dim[1], H = X->dim[2];
    auto node = std::make_shared<NodeBackProp>("Inverse of " + X->op_name, B, C, H, H, 1);
    auto Y = like(X, "Intermediate for Inverse");
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1)/tpb;
    const unsigned long long bc_bpg = ((unsigned long long)B * C + tpb - 1) / tpb;
    const unsigned long long bch_bpg = ((unsigned long long)B * C * H + tpb - 1) / tpb;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((H + block.x - 1) / block.x, (H + block.y - 1) / block.y, B*C);
    float* U;
    int* piv;
    SafeCudaMalloc("U", U, X->total);
    SafeCudaMalloc("Inverse piv", piv, (unsigned long long)B * C * H);
    node->forward = [=]()
    {
        Write<<<bpg,tpb>>>(X->output, U, X->total);
        identityKernel<<<bpg,tpb>>>(Y->output, B,C,H);
        lu_factorization_pivoted<<<bc_bpg,tpb>>>(Y->output, U, piv, nullptr, B,C,H,H);
        solveLX<<<bch_bpg,tpb>>>(Y->output, Y->grad, B, C, H, piv);
        solveUy<<<bch_bpg,tpb>>>(U, Y->grad, node->output, B, C, H);    
    };

    node->backward = [=]()
    {
        // Derivation: Z = X^-1, dZ = -Z*dX*Z => dX = -Z^T * dZ * Z^T
        bcmmATB<<<grid, block>>>(node->output, node->grad, Y->grad, B, C, H, H, H, 0, 3, 3, 3);
        bcmmABT<<<grid, block>>>(Y->grad, node->output, X->grad, B, C, H, H, H, 1, 3, 3, 3, -1.0f);
    };

    node->free = [=](){node->clear(); Y->clear(); cudaFree(U); cudaFree(piv);};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::InverseAug(const graph& X)
{
    if(X->dim[2] != X->dim[3])
    {
        std::cout << "Inverse can only be applied to square matrices, input " << X->op_name << " is not square \n";
        Dimension(X);
        std::exit(1);
    }

    const int B = X->dim[0], C = X->dim[1], H = X->dim[2];
    auto node = like(X, "Inverse of " + X->op_name);
    auto    Y = like(X, "Intermediate for Inverse");
    node->inputs = {X}; Y->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1)/tpb;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((H + block.x - 1) / block.x, (H + block.y - 1) / block.y, B*C);
    node->forward = [=]()
    {
        //isNan(X);
        identityKernel<<<bpg,tpb>>>(node->output, B,C,H);
        Write<<<bpg,tpb>>>(X->output, Y->output, X->total);
        augmentedRowReduction<<<((unsigned long long)B*C+tpb-1)/tpb,tpb>>>(Y->output, node->output, B, C, H);
        //CheckError("Inverse forward");
    };

    node->backward = [=]()
    {
        // Derivation: Z = X^-1, dZ = -Z*dX*Z => dX = -Z^T * dZ * Z^T
        bcmmATB<<<grid, block>>>(node->output, node->grad, Y->grad, B, C, H, H, H, 0, 3, 3, 3);
        bcmmABT<<<grid, block>>>(Y->grad, node->output, X->grad, B, C, H, H, H, 1, 3, 3, 3, -1.0f);
        CheckError("Inverse Backward using bcmm kernels");
    };

    node->free = [=](){node->clear(); Y->clear();};
    //node->zero_grad = [=](const bool also_params){Zerograd(node);};   Already defined by like   
    return node;
}

graph GraphOperations::Determinant(const graph& X)
{    
    if(X->dim[2] != X->dim[3])
    {
        std::cout << "Determinant can only be applied to square matrices, input " << X->op_name << " is not square \n";
        Dimension(X);
        std::exit(1);
    }
    
    const int B = X->dim[0], C = X->dim[1], H = X->dim[2];
    auto node = std::make_shared<NodeBackProp>("Determinant of " + X->op_name, B, C, 1, 1, 1);
    auto L = like(X, "L");
    auto U = like(X, "U");
    auto Y = like(X, "Intermediate for Determinant and Inverse");
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (X->total+tpb-1)/tpb;
    const unsigned long long bc_bpg = ((unsigned long long)B * C + tpb - 1) / tpb;
    float* det_sign = nullptr;
    SafeCudaMalloc("Det sign", det_sign, (unsigned long long)B * C);

    node->forward = [=]()
    {
        //isNan(X);
        identityKernel<<<bpg, tpb>>>(L->output, B, C, H);
        Write<<<bpg,tpb>>>(X->output,U->output, X->total);
        lu_factorization_pivoted<<<bc_bpg,tpb>>>(L->output, U->output, nullptr, det_sign, B, C, H, H);
        scalar_diagonal_product<<<bc_bpg,tpb>>>(U->output, node->output, B, C, H);
        mulKernel<<<bc_bpg,tpb>>>(node->output, det_sign, node->output, (unsigned long long)B * C, false);
        //CheckError("Determinant forward");    
    };

    node->backward = [=]()
    {
        //isNan(node,1);
        identityKernel<<<bpg,tpb>>>(U->grad, B, C, H);
        Write<<<bpg,tpb>>>(X->output, Y->output, X->total);
        augmentedRowReduction<<<bc_bpg,tpb>>>(Y->output, U->grad, B, C, H);
        transpose<<<bpg,tpb>>>(U->grad, L->grad, B, C, H, H);
        AccumulateBC_Grad<<<bpg,tpb>>>(L->grad, node->output, node->grad, X->grad, B, C, H, H);
        //CheckError("Determinant Backward");
    };

    node->free = [=](){node->clear(); L->clear(); U->clear(); Y->clear(); cudaFree(det_sign);};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};      
    return node;
}

std::tuple<graph,graph,graph> GraphOperations::Schurr(const graph& X)
{

    if(X->dim[2] != X->dim[3])
    {
        std::cout << "Eigenvalue decomposition can only be applied to square matrices, input " << X->op_name << " is not square \n";
        Dimension(X);
        std::exit(1);
    }
    
    const int B = X->dim[0], C = X->dim[1], H = X->dim[2];
    const int UPPER_BOUND  = std::min(128, std::max(64, 8 * H));
    auto P = GraphOperations::like(X, "P of " + X->op_name);
    auto D = GraphOperations::like(X, "D of " + X->op_name);
    auto P_inv = GraphOperations::like(X, "P inverse of " + X->op_name);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (X->total+tpb-1)/tpb;
    const unsigned long long bc_bpg = ((unsigned long long)B * C + tpb - 1) / tpb;
    struct SchurScratch {
        float *Q, *R, *U, *Y;
        uint64_t last_fwd_step;
        bool backward_done;
        ~SchurScratch() {
            if(Q) cudaFree(Q); if(R) cudaFree(R); if(U) cudaFree(U); if(Y) cudaFree(Y);
        }
    };
    auto sc = std::make_shared<SchurScratch>(SchurScratch{nullptr,nullptr,nullptr,nullptr,UINT64_MAX,false});
    SafeCudaMalloc("Q", sc->Q, X->total);
    SafeCudaMalloc("R", sc->R, X->total);
    SafeCudaMalloc("U", sc->U, X->total);
    SafeCudaMalloc("Y", sc->Y, X->total);
    
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((H+block.x-1)/block.x, (H+block.y-1)/block.y, B * C);
    GB += (double)(4 * X->total) * sizeof(float) / (1ULL << 30);

    auto run_forward = [=]()
    {
        if(sc->last_fwd_step == GraphOperations::forward_step) return;
        Write<<<bpg,tpb>>>(X->output, sc->Q, X->total);
        gram_schmidt_cols<<<(unsigned long long)B * C, tpb>>>(sc->Q, sc->R, B, C, H);
        Write<<<bpg, tpb>>>(sc->Q, sc->U, X->total);
        bcmm<<<grid,block>>>(sc->R, sc->Q, D->output, B, C, H, H, H);
        for(int i = 0; i < UPPER_BOUND; ++i)
        {
            Write<<<bpg,tpb>>>(D->output, sc->Q, X->total);
            gram_schmidt_cols<<<(unsigned long long)B * C, tpb>>>(sc->Q, sc->R, B, C, H);
            bcmm<<<grid,block>>>(sc->U, sc->Q, P->output, B, C, H, H, H);
            bcmm<<<grid,block>>>(sc->R, sc->Q, D->output, B, C, H, H, H);
            Write<<<bpg,tpb>>>(P->output, sc->U, X->total);
        }
        transpose<<<bpg,tpb>>>(P->output, P_inv->output, B, C, H, H);
        sc->last_fwd_step = GraphOperations::forward_step;
        sc->backward_done = false;
    };

    P->forward = run_forward;
    D->forward = run_forward;
    P_inv->forward = run_forward;
    P->backward = [=](){ schur_backward_kernel<<<bc_bpg, tpb>>>(P->output, D->output, P_inv->output, P->grad, nullptr, nullptr, sc->Q, sc->Y, X->grad, B, C, H); };
    D->backward = [=](){ schur_backward_kernel<<<bc_bpg, tpb>>>(P->output, D->output, P_inv->output, nullptr, D->grad, nullptr, sc->Q, sc->Y, X->grad, B, C, H); };
    P_inv->backward = [=](){ schur_backward_kernel<<<bc_bpg, tpb>>>(P->output, D->output, P_inv->output, nullptr, nullptr, P_inv->grad, sc->Q, sc->Y, X->grad, B, C, H); };

    P->zero_grad    = [=](const bool also_params){Zerograd(P); sc->backward_done = false;};
    D->zero_grad    = [=](const bool also_params){Zerograd(D); sc->backward_done = false;};
    P_inv->zero_grad= [=](const bool also_params){Zerograd(P_inv); sc->backward_done = false;};
    
    P->free = [=](){ P->clear(); };
    D->free = [=](){ D->clear(); };
    P_inv->free = [=](){ P_inv->clear(); };
    return {P,D,P_inv};
}

// ==================== Tensor Ops =================== //

graph GraphOperations::StandardNorm(const graph& X, const float max, const float mean, const float std)
{
    if (max == 0.0f || std == 0.0f)
    {
        std::cerr << "StandardNorm: max and std must be non-zero\n";
        std::exit(1);
    }
    auto node = like(X, "Standard Normalization");
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1)/tpb;

    node->forward = [=]()
    {
        Write<<<bpg, tpb>>>(X->output, node->output, node->total);
        StdNorm<<<bpg,tpb>>>(node->output, max, mean, std, node->total);
    };

    node->backward = [=]()
    {
       Accumulate<<<bpg,tpb>>>(node->grad, X->grad, node->total, 1.0f / (max * std));
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};    
    return node;
}

graph GraphOperations::Dropout(const graph& X, const float p, const bool eval)
{
    if(p == 1.0){printf("P cannot be 1... Scale  by 0 will cause NaN vals"); exit(1);}
    
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Dropout " + X->op_name, a,b,c,d,1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    std::random_device *rd = new std::random_device();
    float* mask = nullptr;
    if(!eval) SafeCudaMalloc("Dropout Mask", mask, node->total);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    node->forward = [=]()
    {
    const uint64_t seed = ((uint64_t)rd->operator()() << 32) | rd->operator()();
    if (!eval) dropoutKernel<<<bpg,tpb>>>(X->output, mask, node->output, node->total, p, seed, 0);
    else       Write<<<bpg,tpb>>>(X->output, node->output, node->total);
    };

    node->backward = [=]()
    {
        if (!eval) dropoutKernel<<<bpg,tpb>>>(node->grad, mask, X->grad, node->total, p, 0, 1);
        else       Accumulate<<<bpg,tpb>>>(node->grad, X->grad, node->total); // Y[idx] += X[idx]
    };
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    node->free = [=]()
    {
        delete rd;
        cudaFree(mask);
        node->clear();
    };
    return node;
}

graph GraphOperations::HeadifytoChannel(const graph& X, const int heads)
{
    if (X->dim[1] != 1 || X->dim[3] % heads != 0)
    {
        std::cerr << "Headify: channel must be 1 and embed must be divisible by heads\n";
        Dimension(X); std::exit(1);
    }
    const int b = X->dim[0], seq = X->dim[2], embed = X->dim[3], head_dim = embed / heads;
    auto node = std::make_shared<NodeBackProp>("Headified " + X->op_name, b, heads, seq, head_dim, 1);
    const int tpb = THREADSPERBLOCK;
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward  = [=]() mutable
    {
        HeadifyColChannel<<<(node->total+tpb-1)/tpb, tpb>>>(X->output,    node->output, b, heads, seq, head_dim, 0);
    };
    node->backward = [=](){ HeadifyColChannel<<<(node->total+tpb-1)/tpb, tpb>>>(node->grad,   X->grad,      b, heads, seq, head_dim, 1); };
    node->zero_grad = [=](const bool also_params){ Zerograd(node); };
    node->free      = [=](){ node->clear(); };
    return node;
}

graph GraphOperations::DeHeadify(const graph& X)
{
    const int b = X->dim[0], heads = X->dim[1], seq = X->dim[2], head_dim = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Deheadified " + X->op_name, b, 1, seq, heads * head_dim, 1);
    const int tpb = THREADSPERBLOCK;
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward  = [=](){ HeadifyColChannel<<<(node->total+tpb-1)/tpb, tpb>>>(X->output,  node->output, b, heads, seq, head_dim, 2); };
    node->backward = [=](){ HeadifyColChannel<<<(node->total+tpb-1)/tpb, tpb>>>(node->grad, X->grad,      b, heads, seq, head_dim, 3); };
    node->zero_grad = [=](const bool also_params){ Zerograd(node); };
    node->free      = [=](){ node->clear(); };
    return node;
}

graph GraphOperations::Permute(const graph& X, const int i0, const int i1, const int i2, const int i3)
{
    int perm[4] = {i0, i1, i2, i3};
    bool seen[4] = {false, false, false, false};
    for(int i = 0; i < 4; ++i)
    {
        if(perm[i] < 0 || perm[i] > 3 || seen[perm[i]])
        {
            std::cerr << "Permute: invalid permutation (" << i0 << "," << i1 << "," << i2 << "," << i3 << ")\n";
            std::exit(1);
        }
        seen[perm[i]] = true;
    }
    const int a = X->dim[0]; const int pa = X->dim[i0];
    const int b = X->dim[1]; const int pb = X->dim[i1];
    const int c = X->dim[2]; const int pc = X->dim[i2];
    const int d = X->dim[3]; const int pd = X->dim[i3];
    int inv_perm[4];
    for(int i = 0; i < 4; i++) {inv_perm[perm[i]] = i;}
    auto node = std::make_shared<NodeBackProp>("Permuted " + X->op_name, pa, pb, pc, pd, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1) / tpb;
    node->forward = [=]()
    {
        permute<<<bpg,tpb>>>(X->output, node->output, a, b, c, d, i0, i1, i2, i3, false);
        //CheckError("Permute forward");
    };
    
    node->backward = [=]()
    {
        permute<<<bpg,tpb>>>(node->grad, X->grad, pa, pb, pc, pd, inv_perm[0], inv_perm[1], inv_perm[2], inv_perm[3], true);
        //CheckError("Permute backward");
    };
    
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::Clamp(const graph& X, const float min, const float max)
{
    const int batch = X->dim[0];
    const int channels = X->dim[1];
    const int a = X->dim[2];
    const int b = X->dim[3];

    auto node = std::make_shared<NodeBackProp>("Clamp", batch, channels, a, b, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;

    node->forward = [=]()
    {
        //isNan(X);
        clampKernel<<<bpg,tpb>>>(X->output,nullptr,node->output,min, max, node->total);
        //CheckError("Exp forward");
    };

    node->backward = [=]()
    {
        clampKernel<<<bpg,tpb>>>(X->output, node->grad, X->grad,min, max, node->total,1);
        //CheckError("Exp Backward");
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};

        
    return node;
}

graph GraphOperations::RoPE(const graph& X, const int* start_idx, const int head_dim) // 1 based indexing of start_idx
{
    if (X->dim[1] != 1 || X->dim[3] % 2 != 0 || (head_dim != 0 && (head_dim < 2 || head_dim % 2 != 0 || X->dim[3] % head_dim != 0)))
    {
        std::cerr << "RoPE expects input with channel dimension of 1, even spatial width, and valid even head_dim\n";
        Dimension(X);
        std::exit(1);
    }

    const int batch = X->dim[0];
    const int rows = X->dim[2];
    const int cols = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("RoPE", batch, 1, rows, cols, 1);
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1) / tpb;
    auto saved_start = std::make_shared<int>(1);
    node->inputs = {X};

    node->forward = [=]()
    {
        const int s = start_idx ? *start_idx : 1;
        if (s < 1)
        {
            std::cerr << "Runtime Error: RoPE requires 1-based start_idx >= 1\n";
            std::exit(1);
        }
        *saved_start = s;
        RotaryPositionalEncoding<<<bpg,tpb>>>(X->output, node->output, batch, 1, rows, cols, (unsigned int)s, false, (unsigned int)head_dim);
    };

    node->backward = [=]()
    {
        RotaryPositionalEncoding<<<bpg,tpb>>>(node->grad, X->grad, batch, 1, rows, cols, (unsigned int)(*saved_start), true, (unsigned int)head_dim);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
        
}

graph GraphOperations::PositionalEncoding(const graph& t, const int d_model)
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
    const int batch = t->dim[0];
    auto node = std::make_shared<NodeBackProp>("SinoSuodalPosEncoding", t->dim[0], 1, 1, d_model, 1);
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1) / tpb;
    node->inputs = {t};
    node->forward = [=]()
    {
        PEncoding<<<bpg,tpb>>>(node->output, t->output, batch, d_model, node->total);
        //CheckError("SinoSuodal Positional Encoding forward");
    };
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
        
}

graph GraphOperations::MatrixPositionalEncoding(const graph& X, const int* start_idx) // 1 based indexing of start_idx
{
    if (X->dim[1] != 1)
    {
        std::cerr << "MatrixPositionalEncoding expects input with channel dimension of 1\n";
        Dimension(X);
        std::exit(1);
    }

    const int batch = X->dim[0];
    const int rows = X->dim[2];
    const int cols = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("MatrixSinoSuodalPosEncoding", batch, 1, rows, cols, 1);
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1) / tpb;
    node->inputs = {X};
    node->forward = [=]()
    {
        if(!start_idx) MatPEncoding<<<bpg,tpb>>>(X->output, node->output,batch,rows,cols, node->total, 1);
        else MatPEncoding<<<bpg,tpb>>>(X->output, node->output,batch,rows,cols, node->total, *start_idx);
        //CheckError("Runtime Matrix SinoSuodal Positional Encoding forward");
    };

    node->backward = [=]()
    {
        Accumulate<<<bpg,tpb>>>(node->grad, X->grad, node->total);
        //CheckError("Runtime Matrix SinoSuodal Positional Encoding backward");
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
        
}

graph GraphOperations::Broadcast_Add(const graph& A, const graph& B)
{
    if(A->dim[0] != B->dim[0] || A->dim[1] != B->dim[1])
    {
        std::cout << "Batch or Channel mismatch in broadcast add \n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    const int batch = A->dim[0];
    const int channels = A->dim[1];
    const int a = A->dim[2];
    const int b = A->dim[3];
    const int c = B->dim[2];
    const int d = B->dim[3];

    if(a % c != 0 || b % d != 0)
    {
        std::cout << "Spatial dimensions not divisible in broadcast add \n";
        std::cout << "A spatial: (" << a << ", " << b << "), B spatial: (" << c << ", " << d << ")\n";
        std::cout << "Requires: A_height % B_height == 0 and A_width % B_width == 0\n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    auto node = std::make_shared<NodeBackProp>("Broadcast Add", batch, channels, a, b, 1);
    node->inputs = {A, B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    const int B_total = batch * channels * c * d;

    node->forward = [=]()
    {
        //isNan(A); //isNan(B);
        broadcast_add_general<<<bpg,tpb>>>(A->output, B->output, node->output, batch, channels, a, b, c, d);
        //CheckError("Broadcast Add forward");
    };

    node->backward = [=]()
    {
        Accumulate<<<bpg,tpb>>>(node->grad, A->grad, node->total);
        //CheckError("Broadcast Add backward - A grad");

        broadcast_add_backward<<<(B_total+tpb-1)/tpb, tpb>>>(node->grad, B->grad, batch, channels, a, b, c, d);
        //CheckError("Broadcast Add backward - B grad");
    };

    node->free = [=](){node->clear();};

    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    
    return node;
}

graph GraphOperations::Broadcast_Multiply(const graph& A, const graph& B)
{
    if(!same_batch_and_channel_then_broadcastable_B(A,B))
    {
        std::cout << "Batch or Channel mismatch in BroadCast Multiply \n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    const int batch = A->dim[0];
    const int channels = A->dim[1];
    const int a = A->dim[2];
    const int b = A->dim[3];
    const int c = B->dim[2];
    const int d = B->dim[3];

    if(a % c != 0 || b % d != 0)
    {
        std::cout << "Spatial dimensions not divisible in BroadCast Multiply \n";
        std::cout << "A spatial: (" << a << ", " << b << "), B spatial: (" << c << ", " << d << ")\n";
        std::cout << "Requires: A_height % B_height == 0 and A_width % B_width == 0\n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    auto node = std::make_shared<NodeBackProp>("BroadCast Multiply", batch, channels, a, b, 1);
    node->inputs = {A, B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    const int B_total = batch * channels * c * d;

    node->forward = [=]()
    {
        //isNan(A); //isNan(B);
        broadcast_mul_general<<<bpg,tpb>>>(A->output, B->output, node->output, batch, channels, a, b, c, d);
        //CheckError("BroadCast Multiply forward");
    };

    node->backward = [=]()
    {
        broadcast_mul_backward_X<<<bpg,tpb>>>(node->grad, B->output, A->grad, batch, channels, a,b,c,d);
        //CheckError("BroadCast Multiply backward - A grad");

        broadcast_mul_backward_B<<<(B_total+tpb-1)/tpb, tpb>>>(node->grad, A->output, B->grad, batch, channels, a,b,c,d);
        //CheckError("BroadCast Multiply backward - B grad");
    };

    node->free = [=](){node->clear();};

    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    
    return node;
}

graph GraphOperations::Broadcast_Divide(const graph& A, const graph& B)
{
    if(!same_batch_and_channel_then_broadcastable_B(A,B))
    {
        std::cout << "Batch or Channel mismatch in BroadCast Divide \n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    const int batch = A->dim[0];
    const int channels = A->dim[1];
    const int a = A->dim[2];
    const int b = A->dim[3];
    const int c = B->dim[2];
    const int d = B->dim[3];

    if(a % c != 0 || b % d != 0)
    {
        std::cout << "Spatial dimensions not divisible in BroadCast Divide \n";
        std::cout << "A spatial: (" << a << ", " << b << "), B spatial: (" << c << ", " << d << ")\n";
        std::cout << "Requires: A_height % B_height == 0 and A_width % B_width == 0\n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    auto node = std::make_shared<NodeBackProp>("BroadCast Divide", batch, channels, a, b, 1);
    node->inputs = {A, B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    const int B_total = batch * channels * c * d;
    node->forward = [=]()
    {
        //isNan(A); //isNan(B);
        broadcast_div_general<<<bpg,tpb>>>(A->output, B->output, node->output, batch, channels, a, b, c, d);
        //CheckError("BroadCast Multiply forward");
    };

    node->backward = [=]()
    {
        broadcast_div_backward_X<<<bpg,tpb>>>(node->grad, B->output, A->grad, batch, channels, a,b,c,d);
        //CheckError("BroadCast Multiply backward - A grad");

        broadcast_div_backward_B<<<(B_total+tpb-1)/tpb, tpb>>>(node->grad, A->output, B->output, B->grad, batch, channels, a,b,c,d);
        //CheckError("BroadCast Multiply backward - B grad");
    };

    node->free = [=](){node->clear();};

    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    
    return node;
}

graph GraphOperations::Broadcast_Divide_Left(const graph& A, const graph& B)
{
    if(!same_batch_and_channel_then_broadcastable_B(B, A))
    {
        std::cout << "Batch or Channel mismatch in BroadCast Divide Left \n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    const int batch = B->dim[0];
    const int channels = B->dim[1];
    const int a = B->dim[2];
    const int b = B->dim[3];
    const int c = A->dim[2];
    const int d = A->dim[3];

    if(a % c != 0 || b % d != 0)
    {
        std::cout << "Spatial dimensions not divisible in BroadCast Divide Left \n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    auto node = std::make_shared<NodeBackProp>("BroadCast Divide Left", batch, channels, a, b, 1);
    node->inputs = {A, B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1)/tpb;
    const unsigned long long A_total = (unsigned long long)batch * channels * c * d;
    node->forward = [=]()
    {
        broadcast_div_left_general<<<bpg,tpb>>>(A->output, B->output, node->output, batch, channels, a, b, c, d);
    };

    node->backward = [=]()
    {
        broadcast_div_left_backward_den<<<bpg,tpb>>>(node->grad, A->output, B->output, B->grad, batch, channels, a, b, c, d);
        broadcast_div_left_backward_num<<<(A_total+tpb-1)/tpb, tpb>>>(node->grad, B->output, A->grad, batch, channels, a, b, c, d);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}


graph GraphOperations::Bias_Add(const graph& A, const graph& B)
    {
        if(B->dim[0] != 1 || B->dim[1] != 1 || B->dim[2] != 1 || A->dim[3] != B->dim[3])
        {
            std::cout << "Dimension mismatch in Bias_Add.. Bias must be a 1D vector matching at dim[3] \n";
            Dimension(A);
            Dimension(B);
            std::exit(1);
        }

        const int batch = A->dim[0];
        const int channels = A->dim[1];
        const int a = A->dim[2];
        const int b = A->dim[3];

        auto node = std::make_shared<NodeBackProp>("Bias Add", batch, channels, a, b, 1);
        node->inputs = {A,B};
        GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
        const unsigned long long tpb = THREADSPERBLOCK;
        const unsigned long long bpg = (node->total+tpb-1)/tpb;
        const unsigned long long row_bpg = ((unsigned long long)batch * channels * a + tpb - 1) / tpb;

        node->forward = [=]()
        {
            //isNan(A); //isNan(B);
            Write<<<bpg,tpb>>>(A->output, node->output, node->total);
            BCumAdd<<<row_bpg,tpb>>>(node->output, B->output,batch,channels,a,b);
            //CheckError("Bias_Add forward");
        };

        node->backward = [=]()
        {
            Accumulate<<<bpg,tpb>>>(node->grad, A->grad, node->total);
            //CheckError("Add backward - A grad");

            BCompress<<<b, tpb>>>(node->grad, B->grad, batch, channels, a, b);
            //CheckError("Add backward - B grad");
        };

        node->free = [=](){node->clear();};
        node->zero_grad = [=](const bool also_params){Zerograd(node);};

        
        return node;
    }

graph GraphOperations::Broadcast_Channel(const graph& A, const graph& B)
{
    if(A->dim[0] != B->dim[0] || A->dim[1] != B->dim[3] || B->dim[1] != 1 || B->dim[2] != 1)
    {
        std::cout << "Channel mismatch in broadcast channel \n";
        std::cout << "Expected B shape: [B, 1, 1, channels], got ["<<B->dim[0]<<", "<<B->dim[1]<<", "<<B->dim[2]<<", "<<B->dim[3]<<"]\n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }
    
    const int batch = A->dim[0];
    const int channels = A->dim[1];
    const int a = A->dim[2];
    const int b = A->dim[3];

    auto node = std::make_shared<NodeBackProp>("Broadcast Channel", batch, channels, a, b, 1);
    node->inputs = {A, B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    dim3 grid(channels, batch);

    node->forward = [=]()
    {
        //isNan(A); //isNan(B);
        broadcast_channel_add<<<bpg,tpb>>>(A->output, B->output, node->output, batch, channels, a, b);
        //CheckError("BroadCast Channel forward");
    };

    node->backward = [=]()
    {
        Accumulate<<<bpg,tpb>>>(node->grad, A->grad, node->total);
        //CheckError("BroadCast Channel backward - A grad");

        batch_channel_squeeze<<<grid,tpb>>>(node->grad, B->grad, batch, channels, a, b);
        //CheckError("BroadCast Channel backward - B grad");
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::ExpM(const graph& X, const float threshold)
{
    if(X->dim[2] != X->dim[3])
    {
        std::cout << "Exponentiate Matrix can only be applied to square matrices, input" << X->op_name << " is not a square \n";
        Dimension(X);
        std::exit(1); 
    }

    const int batch = X->dim[0];
    const int channels = X->dim[1];
    const int a = X->dim[2];
    auto node = std::make_shared<NodeBackProp>("Exponentiate", batch, channels, a, a, 1);
    auto buff = std::make_shared<NodeBackProp>("ExpM Buffer ", batch, channels, a, a, 1);

    auto gnode = std::make_shared<NodeBackProp>("Freschet grad", batch, channels, 2*a, 2*a, 1);
    auto gbuff = std::make_shared<NodeBackProp>("Freschet buff ",batch, channels, 2*a, 2*a, 1);

    node->inputs = {X};
    double* scale;
    double  scalar;
    int s, thresh_loop; float val;
    SafeCudaMalloc("Scale", scale, 1);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    const int nbpg =(gnode->total+tpb-1)/tpb;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((a+BLOCK_SIZE-1)/BLOCK_SIZE,(a+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels); 
    dim3 ggrid((2*a+BLOCK_SIZE-1)/BLOCK_SIZE,(2*a+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels); 
    
    node->forward = [=]() mutable
    {   
        //isNan(X);
        cudaMemset(scale, 0, sizeof(double));
        SumSquared<<<bpg,tpb>>>(scale, X->output, X->total);
        cudaMemcpy(&scalar, scale, sizeof(double), cudaMemcpyDeviceToHost);
        s = (int)std::max(0.0, ceil(log2(sqrt(std::max(scalar, 1e-30)))));
        val = .5f;
        thresh_loop = 2;
        while(val > threshold)
        {
            val /= (float)(thresh_loop);
            thresh_loop += 1;
        }
        scalar = std::ldexp(1.0, -s);
        identityKernel<<<bpg,tpb>>>(node->output, batch, channels, a); // I
        Scale_Write<<<bpg,tpb>>>(X->output, buff->output, node->total, (float)scalar); // X / 2^s
        Accumulate<<<bpg,tpb>>>(buff->output, node->output, node->total); // 1 + X / 2^s
        for(int i = 2; i <= thresh_loop; i++)
        {
            // buff->grad = (X/2^s) * buff->output = (X/2^s)^i
            bcmm<<<grid,block>>>(X->output, buff->output, buff->grad, batch, channels, a, a, a, 0, 3, 3, 3, (float)scalar);

            // result += (X/2^s)^i / i!
            Accumulate<<<bpg,tpb>>>(buff->grad, node->output, node->total, (float)(1.0/std::tgamma(i+1)));

            // buff = (X/2^s)^i  for next iteration
            Write<<<bpg,tpb>>>(buff->grad, buff->output, node->total);
        }

        for(int i = 0; i < s; i++)  // result = result ^(2^s)
        {
            bcmm<<<grid,block>>>(node->output, node->output, buff->output, batch, channels, a, a, a);
            Write<<<bpg,tpb>>>(buff->output, node->output, node->total);
        }
    
    };

    node->backward = [=]() mutable
    {
        /*
        Replacements
        X->output = gnode->output;
        node->output = gnode->grad;
        buff->output = gbuff->output;
        gbuff->grad  = gbuff->grad;
        */
                                        //A_00 & A_03 = X^T, A_01 = node->grad, A_02 = 0.0f;
        frechet_preparation<<<nbpg, tpb>>>(X->output, node->grad, gnode->output, batch, channels, a);
        cudaMemset(scale, 0, sizeof(double));
        SumSquared<<<nbpg,tpb>>>(scale, gnode->output, gnode->total);
        cudaMemcpy(&scalar, scale, sizeof(double), cudaMemcpyDeviceToHost);
        s = (int)std::max(0.0, ceil(log2(sqrt(std::max(scalar, 1e-30)))));
        val = .5f;
        thresh_loop = 2;
        while(val > threshold) {val /= (float)(thresh_loop); thresh_loop += 1;}
        scalar = std::ldexp(1.0, -s);

        identityKernel<<<nbpg,tpb>>>(gnode->grad, batch, channels, 2*a); // I
        Scale_Write<<<nbpg,tpb>>>(gnode->output, gbuff->output, gnode->total, (float)scalar); // X / 2^s
        Accumulate<<<nbpg,tpb>>>(gbuff->output, gnode->grad,    gnode->total); // 1 + X / 2^s
        for(int i = 2; i <= thresh_loop; i++)
        {
            // buff->grad = (X/2^s) * buff->output = (X/2^s)^i
            bcmm<<<ggrid,block>>>(gnode->output, gbuff->output, gbuff->grad, batch, channels, 2*a, 2*a, 2*a, 0, 3, 3, 3, (float)scalar);

            // result += (X/2^s)^i / i!
            Accumulate<<<nbpg,tpb>>>(gbuff->grad, gnode->grad, gnode->total, (float)(1.0/std::tgamma(i+1)));

            // buff = (X/2^s)^i  for next iteration
            Write<<<nbpg,tpb>>>(gbuff->grad, gbuff->output, gnode->total);
        }

        for(int i = 0; i < s; i++)  // result = result ^(2^s)
        {
            bcmm<<<ggrid,block>>>(gnode->grad,  gnode->grad, gbuff->output, batch, channels, 2*a, 2*a, 2*a);
            Write<<<nbpg,  tpb>>>(gbuff->output,gnode->grad, gnode->total);
        }
        
        collect_frechet<<<bpg,tpb>>>(gnode->grad, X->grad, batch, channels, a); // Accumulation of top right of gnode->grad to X->grad;
    };
    
    node->free = [=](){cudaFree(scale); node->clear(); buff->clear(); gnode->clear(); gbuff->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};        
    return node;
}

graph GraphOperations::Exp(const graph& X)
{
    const int batch = X->dim[0];
    const int channels = X->dim[1];
    const int a = X->dim[2];
    const int b = X->dim[3];

    auto node = std::make_shared<NodeBackProp>("Exponentiate", batch, channels, a, b, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;

    node->forward = [=]()
    {
        //isNan(X);
        exponentiate<<<bpg,tpb>>>(X->output,nullptr,node->output, node->total);
        //CheckError("Exp forward");
    };

    node->backward = [=]()
    {
        mulKernel<<<bpg,tpb>>>(node->output, node->grad, X->grad, node->total,true);
        //CheckError("Exp Backward");
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};

        
    return node;
}

graph GraphOperations::Log(const graph& X)
{
    const int batch = X->dim[0];
    const int channels = X->dim[1];
    const int a = X->dim[2];
    const int b = X->dim[3];

    auto node = std::make_shared<NodeBackProp>("Logarithm", batch, channels, a, b, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;

    node->forward = [=]()
    {
        //isNan(X);
        natural_logarithm<<<bpg,tpb>>>(X->output,nullptr,node->output, node->total);
        //CheckError("Exp forward");
    };

    node->backward = [=]()
    {
        natural_logarithm<<<bpg,tpb>>>(X->output,node->grad, X->grad, node->total,1);
        //CheckError("Exp Backward");
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};

        
    return node;
}

graph GraphOperations::Add(const graph& A, const graph& B, const bool last)
    {
        if(!same_dim(A,B))
        {
            std::cout << "Dimension mismatch in Add \n";
            Dimension(A);
            Dimension(B);
            std::exit(1);
        }

        const int batch = A->dim[0];
        const int channels = A->dim[1];
        const int a = A->dim[2];
        const int b = A->dim[3];

        auto node = std::make_shared<NodeBackProp>("Add", batch, channels, a, b, 1);
        node->inputs = {A,B};
        GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;

        node->forward = [=]()
        {
            //isNan(A); //isNan(B);
            ScaleAdd<<<bpg,tpb>>>(A->output, B->output, node->output, 1.0, node->total);
            //CheckError("Add forward");
            if(last) cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
        };

        node->backward = [=]()
        {
            if(last) fillKernel<<<bpg,tpb>>>(node->grad, 1.0f, node->total);
            Accumulate<<<bpg,tpb>>>(node->grad, A->grad, node->total);
            //CheckError("Add backward - A grad");

            Accumulate<<<bpg,tpb>>>(node->grad, B->grad, node->total);
            //CheckError("Add backward - B grad");
        };

        node->free = [=](){node->clear();};
        node->zero_grad = [=](const bool also_params){Zerograd(node);};     
        return node;
    }

graph GraphOperations::Subtract(const graph& A, const graph& B, const bool last)
    {
        if(A->dim[0] != B->dim[0] || A->dim[1] != B->dim[1] || A->dim[2] != B->dim[2] || A->dim[3] != B->dim[3])
        {
            std::cout << "Dimension mismatch in subtract \n";
            Dimension(A);
            Dimension(B);
            std::exit(1);
        }

        const int batch = A->dim[0];
        const int channels = A->dim[1];
        const int a = A->dim[2];
        const int b = A->dim[3];

        auto node = std::make_shared<NodeBackProp>(" Subtract", batch, channels, a, b, 1);
        node->inputs = {A,B};
        GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;

        node->forward = [=]()
        {
            ScaleAdd<<<bpg,tpb>>>(A->output, B->output, node->output, -1.f, node->total);
            if(last) cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
        };

        node->backward = [=]()
        {
            if(last) fillKernel<<<bpg,tpb>>>(node->grad, 1.0f, node->total);
            Accumulate<<<bpg,tpb>>>(node->grad, A->grad, node->total,  1.f);
            Accumulate<<<bpg,tpb>>>(node->grad, B->grad, node->total, -1.f);
        };

        node->free = [=](){node->clear();};
        node->zero_grad = [=](const bool also_params){Zerograd(node);};

        
        return node;
    }

graph GraphOperations::Multiply(const graph& A, const graph& B)
{
        if(!same_dim(A,B))
        {
            std::cout << "Dimension mismatch in Multiply  \n";
            Dimension(A);
            Dimension(B);
            std::exit(1);
        }

        const int batch = A->dim[0];
        const int channels = A->dim[1];
        const int a = A->dim[2];
        const int b = A->dim[3];

        auto node = std::make_shared<NodeBackProp>("Multiply", batch, channels, a, b, 1);
        node->inputs = {A,B};
        GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;

        node->forward = [=]()
        {
            //isNan(A); //isNan(B);
            mulKernel<<<bpg,tpb>>>(A->output, B->output, node->output, node->total);
            //CheckError("Add forward");
        };

        node->backward = [=]()
        {
            mulKernel<<<bpg,tpb>>>(node->grad, B->output, A->grad, node->total, true);
            //CheckError("Add backward - A grad");

            mulKernel<<<bpg,tpb>>>(node->grad, A->output, B->grad, node->total, true);
            //CheckError("Add backward - B grad");
        };

        node->free = [=](){node->clear();};
        
        node->zero_grad = [=](const bool also_params){Zerograd(node);};

        
        return node;
    }

graph GraphOperations::Divide(const graph& A, const graph& B)
    {
        if(!same_dim(A,B))
        {
            std::cout << "Dimension mismatch in Divide \n";
            Dimension(A);
            Dimension(B);
            std::exit(1);
        }

        const int batch = A->dim[0];
        const int channels = A->dim[1];
        const int a = A->dim[2];
        const int b = A->dim[3];

        auto node = std::make_shared<NodeBackProp>("Divide", batch, channels, a, b, 1);
        node->inputs = {A,B};
        GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;

        node->forward = [=]()
        {
            //isNan(A); //isNan(B);
            divKernel<<<bpg,tpb>>>(A->output, B->output, nullptr,node->output,0,node->total);
            //CheckError("Add forward");
        };

        node->backward = [=]()
        {
            divKernel<<<bpg,tpb>>>(node->grad, B->output, nullptr, A->grad, 1,node->total);
            //CheckError("Add backward - A grad");

            divKernel<<<bpg,tpb>>>(node->grad, B->output,A->output,B->grad, 2, node->total);
            //CheckError("Add backward - B grad");
        };

        node->free = [=](){node->clear();};  
        node->zero_grad = [=](const bool also_params){Zerograd(node);};       
        return node;
    }


graph GraphOperations::Min(const graph& A, const graph& B)
    {
        if(!same_dim(A,B))
        {
            std::cout << "Dimension mismatch in Add \n";
            Dimension(A);
            Dimension(B);
            std::exit(1);
        }

        const int batch = A->dim[0];
        const int channels = A->dim[1];
        const int a = A->dim[2];
        const int b = A->dim[3];

        auto node = std::make_shared<NodeBackProp>("Min", batch, channels, a, b, 1);
        node->inputs = {A,B};
        GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        float* mask;
        SafeCudaMalloc("MasK", mask, node->total);
        node->forward = [=]()
        {
            //isNan(A); //isNan(B);
            minKernel<<<bpg,tpb>>>(A->output, B->output,mask,nullptr, nullptr,node->output, node->total);
            //CheckError("Min forward");
        };

        node->backward = [=]()
        {
            minKernel<<<bpg,tpb>>>(A->output, B->output,mask, A->grad, B->grad, node->grad, node->total,1);
            //CheckError("Add forward");
        };

        node->free = [=]()
        {
            cudaFree(mask);
            node->clear();
        };
        node->zero_grad = [=](const bool also_params){Zerograd(node);};

        
        return node;
}

graph GraphOperations::Max(const graph& A, const graph& B)
    {
        if(!same_dim(A,B))
        {
            std::cout << "Dimension mismatch in Add \n";
            Dimension(A);
            Dimension(B);
            std::exit(1);
        }

        const int batch = A->dim[0];
        const int channels = A->dim[1];
        const int a = A->dim[2];
        const int b = A->dim[3];

        auto node = std::make_shared<NodeBackProp>("Max", batch, channels, a, b, 1);
        node->inputs = {A,B};
        GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total+tpb-1)/tpb;
        float* mask;
        SafeCudaMalloc("MasK", mask, node->total);
        node->forward = [=]()
        {
            //isNan(A); //isNan(B);
            maxKernel<<<bpg,tpb>>>(A->output, B->output,mask,nullptr, nullptr,node->output, node->total);
            //CheckError("Min forward");
        };

        node->backward = [=]()
        {
            maxKernel<<<bpg,tpb>>>(A->output, B->output,mask, A->grad, B->grad, node->grad, node->total,1);
            //CheckError("Add forward");
        };

        node->free = [=]()
        {
            cudaFree(mask);
            node->clear();
        };
        node->zero_grad = [=](const bool also_params){Zerograd(node);};

        
        return node;
}

graph GraphOperations::ArgMax(const graph& X, const int increment)
{
    const int batch = X->dim[0];
    const int channels = X->dim[1];
    const int a = X->dim[2];
    const int b = X->dim[3];
    auto node = GraphOperations::Make("Max", {batch, channels, a, 1});
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    node->forward = [=](){argmaxKernel<<<bpg,tpb>>>(X->output, node->output, b, node->total, increment);};
    return node;
}

graph GraphOperations::Transpose(const graph& X)
{
    const int batch = X->dim[0];
    const int channels = X->dim[1];
    const int a = X->dim[2];
    const int b = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Transposed" + X->op_name, batch, channels, b, a, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    node->forward = [=]()
    {
        //isNan(X);
        transpose<<<bpg,tpb>>>(X->output, node->output, batch, channels, a, b);
        //CheckError("GO Transpose");
    };

    node->backward = [=]()
    {
        transpose<<<bpg,tpb>>>(node->grad,X->grad,batch, channels,b,a,1);
        //CheckError("GO Transpose Grad");
    };
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
    }

graph GraphOperations::NthRow(const graph& X, const int row) // 1 based indexing
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d= X->dim[3];
    auto node = std::make_shared<NodeBackProp>(X->op_name + " of row: " + std::to_string(row), a,b,1,d, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    node->forward = [=](){nth_row_kernel<<<bpg,tpb>>>(X->output, node->output, row, a,b,c,d,false);};
    node->backward = [=](){nth_row_kernel<<<bpg,tpb>>>(node->grad, X->grad, row, a,b,c,d, true);};
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::MeanSquaredError(const graph& prediction, const graph& target, const bool last)
{   
    bool val = true;
    for(int i = 0; i < 4; ++i) {if (prediction->dim[i] != target->dim[i]) {val = false;}}
    if(val == false)
    {
        std::cout << "Dimension mismatch \n MSE dimensions are: \n";
        Dimension(prediction);
        Dimension(target);
        std::exit(1);
    }
        
    const int batch = target->dim[0];
    auto node = std::make_shared<NodeBackProp>("MSE",1,1,1,1,1);
    node->inputs = {prediction, target};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (prediction->total+tpb-1) / tpb;
    
    node->forward = [=]()
    {   
        WriteValueAt(node,0.0f,0);
        if(calculate_loss || !last)
        {
            //isNan(prediction); //isNan(target);
            scalar_mse_kernel<<<bpg, tpb>>>(prediction->output, target->output, node->output, prediction->total);
            //isNan(node);

            if(last)
            {
                CheckError("Scalar MSE in MSE forward");
                cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
            } 
        }  
    };
    
    
    node->backward = [=]()
    {   
        deriv_mse_kernel<<<bpg,tpb>>>(prediction->output, target->output, node->grad, prediction->grad, target->total, last, false);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::Entropy(const graph& X, const bool last)
{
    const int batch = X->dim[0];
    const int channels = X->dim[1];
    const int a = X->dim[2];
    const int b = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Entropy " + X->op_name,batch,channels,a,b,1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (X->total+tpb-1)/tpb;

    node->forward = [=]()
    {
        e_kernel<<<bpg,tpb>>>(X->output,nullptr,node->output,X->total,last,false);
        //CheckError("Entropy forward");
    };

    node->backward = [=]()
    {
        e_kernel<<<bpg,tpb>>>(X->output, node->grad, X->grad, X->total, last, true); // gradient flows to X, not the entropy output
        //CheckError("Entropy Backward");
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::MeanSquaredError(const graph& prediction, const float* target, const float* target_idx, const bool last)
{   
    if(prediction->dim[1] != 1 or prediction->dim[2] != 1)
    {
        std::cout << "Function defined to work for [B x 1 x 1 x W] \n";
        Dimension(prediction);
        std::exit(1);
    }
    const int batch = prediction->dim[0];
    const int width = prediction->dim[3];
    auto node = std::make_shared<NodeBackProp>("MSE",1,1,1,1,1);
    node->inputs = {prediction};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int bpg = (batch + THREADSPERBLOCK - 1 )/ THREADSPERBLOCK;
    constexpr int tpb = THREADSPERBLOCK;
    
    node->forward = [=]()
    {   
        fillKernel<<<1,1>>>(node->output,0.0f, 1);
        idx_mse_kernel<<<bpg,tpb>>>(prediction->output, target, target_idx, node->output, batch,width);
        if(last) cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
    };   
    
    node->backward = [=]()
    {   
        idx_mse_backward<<<bpg,tpb>>>(prediction->output, target, target_idx, node->grad, prediction->grad, batch,width,last,false);
    };
    
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::HuberLoss(const graph& prediction, const float* target, const float* target_idx, const float delta, const bool last)
{
    if(prediction->dim[1] != 1 or prediction->dim[2] != 1)
    {
        std::cout << "Function defined to work for [B x 1 x 1 x W] \n";
        Dimension(prediction);
        std::exit(1);
    }
    const int batch = prediction->dim[0];
    const int width = prediction->dim[3];
    auto node = std::make_shared<NodeBackProp>("Huber",1,1,1,1,1);
    node->inputs = {prediction};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int bpg = (batch + THREADSPERBLOCK - 1 )/ THREADSPERBLOCK;
    constexpr int tpb = THREADSPERBLOCK;

    node->forward = [=]()
    {
        fillKernel<<<1,1>>>(node->output,0.0f, 1);
        idx_huber_kernel<<<bpg,tpb>>>(prediction->output, target, target_idx, node->output, batch, width, delta);
        if(last) cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
    };

    node->backward = [=]()
    {
        idx_huber_backward<<<bpg,tpb>>>(prediction->output, target, target_idx, node->grad, prediction->grad, batch, width, delta, last);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::MeanAbsoluteError(const graph& prediction, const graph& target, const bool last)
{   
    if(!same_dim(prediction,target))
    {
        std::cout << "Dimension mismatch \n MAE dimensions are: \n";
        Dimension(prediction);
        Dimension(target);
        std::exit(1);
    }
        
    const int batch = target->dim[0];
    auto node = std::make_shared<NodeBackProp>("MAE",1,1,1,1,1);
    node->inputs = {prediction, target};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (prediction->total+tpb-1) / tpb;
    
    node->forward = [=]()
    {   
        WriteValueAt(node,0.0f,0);
        if(calculate_loss || !last)
        {
            //isNan(prediction); //isNan(target);
           
            
            scalar_mae_kernel<<<bpg, tpb>>>(prediction->output, target->output, node->output, prediction->total);
            //isNan(node);

            if(last)
            {
                CheckError("Scalar MAE in MAE forward");
                cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
            } 
        }    
    };
    
    
    node->backward = [=]()
    {   
        deriv_mae_kernel<<<bpg,tpb>>>(prediction->output, target->output, node->grad, prediction->grad, target->total, last, false);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::MaskCrossEntropy(const graph& prediction, const graph&mask, const graph& target, const bool last, const graph& norm)
{   
        if(!same_dim(prediction, target))
        {
            std::cout << "Dimension mismatch \n CrossEntropy dimensions are: \n";
            Dimension(prediction);
            Dimension(target);
            std::exit(1);
        }
        
        const int batch = target->dim[0];
        const int channels = target->dim[1];
        const int c = target->dim[2];
        const int d = target->dim[3];
        if(norm && norm->total != batch)
        {
            std::cout << "MaskCrossEntropy: norm must hold one divisor per batch item\n";
            Dimension(norm);
            std::exit(1);
        }
        auto node = std::make_shared<NodeBackProp>("Cross Entropy Loss",1,1,1,1,1);
        node->inputs = {prediction, mask, target};
        if(norm) node->inputs.push_back(norm);
        GB += (double)(node->total + batch) * sizeof(float) / (1ULL << 30);
        const unsigned long long tpb = THREADSPERBLOCK;
        const unsigned long long bpg = (prediction->total+tpb-1)/tpb;
        float* scale;
        SafeCudaMalloc("Scale", scale, batch);
        node->forward = [=]()
        {   
            if(norm) Write<<<(batch+tpb-1)/tpb, tpb>>>(norm->output, scale, batch);
            else     LayerMean<<<batch, tpb>>>(mask->output, scale, batch, channels, c, 1, false);
            WriteValueAt(node,0.0f,0);
            if(calculate_loss || !last)
            {
                
                scalar_mce_kernel<<<(prediction->total+tpb-1)/tpb, tpb>>>(prediction->output,  target->output, mask->output, scale, node->output, c, d, prediction->total);
                ScaleValue(node->output, batch, node->total, 1);
                if(last) cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
                else loss = 100.0f;
            }
           
        };

        node->backward = [=]()
        {   
            deriv_mce_kernel<<<bpg,tpb>>>(prediction->output, target->output, node->grad, mask->output, scale,prediction->grad,c,d,target->total,last,false, 1.0f / (float)batch);
            CheckError("derivative of CE in CE backward");
        };

        node->free = [=](){node->clear(); cudaFree(scale);};
        node->zero_grad = [=](const bool also_params){Zerograd(node);};
        return node;
    }

graph GraphOperations::CrossEntropy(const graph& prediction, const graph& target, const bool last) // Making Changes.. Note incase other code bases have issues
{   
        if(!same_dim(prediction, target))
        {
            std::cout << "Dimension mismatch \n CrossEntropy dimensions are: \n";
            Dimension(prediction);
            Dimension(target);
            std::exit(1);
        }
        
        const int batch = target->dim[0];
        const int channels = target->dim[1];
        const int c = target->dim[2];
        const int d = target->dim[3];
        auto node = std::make_shared<NodeBackProp>("Cross Entropy Loss",1,1,1,1,1);
        node->inputs = {prediction, target};
        GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
        const unsigned long long tpb = THREADSPERBLOCK;
        const unsigned long long bpg = (prediction->total+tpb-1)/tpb;

        node->forward = [=]()
        {   
            WriteValueAt(node,0.0f,0); 
            if(calculate_loss || !last)
            {
            scalar_ce_kernel<<<(prediction->total+tpb-1)/tpb, tpb>>>(prediction->output, target->output, node->output, prediction->total);
            ScaleValue(node->output, (float)prediction->dim[3], node->total);
            if(last) cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
            else loss = 100.0f;
            }
           
        };

        node->backward = [=]()
        {   
            deriv_ce_kernel<<<bpg,tpb>>>(prediction->output,target->output,node->grad,prediction->grad,target->total,last,false, (float)prediction->dim[3]);
        };

        node->free = [=](){node->clear();};
        node->zero_grad = [=](const bool also_params){Zerograd(node);};
        return node;
    }

graph GraphOperations::BinaryCrossEntropy(const graph& prediction, const graph& target, const bool last)
{   
    if(!same_dim(prediction, target))
    {
        std::cout << "Dimension mismatch \n BinaryCrossEntropy dimensions are: \n";
        Dimension(prediction);
        Dimension(target);
        std::exit(1);
    }

    auto node = std::make_shared<NodeBackProp>("Binary Cross Entropy Loss",1,1,1,1,1);
    node->inputs = {prediction, target};
    GB += (double)(node->total + target->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (prediction->total+tpb-1)/tpb;

    node->forward = [=]()
    {   
        WriteValueAt(node,0.0f,0);
        if(calculate_loss || !last)
        {
            scalar_bce_kernel<<<bpg, tpb>>>(prediction->output, target->output, node->output, prediction->total);
            if(last) cudaMemcpy(&loss, node->output, sizeof(float), cudaMemcpyDeviceToHost);
        }
    };

    node->backward = [=]()
    {   
        deriv_bce_kernel<<<bpg,tpb>>>(prediction->output,target->output,node->grad,prediction->grad,target->total,last,false);
        CheckError("derivative of BCE in BCE backward");
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::SoftMaxCrossEntropy(const graph& prediction, const graph& target, const bool last)
{   
        if(!same_dim(prediction, target))
        {
            std::cout << "Dimension mismatch \n CrossEntropy dimensions are: \n";
            Dimension(prediction);
            Dimension(target);
            std::exit(1);
        }
        
        const int batch = target->dim[0];
        const int channels = target->dim[1];
        const int c = target->dim[2];
        const int d = target->dim[3];
        auto node = std::make_shared<NodeBackProp>("SoftMaxCrossEntropy Loss",1,1,1,1,1);
        node->inputs = {prediction, target};
        float* softmax_arr, *maxArr, *softmax;
        SafeCudaMalloc("Softmax array", softmax_arr, batch*channels*c);
        SafeCudaMalloc("Max array", maxArr, batch*channels*c);
        SafeCudaMalloc("SoftMax", softmax, prediction->total); // holds softmax(prediction), not the scalar loss
        GB += (double)(target->total + 1) * sizeof(float) / (1ULL << 30);
        const int tpb = THREADSPERBLOCK;
        const int bpg = (prediction->total+tpb-1) / tpb;
        
        node->forward = [=]()
        {   
            CheckTargetSum(target);
            WriteValueAt(node,0.0f,0);
            SoftMax(prediction->output, softmax_arr, softmax, maxArr, batch,channels,c,d,0);
            if(calculate_loss || !last)
            {
                scalar_sce_kernel<<<bpg,tpb>>>(prediction->output, maxArr, softmax_arr, target->output, node->output, d, prediction->total);
                ScaleValue(node->output, (float)d, node->total);
                if(last) cudaMemcpy(&loss,node->output,sizeof(float),cudaMemcpyDeviceToHost);
            }
            
        };

        node->backward = [=]()
        {   
            const float inv_norm = 1.0f / (float)((unsigned long long)batch * channels * c);
            softmax_ce_backward_kernel<<<bpg,tpb>>>(softmax, target->output, node->grad, prediction->grad, inv_norm, target->total, last);
        };

        node->free = [=]()
        {
            node->clear();
            cudaFree(softmax);
            cudaFree(softmax_arr);
            cudaFree(maxArr);
        };
        
        node->zero_grad = [=](const bool also_params){Zerograd(node);};

        return node;
    }

graph GraphOperations::NCE(const graph& X, const int num_pos, const int num_neg) // []
{
    const int b = X->dim[0],  w = X->dim[3];

    if(X->dim[1] != 1 || X->dim[2] != 1)
    {
        std::cout << "Function only works on shape [B x 1 x 1 x K] \n ";
        Dimension(X);
        std::exit(1);
    }

    if(1 + num_pos + num_neg != w)
    {
        printf("Layout issue in the last dimension... Expected 1 + num_pos: %i + num_neg: %i = %i | Last dim: %i",
        num_pos, num_neg, 1+num_pos+num_neg, w);
        std::exit(1);
    }
    
    auto node = std::make_shared<NodeBackProp>("NCE", b, 1, 1, num_pos, 1);
    node->inputs = {X};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpgf = (node->total+tpb-1)/tpb;
    const int bpgb = (b*w +tpb-1)/tpb;

    node->forward = [=]()
    {
        //isNan(X);
        nceKernel<<<bpgf,tpb>>>(X->output, node->output, num_pos, num_neg, b);
        //CheckError("NCE Forward");
    };

    node->backward = [=]()
    {
        nceDerivKernel<<<bpgb,tpb>>>(X->output, node->grad, X->grad, num_pos, num_neg, b);
        //CheckError("NCE Backward");
    };
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
    }

graph GraphOperations::CSInfoNCE(const graph& prediction, const int num_pos, const int num_neg, const float temperature, const bool last) 
{        
 /**
 * @brief Cosine Information Noise Contrastive Estimation:
 *
 * @details
 * The function Loss assumes the following layout of prediction
 * [B x (1 + P + N) x D], The first row is the positive anchor, The next P rows are the  positive anchors and the last
 * N rows are the negative anchors with information dimension D
 * 
 * Provide the following information to the Loss function
 * @param: Predicted [B x (1 + P + N) x D datapoints]. Assume K = (1 + P + N)
 * @param: The number of positive anchors
 * @param: The number of negative anchors
 * @param: Temperature scalar value
 * @param: Boolean to determine if This is the last layer of the network for node->grad initialization rather than accumulation;
 */
    if(temperature <= 0.0f || prediction->dim[3] <= 0)
    {
        std::cerr << "CSInfoNCE: temperature and embedding width must be positive\n";
        std::exit(1);
    }
    auto z_norm  = RMSNorm(prediction, 0);                            // [B x K x W]
    auto z_first = NthRow(z_norm, 1);                                // [B x 1 x K]
    auto similarity = Scale(BMMABT(z_first, z_norm), 1.0f / (temperature * (float)prediction->dim[3]));   // [B X 1 X K]
    auto infonce = NCE(similarity, num_pos, num_neg);
    auto out = BATCHMEAN(infonce);
    if (last) return Scale(out, 1.0f, true);
    return out;
}

graph GraphOperations::ContrastLearningTarget(const int batch) // Output matrix: [[1,1,-1],[1,1,-1],[-1,-1,1]]
{   
    auto node = std::make_shared<NodeBackProp>("Contrastive Learning Target", batch,1,3,3,1);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total + tpb-1) / tpb;
    cl_target<<<bpg,tpb>>>(node->output, batch, node->total); 
    CheckError("Initializing Target");
    node->forward = [=](){return;};
    node->backward = [=](){return;};
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::BMM(const graph& A, const graph& B)     // m x n * n x p = m x p
{
    if(A->dim[3] != B->dim[2])
    {
        std::cout << "Dimension mismatch in BMM \n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }
    
    const bool batch_compatible = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
    const bool channel_compatible = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
    if (!(batch_compatible && channel_compatible))
    {
        std::cout << "Batch and Channel mismatch in BMM...\n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }
    const int A_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
    const int B_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
    const int C_case = A_case | B_case; 


    const int batch = std::max(A->dim[0], B->dim[0]), channels = std::max(A->dim[1], B->dim[1]), m = A->dim[2], n = A->dim[3], p = B->dim[3];
    if((long long)batch * channels > 65535){printf("BMM: batch*channels exceeds gridDim.z limit (65535)\n"); std::exit(1);}
    auto node = std::make_shared<NodeBackProp>("BMM", batch, channels, m, p, 1);
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((p+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);
    dim3 grid_dA((n+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);   
    dim3 grid_dB((p+BLOCK_SIZE-1)/BLOCK_SIZE,(n+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);
    node->forward = [=]()
    {   
        //isNan(A); //isNan(B);
        bcmm<<<grid, block>>>(A->output, B->output, node->output,   batch, channels, m, n, p, 0, A_case, B_case, C_case); //Assignment
        //CheckError("BMM... A * B in GraphOperations BMM forward");
    };

    node->backward = [=]()
    {
        bcmmABT<<<grid_dA, block>>>(node->grad, B->output, A->grad, batch, channels, m, p, n, 1, C_case, B_case, A_case); // ∂A = ∂Z * B^T
        //CheckError("BMM.. ∂A = ∂Z * B^T in GraphOperations BMM backward");

        bcmmATB<<<grid_dB, block>>>(A->output, node->grad, B->grad,batch, channels,  n, m, p, 1, A_case, C_case, B_case); // ∂B = A^T * ∂Z            
        //CheckError("MatMul... X^T*∂Z in GraphOperations BMM backward");
    };
        
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::BMMABT(const graph& A, const graph& B)  // m x n * p x n = m x p
{
    if(A->dim[3] != B->dim[3])
    {
        std::cout << "Dimension mismatch in BMMABT \n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    const bool batch_compatible = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
    const bool channel_compatible = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
    if (!(batch_compatible && channel_compatible))
    {
        std::cout << "Batch and Channel mismatch in BMMABT...\n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    const int A_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
    const int B_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
    const int C_case = A_case | B_case; 


    const int batch = std::max(A->dim[0], B->dim[0]), channels = std::max(A->dim[1], B->dim[1]), m = A->dim[2], n = A->dim[3], p = B->dim[2];
    if((long long)batch * channels > 65535){printf("BMM: batch*channels exceeds gridDim.z limit (65535)\n"); std::exit(1);}
    auto node = std::make_shared<NodeBackProp>("BMMABT", batch, channels, m, p, 1);
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((p+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);
    dim3 grid_dA((n+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);   
    dim3 grid_dB((n+BLOCK_SIZE-1)/BLOCK_SIZE,(p+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);
    node->forward = [=]()
    {   
        //isNan(A); //isNan(B);
        bcmmABT<<<grid, block>>>(A->output, B->output, node->output, batch,channels,m,n,p,0, A_case, B_case, C_case); //Assignment
        //CheckError("BMMABT... A * B in GraphOperations BMMABT forward");
    };

    node->backward = [=]()
    {
        bcmm<<<grid_dA, block>>>(node->grad,B->output,A->grad,batch,channels,m,p,n,1,C_case,B_case,A_case); // ∂A = ∂Z * B^T
        //CheckError("BMMABT.. ∂A = ∂Z * B^T in GraphOperations BMMABT backward");

        bcmmATB<<<grid_dB, block>>>(node->grad, A->output,B->grad,batch,channels,p,m,n,1,C_case,A_case,B_case); // ∂B = ∂Z^T A            
        //CheckError("BMMABT... X^T*∂Z in GraphOperations BMMABT backward");
    };
        
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::BMMATB(const graph& A, const graph& B)  // n x m * n x p = m x p
{
    if(A->dim[2] != B->dim[2])
    {
        std::cout << "Dimension mismatch in BMM \n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }
    const bool batch_compatible = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
    const bool channel_compatible = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
    if (!(batch_compatible && channel_compatible))
    {
        std::cout << "Batch and Channel mismatch in BMMATB...\n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    const int A_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
    const int B_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
    const int C_case = A_case | B_case; 

    const int batch = std::max(A->dim[0], B->dim[0]), channels = std::max(A->dim[1], B->dim[1]), m = A->dim[3], n = A->dim[2], p = B->dim[3];
    if((long long)batch * channels > 65535){printf("BMM: batch*channels exceeds gridDim.z limit (65535)\n"); std::exit(1);}
    auto node = std::make_shared<NodeBackProp>("BMMATB", batch, channels, m, p, 1);
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((p+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);
    dim3 grid_dA((m+BLOCK_SIZE-1)/BLOCK_SIZE,(n+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);   
    dim3 grid_dB((p+BLOCK_SIZE-1)/BLOCK_SIZE,(n+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);
    node->forward = [=]()
    {   
        //isNan(A); //isNan(B);
        bcmmATB<<<grid, block>>>(A->output, B->output, node->output,batch,channels,m,n,p,0, A_case, B_case, C_case); //Assignment
        //CheckError("BMMATB... A * B in GraphOperations BMMATB forward");
    };

    node->backward = [=]()
    {
        bcmmABT<<<grid_dA, block>>>(B->output, node->grad, A->grad, batch, channels, n, p, m, 1, B_case, C_case, A_case); // ∂A^T = B  * ∂Z^T
        //CheckError("BMMT.. ∂A = ∂Z * B^T in GraphOperations BMMATB backward");

        bcmm<<<grid_dB, block>>>(A->output, node->grad, B->grad,batch, channels,   n, m, p, 1, A_case, C_case, B_case); // ∂B = A^T * ∂Z            
        //CheckError("BMM... X^T*∂Z in GraphOperations BMMATB backward");
    };
        
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}
 
graph GraphOperations::BMMT(const graph& A, const graph& B) // n x m * p x n = m x p
{
    if(A->dim[2] != B->dim[3])
    {
        std::cout << "Dimension mismatch in BMMT \n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }
    
    const bool batch_compatible = (A->dim[0] == B->dim[0]) || (A->dim[0] == 1) || (B->dim[0] == 1);
    const bool channel_compatible = (A->dim[1] == B->dim[1]) || (A->dim[1] == 1) || (B->dim[1] == 1);
    
    if (!(batch_compatible && channel_compatible))
    {
        std::cout << "Batch and Channel mismatch in BMMT...\n";
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }
    
    const int A_case = (A->dim[0] > 1) + 2 * (A->dim[1] > 1);
    const int B_case = (B->dim[0] > 1) + 2 * (B->dim[1] > 1);
    const int C_case = A_case | B_case; 


    const int batch = std::max(A->dim[0], B->dim[0]), channels = std::max(A->dim[1], B->dim[1]), m = A->dim[3], n = A->dim[2], p = B->dim[2];
    if((long long)batch * channels > 65535){printf("BMM: batch*channels exceeds gridDim.z limit (65535)\n"); std::exit(1);}
    auto node = std::make_shared<NodeBackProp>("BMMT", batch, channels, m, p, 1);
    
    node->inputs = {A,B};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((p+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);
    dim3 grid_dA((m+BLOCK_SIZE-1)/BLOCK_SIZE,(n+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);   
    dim3 grid_dB((n+BLOCK_SIZE-1)/BLOCK_SIZE,(p+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);
    
    node->forward = [=]()
    {   
        //isNan(A); //isNan(B);
        bcmmT<<<grid, block>>>(A->output, B->output, node->output,batch,channels,m,n,p,0, A_case, B_case, C_case); //Assignment
        //CheckError("BMMT... A * B in GraphOperations BMMT forward");
    };

    node->backward = [=]()
    {
        bcmmT<<<grid_dA, block>>>(B->output, node->grad, A->grad, batch, channels, n, p, m, 1, B_case, C_case, A_case); // ∂A = B^T*∂Z^T 
        //CheckError("BMMATB.. ∂A = ∂Z * B^T in GraphOperations BMMT backward");

        bcmmT<<<grid_dB, block>>>(node->grad, A->output, B->grad, batch, channels, p, m, n, 1, C_case, A_case, B_case); // ∂B^T = ∂Z^T * A^T            
        //CheckError("BMMABT... X^T*∂Z in GraphOperations BMMT backward");
    };
        
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::SOFTMAX(const graph& X, const int type) // type 0: row-wise, type 1: column-wise
{
        const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
        auto node = std::make_shared<NodeBackProp>("Softmax", a, b,c,d, 1);
        node->inputs = {X};    
        const int arr_size = (type == 0) ? a*b*c : a*b*d;
        const int max_size = (type == 0) ? a*b*c : a*b*d;
        float *arr, *maxArr;
        GB += (double)(node->total + arr_size + max_size)* sizeof(float) / (1ULL << 30);
        SafeCudaMalloc("Softmax array", arr, arr_size);
        SafeCudaMalloc("Max array", maxArr, max_size);

        node->forward = [=]() 
        {   
            //isNan(X);
            SoftMax(X->output, arr, node->output, maxArr, a,b,c, d, type);
            //CheckError("Softmax forward");

        };

        node->backward = [=]() 
        {
            deriv_SoftMax(node->output,node->grad,X->grad,a,b,c,d,type);
            //CheckError("Deriv Softmax in Softmax");
            //isNan(X, 1);
        };

        node->free =  [=]()
        {
            node->clear();
            cudaFree(arr);
            cudaFree(maxArr);
        };
        
        node->zero_grad = [=](const bool also_params){Zerograd(node);};
        return node;

    }

graph GraphOperations::SOFTMASK(const graph& X, const int type) // type 0: row-wise, type 1: column-wise
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Softmask", a,b,c,d, 1);
    node->inputs = {X};    
    const int arr_size = (type == 0) ? a*b*c : a*b*d;
    const int max_size = (type == 0) ? a*b*c : a*b*d;
    float* arr, *maxArr;
    SafeCudaMalloc("Softmask array", arr, arr_size);
    SafeCudaMalloc("Max array", maxArr, max_size);
    GB += (double)(node->total + arr_size + max_size) * sizeof(float) / (1ULL << 30);

    node->forward = [=]() {SoftMask(X->output, arr, node->output, maxArr, a, b, c, d, type);};
    node->backward = [=](){deriv_SoftMax(node->output, node->grad, X->grad, a, b, c, d, type);};
    node->free =  [=]()
    {
        node->clear();
        cudaFree(arr);
        cudaFree(maxArr);
    };
        
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;

}

graph GraphOperations::GatherAction(const graph& X, const graph& actions) // Actions is a no grad function
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Gathering "+X->op_name+" Actions",a,b,c,1,1);
    node->inputs = {X,actions};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int total_by_last = X->total / d;
    const int bpg = (total_by_last+tpb-1)/tpb; // one thread per gathered row
    node->forward = [=](){getactionKernel<<<bpg,tpb>>>(X->output, actions->output, node->output, d, total_by_last,false);};
    node->backward = [=](){getactionKernel<<<bpg,tpb>>>(node->grad, actions->output, X->grad,d, total_by_last,true);};
    node->free =  [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
};

graph GraphOperations::Scale(const graph& input, const float scale, const bool last)
{
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    auto node = std::make_shared<NodeBackProp>("Scale by " + std::to_string(scale), a,b,c,d, 1);
    node->inputs = {input};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;

    node->forward = [=]() 
    {   
        //isNan(input);
        Scale_Write<<<bpg,tpb>>>(input->output, node->output, node->total, scale);
        //CheckError("Scale Value in Scale forward");

    };

    node->backward = [=]() 
    {
        if(last) fillKernel<<<bpg,tpb>>>(node->grad, 1.0f, node->total);
        Accumulate<<<bpg,tpb>>>(node->grad, input->grad, node->total, scale);
        //CheckError("Deriv Scale in Scale");
        //isNan(input, 1);
    };

    node->free =  [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node; 
    }

graph GraphOperations::Scalar_Multiply(const graph& input, const graph& scale, const bool last)
{
    bool condition = (scale->dim[0] == 1 || scale->dim[0] == input->dim[0]);
    for(int i = 1; i < 4; i++) {if(scale->dim[i] != 1) condition = false;}
    if(!condition)
    {
        std::cout << "Scalar multiply only works for scale of shape [B x 1] or [1] \n";
        Dimension(input); Dimension(scale);
        std::exit(1);
    }
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    const int sb = scale->dim[0];
    auto node = std::make_shared<NodeBackProp>("Scalar Multiply", a,b,c,d, 1);
    node->inputs = {input, scale};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1)/tpb;

    node->forward = [=]() 
    {   
        //isNan(input);
        if(sb == 1) Scale_Write<<<bpg,tpb>>>(input->output, node->output, node->total, scale->output);
        else        Scale_Write<<<bpg,tpb>>>(input->output, node->output, a, node->total, scale->output);
        //CheckError("Scale Value in Scale forward");

    };

    node->backward = [=]() 
    {
        if(last) fillKernel<<<bpg,tpb>>>(node->grad, 1.0f, node->total);

        if(sb == 1) Accumulate<<<bpg,tpb>>>(node->grad, input->grad, node->total, scale->output);
        else        AccumulateB<<<bpg,tpb>>>(node->grad, input->grad, scale->output, a, node->total);
        ScalarMulGradScale<<<sb, tpb>>>(node->grad, input->output, scale->grad, sb, a, node->total);
        //CheckError("Deriv Scale in Scale");
        //isNan(input, 1);
    };

    node->free =  [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node; 
    }

graph GraphOperations::Scalar_Divide(const graph& input, const graph& scale, const bool last)
{
    bool condition = (scale->dim[0] == 1 || scale->dim[0] == input->dim[0]);
    for(int i = 1; i < 4; i++) {if(scale->dim[i] != 1) condition = false;}
    if(!condition)
    {
        std::cout << "Scalar divide only works for scale of shape [B x 1] or [1] \n";
        Dimension(input); Dimension(scale);
        std::exit(1);
    }
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    const int sb = scale->dim[0];
    auto node = std::make_shared<NodeBackProp>("Scalar Divide", a,b,c,d, 1);
    node->inputs = {input, scale};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total+tpb-1)/tpb;

    node->forward = [=]() 
    {   
        //isNan(input);
        if(sb == 1) Scale_Write<<<bpg,tpb>>>(input->output, node->output, node->total, scale->output, true);
        else        Scale_Write<<<bpg,tpb>>>(input->output, node->output, a, node->total, scale->output, true);
        //CheckError("Scale Value in Scale forward");

    };

    node->backward = [=]() 
    {
        if(last) fillKernel<<<bpg,tpb>>>(node->grad, 1.0f, node->total);

        if(sb == 1) Accumulate<<<bpg,tpb>>>(node->grad, input->grad, node->total, scale->output, true);
        else        AccumulateB<<<bpg,tpb>>>(node->grad, input->grad, scale->output, a, node->total, true);
        ScalarDivGradScale<<<sb, tpb>>>(node->grad, input->output, scale->output, scale->grad, sb, a, node->total);
        //CheckError("Deriv Scale in Scale");
        //isNan(input, 1);
    };

    node->free =  [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node; 
    }

graph GraphOperations::Scalar_Divide_Left(const graph& num, const graph& den, const bool last)
{
    bool condition = (num->dim[0] == 1 || num->dim[0] == den->dim[0]);
    for(int i = 1; i < 4; i++) {if(num->dim[i] != 1) condition = false;}
    if(!condition)
    {
        std::cout << "Scalar divide left only works for numerator of shape [B x 1] or [1] \n";
        Dimension(num); Dimension(den);
        std::exit(1);
    }
    const int a = den->dim[0], b = den->dim[1], c = den->dim[2], d = den->dim[3];
    const int nb = num->dim[0];
    auto node = std::make_shared<NodeBackProp>("Scalar Divide Left", a, b, c, d, 1);
    node->inputs = {num, den};
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    const unsigned long long tpb = THREADSPERBLOCK;
    const unsigned long long bpg = (node->total + tpb - 1) / tpb;

    node->forward = [=]()
    {
        Scale_Write_Left<<<bpg, tpb>>>(num->output, den->output, node->output, nb, a, node->total);
    };

    node->backward = [=]()
    {
        if(last) fillKernel<<<bpg, tpb>>>(node->grad, 1.0f, node->total);
        Accumulate_Left_Div<<<bpg, tpb>>>(node->grad, num->output, den->output, den->grad, nb, a, node->total);
        ScalarDivLeftGradNum<<<nb, tpb>>>(node->grad, den->output, num->grad, nb, a, node->total);
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::Constant(const float constant, const bool clearable)
{
    auto node = std::make_shared<NodeBackProp>(std::to_string(constant), 1,1,1,1,1);
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    WriteValueAt(node, constant, 0);  
    node->forward = [=](){return;};
    node->backward = [=](){return;};
    node->free =  [=](){if(clearable) node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::Constant_like(const graph& X, const float constant)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Constant: " + std::to_string(constant), a,b,c,d,1);
    node->inputs = {X};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    fillKernel<<<bpg,tpb>>>(node->output, constant, X->total);
    node->forward = [=](){return;};
    node->backward = [=](){return;};
    node->free =  [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node; 
}

graph GraphOperations::GaussianNoise_like(const graph& X, const float mean, const float std)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Noise", a,b,c,d,1);
    node->inputs = {X};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    std::mt19937 rng{std::random_device{}()};
    node->forward = [=]() mutable
    {   
        //isNan(X);
        GaussianNoise<<<bpg,tpb>>>(node->output,mean,std,node->total, (uint64_t)rng());
        //CheckError("Scale Value in Scale forward");
    };
    node->backward = [=](){return;};
    node->free =  [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node; 
}

graph GraphOperations::UniformNoise_like(const graph& X, const float min, const float max)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("Noise", a,b,c,d,1);
    node->inputs = {X};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    std::mt19937 rng{std::random_device{}()};
    node->forward = [=]() mutable
    {   
        //isNan(X);
        UnifNoise<<<bpg,tpb>>>(node->output, min, max,node->total, (uint64_t)rng());
        //CheckError("Scale Value in Scale forward");
    };
    node->backward = [=](){return;};
    node->free =  [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node; 
}

graph GraphOperations::UniformNoise_from(const graph& A, const graph& B)
{
    if(!dimequate(A,B))
    {
        printf("Compile time error in unif noise from... Shapes must be equal \n");
        Dimension(A);
        Dimension(B);
        std::exit(1);
    }

    auto node = GraphOperations::like(A);
    node->inputs = {A,B};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    std::mt19937 rng{std::random_device{}()};
    node->forward = [=]() mutable
    {   
        //isNan(X);
        UnifNoise_from<<<bpg,tpb>>>(node->output, A->output, B->output,node->total, (uint64_t)rng());
    };
    return node; 
}

graph GraphOperations::RMSNorm(const graph& X, const int type) // type 0: row-wise, type 1: column-wise
{
        const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
        auto node = std::make_shared<NodeBackProp>("RMSNorm",a,b,c,d,1);
        node->inputs = {X};    
        const int arr_size = (type == 0) ? a*b*c : a*b*d;
        float *arr;
        GB += (double)(node->total + arr_size)* sizeof(float) / (1ULL << 30);
        SafeCudaMalloc("RMSNorm array", arr, arr_size);
        const int tpb = THREADSPERBLOCK;
        const int bpg = (node->total + tpb-1)/tpb;
        
        node->forward = [=]() 
        {   
            Write<<<bpg,tpb>>>(X->output, node->output, node->total);
            if(type == 1) SumSquaredSqrtRows<<<(arr_size + tpb-1)/tpb,tpb>>>(node->output,arr,a,b,c,d);
            else  SumSquaredSqrtCols<<<(arr_size + tpb-1)/tpb,tpb>>>(node->output,arr,a,b,c,d);
            Scale_arr<<<bpg,tpb>>>(node->output,arr,a,b,c,d,1,type);
        };

        node->backward = [=]()
        {
            Accumulate_rmsnorm_kernel<<<(node->total + tpb-1)/tpb, tpb>>>(node->grad, node->output, arr, X->grad,a, b, c, d, type);
            //CheckError("RMSNorm backward");
        };

        node->free =  [=]()
        {
            node->clear();
            cudaFree(arr);
        };
        
        node->zero_grad = [=](const bool also_params){Zerograd(node);};
        return node;

    }

graph GraphOperations::RELU(const graph& input)
{
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("ReLU", a,b,c,d, 1);
    node->inputs = {input};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);

    node->forward = [=]() 
    {   
        //isNan(input);
        ReLU<<<(node->total+tpb-1)/tpb,tpb>>>(input->output,node->output, node->total); // Assignment operation
        //CheckError("RELU in RELU forward");

    };

    node->backward = [=]() 
    {
        deriv_ReLU<<<(node->total+tpb-1)/tpb,tpb>>>(input->output, node->grad,input->grad,node->total);
        //CheckError("Deriv ReLU in RELU");
        //isNan(input,1);
    };

    node->free =  [=](){node->clear();};

    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    
    return node; 
    }

graph GraphOperations::SILU(const graph& input)
{
    const int a = input->dim[0], b = input->dim[1], c = input->dim[2], d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("SiLU", a,b,c,d, 1);
    node->inputs = {input};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);

    node->forward = [=]() 
    {   
        //isNan(input);
        SiLU<<<(node->total+tpb-1)/tpb,tpb>>>(input->output,node->output, node->total); 
        //CheckError("RELU in RELU forward");

    };

    node->backward = [=]() 
    {
        deriv_SiLU<<<(node->total+tpb-1)/tpb,tpb>>>(input->output, node->grad,input->grad,node->total);
        //CheckError("Deriv ReLU in RELU");
        //isNan(input, 1);
    };

    node->free =  [=](){node->clear();};

    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    
    return node; 
}

graph GraphOperations::TANH(const graph& input)
{

    const int a = input->dim[0];
    const int b = input->dim[1];
    const int c = input->dim[2];
    const int d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("TANH", a,b,c,d, 1);
    node->inputs = {input};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);

    node->forward = [=]() 
    {   
        //isNan(input);
        TaNH<<<(node->total+tpb-1)/tpb,tpb>>>(input->output,node->output, node->total); // Assignment operation
        //CheckError("RELU in RELU forward");

    };

    node->backward = [=]() 
    {
        deriv_TaNH<<<(node->total+tpb-1)/tpb,tpb>>>(input->output, node->grad,input->grad,node->total);
        //CheckError("Deriv ReLU in RELU");
        //isNan(input,1);
    };

    node->free =  [=](){node->clear();};

    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    
    return node; 
    }

graph GraphOperations::GELU(const graph& input)
{

    const int a = input->dim[0];
    const int b = input->dim[1];
    const int c = input->dim[2];
    const int d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("GELU", a,b,c,d, 1);
    node->inputs = {input};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);

    node->forward = [=]() 
    {   
        //isNan(input);
        GeLU<<<(node->total+tpb-1)/tpb,tpb>>>(input->output,node->output, node->total); // Assignment operation
        //CheckError("RELU in RELU forward");

    };

    node->backward = [=]() 
    {
        deriv_GeLU<<<(node->total+tpb-1)/tpb,tpb>>>(input->output, node->grad,input->grad,node->total);
        //CheckError("Deriv ReLU in RELU");
        //isNan(input,1);
    };

    node->free =  [=](){node->clear();};

    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    
    return node; 
    }

graph GraphOperations::SIGMOID(const graph& input)
{

    const int a = input->dim[0];
    const int b = input->dim[1];
    const int c = input->dim[2];
    const int d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("Sigmoid", a,b,c,d, 1);
    node->inputs = {input};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);

    node->forward = [=]() 
    {   
        //isNan(input);
        Sigmoid<<<(node->total+tpb-1)/tpb,tpb>>>(input->output,node->output, node->total); // Assignment operation
        //CheckError("RELU in RELU forward");

    };

    node->backward = [=]() 
    {
        deriv_Sigmoid<<<(node->total+tpb-1)/tpb,tpb>>>(input->output, node->grad,input->grad,node->total);
        //CheckError("Deriv ReLU in RELU");
        //isNan(input,1);
    };

    node->free =  [=](){node->clear();};

    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    
    return node; 
    }

graph GraphOperations::LeakyRELU(const graph& input)
    {
    const int a = input->dim[0];
    const int b = input->dim[1];
    const int c = input->dim[2];
    const int d = input->dim[3];
    const int tpb = THREADSPERBLOCK;
    const int bpg = (input->total+tpb-1)/tpb;
    auto node = std::make_shared<NodeBackProp>("LeakyReLU", a,b,c,d, 1);
    node->inputs = {input};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);
    node->forward = [=]() {LeakyReLU<<<bpg, tpb>>>(input->output,node->output, node->total);};
    node->backward = [=](){deriv_LeakyReLU<<<bpg, tpb>>>(input->output, node->grad,input->grad,node->total);};
    node->free = [=](){node->clear(); };
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    
    
    return node; 
    }
 
graph GraphOperations::CopyCrop(const graph& input1, const graph& input2, const bool broadcast_batch)
{
        const int batch = input1->dim[0];
        const int c1 = input1->dim[1];
        const int c2 = input2->dim[1];
        const int a1 = input1->dim[2], b1 = input1->dim[3];
        const int a  = input2->dim[2], b  = input2->dim[3];
        if ((!broadcast_batch && input1->dim[0] != input2->dim[0]) || (broadcast_batch && input2->dim[0] != 1 && input1->dim[0] != input2->dim[0]))
        {
            std::cerr << "CopyCrop: batch mismatch\n";
            Dimension(input1); Dimension(input2); std::exit(1);
        }
        if (a1 < a || b1 < b)
        {
            std::cerr << "CopyCrop: input1 spatial dims must be >= input2 spatial dims\n";
            Dimension(input1); Dimension(input2); std::exit(1);
        }
        const int tpb = THREADSPERBLOCK;

        auto node = std::make_shared<NodeBackProp>("CopyCrop", batch, c1 + c2, a, b, 1);
        node->inputs = {input1, input2};

        GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

        const unsigned long long n = (unsigned long long)node->total;
        const unsigned int bpg = (unsigned int)((n + tpb - 1) / tpb);

        node->forward = [=]()
        {
            FusedCropConcatKernel<<<bpg, tpb>>>(input1->output, input2->output, node->output, batch, c1, c2, a1, b1, a, b, broadcast_batch);
        };

        node->backward = [=]()
        {
            FusedSplitUncropKernel<<<bpg, tpb>>>(input1->grad, input2->grad, node->grad, batch, c1, c2, a1, b1, a, b, broadcast_batch);
        };

        node->free = [=](){ node->clear(); };
        node->zero_grad = [=](const bool also_params){ Zerograd(node); };
        return node;
    }

graph GraphOperations::ColConcat(const graph& input1, const graph& input2) // @Column wise concatenation without cropping
{   
    const int batch = input2->dim[0];
    const int depth =  input2->dim[1];
    const int d1  = input1->dim[1];
    const int a1 = input1->dim[2];
    const int b1 = input1->dim[3];
    const int a = input2->dim[2];
    const int b = input2->dim[3];
    if (batch != input1->dim[0] || d1 != depth || a1 != a)
    {
            std::cout << "ColConcat currently only supports concatenation of tensors with the same channels and rowshape \n";
            Dimension(input1);
            Dimension(input2);
            std::exit(1);
    }
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("ColConcat", batch,depth,a,b+b1,1);
    node->inputs = {input1, input2};
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);
    node->forward = [=]()
    {   
            //isNan(input1); //isNan(input2);
            Column_Concat<<<(tpb+node->total-1)/tpb,tpb>>>(input1->output,input2->output,node->output,batch,d1,a,b1,b);
            //CheckError("Concatenation in ColConcat");
    };

    node->backward = [=]()
    {
        Column_Split<<<(tpb+node->total-1)/tpb, tpb>>>(input1->grad,input2->grad,node->grad,batch,d1,a,b1,b);
        //CheckError("Split in ColConcat");
        //isNan(input1, 1);//isNan(input2, 1);
    };
    node->zero_grad = [=](const bool also_params) {Zerograd(node);};
    node->free = [=](){node->clear();};
    return node;
    }

graph GraphOperations::VecConcat(const graph_tree& inputs)
{
    if (inputs.empty())
    {
        std::cerr << "VecConcat: inputs cannot be empty\n";
        std::exit(1);
    }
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
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {    
        for (const auto& input : inputs)
        {
            //isNan(input);
        }
        
        int col_offset = 0;
        
        for (int i=0; i< inputs.size(); i++)
        {
        
        Vector_Concat<<<(inputs[i]->total+tpb-1)/tpb,tpb>>>(inputs[i]->output,node->output,batch,
        depth,a,inputs[i]->dim[3],total_b,col_offset);
        //CheckError("Concatenation in VecConcat");
        col_offset += inputs[i]->dim[3];
        }
    };

    node->backward= [=]()
    {
        int col_offset = 0;
        for(int i = 0; i < inputs.size(); ++i)
        {

            Vector_Split<<<(inputs[i]->total+tpb-1)/tpb,tpb>>>(node->grad,inputs[i]->grad,batch,
            depth,a,inputs[i]->dim[3],total_b,col_offset);
            col_offset += inputs[i]->dim[3];
        }

        //CheckError("Split in VecConcat");
        /*for (const auto& input : inputs){isNan(input, 1);}*/

    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    return node;
}

graph GraphOperations::RowConcat(const graph_tree& inputs)
{
    if (inputs.empty())
    {
        std::cerr << "RowConcat: inputs cannot be empty\n";
        std::exit(1);
    }
    const int batch = inputs[0]->dim[0], depth = inputs[0]->dim[1], b = inputs[0]->dim[3];
    int total_a = 0;
    for (const auto& input : inputs)
    {
        if (input->dim[0] != batch || input->dim[1] != depth || input->dim[3] != b)
        {
            std::cout << "RowConcat currently only supports concatenation of tensors with the same batch, channels and colshape \n";
            Dimension(input);
            std::exit(1);
        }
        total_a += input->dim[2];
    }

    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("RowConcat", batch, depth, total_a, b, 1);
    node->inputs = inputs;
    GB += (double)(node->total) * sizeof(float) / (1ULL << 30);

    node->forward = [=]()
    {
        int row_offset = 0;
        for (const auto& input : inputs)
        {
            Row_Concat<<<(input->total+tpb-1)/tpb,tpb>>>(input->output,node->output,batch,
            depth,input->dim[2],b,total_a,row_offset);
            row_offset += input->dim[2];
        }
    };

    node->backward = [=]()
    {
        int row_offset = 0;
        for (const auto& input : inputs)
        {
            Row_Split<<<(input->total+tpb-1)/tpb,tpb>>>(node->grad,input->grad,batch,
            depth,input->dim[2],b,total_a,row_offset);
            row_offset += input->dim[2];
        }
    };

    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    return node;
}

graph GraphOperations::LAYERMEAN(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("LayerMean", a,1,1,1,1);
    node->inputs = {X};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);

    node->forward = [=]() 
    {   
        //isNan(X);
        LayerMean<<<a,tpb>>>(X->output,node->output,a,b,c,d); // Assignment operation
        //CheckError("LayerMean forward");

    };

    node->backward = [=]() 
    {
        LayerMeanGrad<<<(X->total+tpb-1)/tpb,tpb>>>(node->grad,X->grad,a,b,c,d);
        //CheckError("LayerMean backward");
        //isNan(X,1);
    };

    node->free =  [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node; 
}

graph GraphOperations::BATCHMEAN(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const int tpb = THREADSPERBLOCK;
    auto node = std::make_shared<NodeBackProp>("BatchMean", 1,b,1,1,1);
    node->inputs = {X};    
    GB += (double)node->total * sizeof(float) / (1ULL << 30);

    node->forward = [=]() 
    {   
        //isNan(X);
        BatchMean<<<b,tpb>>>(X->output,node->output,a,b,c,d); // Assignment operation
        //CheckError("LayerMean forward");

    };

    node->backward = [=]() 
    {
        BatchMeanGrad<<<(X->total+tpb-1)/tpb,tpb>>>(node->grad, X->grad, a, b, c, d);
        //CheckError("LayerMean backward");
        //isNan(X,1);
    };

    node->free =  [=](){node->clear();};

    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    
    return node; 
    }

graph GraphOperations::VectorNorm(const graph& X) // Normalizes over the last dimension
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const float gamma = 1.0f, beta = 0.0f, epsilon = 1e-5f;
    auto node = std::make_shared<NodeBackProp>("VectorNorm",a,b,c,d,1);
    const int total = node->total;
    const int cap_vector = a*b*c;
    float *mean, *std, *ggamma_mean, *ggammanode_mean;
    float *ggamma, *ggammanode;
    constexpr unsigned int tpb = THREADSPERBLOCK;
    constexpr unsigned int wpb = 32;
    const unsigned int bpg = (X->total + tpb - 1) / tpb;

    SafeCudaMalloc("VectorNorm ggamma", ggamma, total);
    SafeCudaMalloc("VectorNorm ggammanode", ggammanode, total);
    SafeCudaMalloc("VectorNorm mean", mean, cap_vector);
    SafeCudaMalloc("VectorNorm  std", std,  cap_vector);
    SafeCudaMalloc("VectorNorm ggamma_mean", ggamma_mean, cap_vector);
    SafeCudaMalloc("VectorNorm ggammanode_mean", ggammanode_mean,  cap_vector);

    GB += (double)(3 * total + 4 * cap_vector) * sizeof(float) / (1ULL << 30);

    node->inputs = {X};

    node->forward = [=]()
    {

        //isNan(X);
        Write<<<bpg,tpb>>>(X->output, node->output, total);
        //CheckError("CudaMemcpy of VectorNorm");

        VectorMean<<<cap_vector, wpb>>>(X->output,mean,d);
        //CheckError("VectorMean of VectorNorm");

        VectorStd<<<cap_vector, wpb>>>(X->output,mean,std,d);
        //CheckError("VectorStd of VectorNorm");

        VNorm<<<bpg,tpb>>>(node->output,mean,std, total, d, gamma,beta,epsilon);
        //CheckError("VNorm of VectorNorm");
    };

    node->backward = [=]()
    {
        //isNan(node, 1);
        Scale_Write<<<bpg,tpb>>>(node->grad, ggamma, total, gamma);

        mulKernel<<<bpg,tpb>>>(ggamma, node->output,ggammanode, total);
        //CheckError("Multiply");

        VectorMean<<<cap_vector, wpb>>>(ggamma, ggamma_mean,d,false);
        VectorMean<<<cap_vector, wpb>>>(ggammanode, ggammanode_mean,d,false);
        //CheckError("VectorMean of ggammas");

        VectorBackward<<<bpg, tpb>>>(X->grad,node->output,node->grad,ggamma_mean,ggammanode_mean,std,gamma,epsilon,total,d);
        //CheckError("LayerBackward of VectorNorm");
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

    node->zero_grad = [=](const bool also_params){Zerograd(node);};
    return node;
}

graph GraphOperations::LayerNorm(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    const float gamma = 1.0f, beta = 0.0f, epsilon = 1e-5f;
    auto node = std::make_shared<NodeBackProp>("LayerNorm",a,b,c,d,1);
    float *mean, *std, *ggamma_mean, *ggammanode_mean;
    float *ggamma, *ggammanode; 
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total + tpb -1)/tpb;

    SafeCudaMalloc("LayerNorm ggamma", ggamma, node->total);
    SafeCudaMalloc("LayerNorm ggammanode", ggammanode, node->total);
    SafeCudaMalloc("LayerNorm mean", mean, a);
    SafeCudaMalloc("LayerNorm  std", std,  a);
    SafeCudaMalloc("LayerNorm ggamma_mean", ggamma_mean, a);
    SafeCudaMalloc("LayerNorm ggammanode_mean", ggammanode_mean,  a);
    GB += (double)(3 * node->total + 4 * a) * sizeof(float) / (1ULL << 30); 

    node->inputs = {X};

    node->forward = [=]()
    {
        //isNan(X);
        Write<<<bpg,tpb>>>(X->output, node->output, node->total);
        //CheckError("CudaMemcpy of LayerNorm");

        LayerMean<<<a, tpb>>>(X->output,mean,a,b,c,d); // Assigment
        //CheckError("LayerMean of LayerNorm");

        LayerStd<<<a, tpb>>>(X->output,mean,std,a,b,c,d); // Assignment
        //CheckError("LayerStd of LayerNorm");

        LNorm<<<(node->total+tpb-1)/tpb,tpb>>>(node->output,mean,std,a,b,c,d,gamma,beta,epsilon); // Assignment
        //CheckError("LNorm of LayerNorm");
    };

    node->backward = [=]()
    {
        //isNan(node, 1);
        Scale_Write<<<bpg,tpb>>>(node->grad, ggamma, node->total, gamma);

        mulKernel<<<(node->total+tpb-1)/tpb,tpb>>>(ggamma,node->output,ggammanode,node->total);
        //CheckError("Multiply");

        LayerMean<<<a, tpb>>>(ggamma, ggamma_mean, a,b,c,d, false);
        LayerMean<<<a, tpb>>>(ggammanode, ggammanode_mean, a,b,c,d, false);
        //CheckError("LayerMean of ggammas");

        LayerBackward<<<(node->total+tpb-1)/tpb,tpb>>>(X->grad,node->output,node->grad,ggamma_mean,ggammanode_mean,std,gamma,epsilon,a,b,c,d);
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

    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    return node;
}

graph GraphOperations::BatchNorm(const graph& X)
{
    const int a = X->dim[0], b = X->dim[1], c = X->dim[2], d = X->dim[3];
    auto node = std::make_shared<NodeBackProp>("BatchNorm",a,b,c,d,1);
    const float gamma = 1.0f, beta = 0.0f, epsilon = 1e-5f;
    float *mean, *std, *ggamma_mean, *ggammanode_mean;
    float *ggamma, *ggammanode;
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;
    SafeCudaMalloc("BatchNorm ggamma", ggamma, node->total);
    SafeCudaMalloc("BatchNorm ggammanode", ggammanode, node->total);
    SafeCudaMalloc("BatchNorm mean", mean, b);
    SafeCudaMalloc("BatchNorm  std", std,  b);
    SafeCudaMalloc("BatchNorm ggamma_mean", ggamma_mean, b);
    SafeCudaMalloc("BatchNorm ggammanode_mean", ggammanode_mean,  b);
    GB += (double)(3 * node->total + 4 * b) * sizeof(float) / (1ULL << 30); 
    node->inputs = {X};

    node->forward = [=]()
    {
        //isNan(X);
        Write<<<bpg,tpb>>>(X->output, node->output, node->total);
        //CheckError("CudaMemcpy of BatchNorm");
            
        BatchMean<<<b,tpb>>>(X->output,mean,a,b,c,d); // Assignment
        //CheckError("BatchMean in BatchNorm");

        BatchStd<<<b, tpb>>>(X->output,mean,std,a,b,c,d); // Assignment
        //CheckError("Batch Std in BatchNorm");

        BNorm<<<(node->total+tpb-1)/tpb,tpb>>>(node->output,mean,std,a,b,c,d,gamma,beta, epsilon); // Assignment
        //CheckError("BNorm in BatchNorm");        
    };

    node->backward = [=]()
    {
        //isNan(node,1);
        Scale_Write<<<bpg,tpb>>>(node->grad, ggamma, node->total, gamma);
        mulKernel<<<bpg,tpb>>>(ggamma, node->output, ggammanode, node->total);
        //CheckError("Multiply");

        BatchMean<<<b,tpb>>>(ggamma, ggamma_mean, a,b,c,d, false);
        BatchMean<<<b,tpb>>>(ggammanode, ggammanode_mean, a,b,c,d, false);
        //CheckError("BatchMean of ggammas");
        BatchBackward<<<bpg,tpb>>>(X->grad,node->output,node->grad,ggamma_mean,ggammanode_mean,std,gamma,epsilon,a,b,c,d);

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
        
    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    return node;
}

graph GraphOperations::GroupNorm(const graph& X, const int group)
{
    const int a = X->dim[0],b = X->dim[1],c = X->dim[2],d = X->dim[3];
        
    if(b%group != 0)
    {
        std::cout << "Groups cannot be cleanly split \n";
        Dimension(X);std::exit(1);
    }
        
    auto node = std::make_shared<NodeBackProp>("GroupNorm",a,b,c,d,1);
    const float gamma = 1.0f, beta = 0.0f, epsilon = 1e-5f;
    float *mean, *std, *ggamma_mean, *ggammanode_mean, *ggamma, *ggammanode;
    const int tpb = THREADSPERBLOCK;
    const int bpg = (node->total+tpb-1)/tpb;

    SafeCudaMalloc("GroupNorm ggamma", ggamma, node->total);
    SafeCudaMalloc("GroupNorm ggammanode", ggammanode, node->total);
    SafeCudaMalloc("GroupNorm mean", mean, a*group);
    SafeCudaMalloc("GroupNorm  std", std,  a*group);
    SafeCudaMalloc("GroupNorm ggamma_mean", ggamma_mean, a*group);
    SafeCudaMalloc("GroupNorm ggammanode_mean", ggammanode_mean,  a*group);
    GB += (double)(3 * node->total + 4 * a*group) * sizeof(float) / (1ULL << 30); 
    
    node->inputs = {X};
        
    node->forward = [=]()
    {
        //isNan(X);
        const int bpg = (node->total+tpb-1)/tpb;
        Write<<<bpg,tpb>>>(X->output, node->output, node->total);
        //CheckError("CudaMemcpy of GroupNorm");

        GroupMean<<<a*group,tpb>>>(X->output,mean,a,b,group,c,d);
        //CheckError("GroupMean of GroupNorm");

        GroupStd<<<a*group,tpb>>>(X->output,mean,std,a,b,group,c,d); 
        //CheckError("GroupStd of GroupNorm");

        GNorm<<<(node->total+tpb-1)/tpb,tpb>>>(node->output,mean,std,a,b,group,c,d,gamma, beta, epsilon); // Assignment
        //CheckError("GNorm of GroupNorm");
    };

    node->backward = [=]()
    {   

        //isNan(node, 1);
        Scale_Write<<<bpg,tpb>>>(node->grad, ggamma, node->total, gamma);
        //CheckError("Scale in GroupNorm Backward");

        mulKernel<<<bpg,tpb>>>(ggamma, node->output, ggammanode, node->total);
        //CheckError("Multiply");

        GroupMean<<<a*group,tpb>>>(ggamma, ggamma_mean, a,b,group,c,d,false);
        GroupMean<<<a*group,tpb>>>(ggammanode, ggammanode_mean,a,b,group,c,d,false);

        //CheckError("GroupMean of ggammas");
        GroupBackward<<<bpg, tpb>>>(X->grad,node->output,node->grad,ggamma_mean,ggammanode_mean,std,gamma,epsilon,a,b,group,c,d);
    };
        
    node->free = [=]()
    {
        node->clear(); cudaFree(mean); cudaFree(std); cudaFree(ggamma_mean);
        cudaFree(ggammanode_mean); cudaFree(ggamma); cudaFree(ggammanode);
    };

    node->zero_grad = [=](const bool also_params){Zerograd(node);};

    return node;

}

graph GraphOperations::InstanceNorm(const graph & X)  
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
    const int bpg = (node->total + tpb-1)/tpb;

    SafeCudaMalloc("InstanceNorm ggamma", ggamma, node->total);
    SafeCudaMalloc("InstanceNorm ggammanode", ggammanode, node->total);
    SafeCudaMalloc("InstanceNorm mean", mean, a*b);
    SafeCudaMalloc("InstanceNorm  std", std,  a*b);
    SafeCudaMalloc("InstanceNorm ggamma_mean", ggamma_mean, a*b);
    SafeCudaMalloc("InstanceNorm ggammanode_mean", ggammanode_mean,  a*b);
    GB += (double)(3 * node->total + 4 * a*b) * sizeof(float) / (1ULL << 30); 
    
    node->inputs = {X};      
    node->forward = [=]()
    {
        Write<<<bpg,tpb>>>(X->output, node->output, node->total);
        InstanceMean<<<a*b,tpb>>>(X->output,mean,a,b,c,d);
        InstanceStd<<<a*b,tpb>>>(X->output,mean,std,a,b,c,d); 
        INorm<<<(node->total+tpb-1)/tpb,tpb>>>(node->output,mean,std,a,b,c,d,gamma, beta, epsilon); //Assignment
    };

    node->backward = [=]()
    {
        //isNan(node,1);
        Scale_Write<<<bpg, tpb>>>(node->grad, ggamma, node->total, gamma);
        mulKernel<<<(node->total+tpb-1)/tpb,tpb>>>(ggamma, node->output, ggammanode, node->total);
        //CheckError("Multiply");

        InstanceMean<<<a*b,tpb>>>(ggamma, ggamma_mean, a,b,c,d, false);
        InstanceMean<<<a*b,tpb>>>(ggammanode, ggammanode_mean,a,b,c,d, false);

        //CheckError("Instance Means of ggammas");
        InstanceBackward<<<(node->total+tpb-1)/tpb,tpb>>>(X->grad,node->output,node->grad,ggamma_mean,ggammanode_mean,std,gamma,epsilon,a,b,c,d);

    };
        
    node->free = [=]()
    {
        node->clear(); cudaFree(mean); cudaFree(std); cudaFree(ggamma_mean); cudaFree(ggammanode_mean); cudaFree(ggamma); cudaFree(ggammanode);
    };

    node->zero_grad = [=](const bool also_params){Zerograd(node);};
        
    return node;

}
  
graph GraphOperations::track(const graph_tree& X)  
{
    str name = "Tracking: [";
    for(const auto &p : X) name += (p->op_name + " ");
    name += "]";
    auto node = std::make_shared<NodeBackProp>(name,1,1,1,1,0);
    node->inputs = X;      
    node->free = [=](){node->clear();};
    node->zero_grad = [=](const bool also_params){Zerograd(node);};   
    return node;

}
  
void GraphOperations::clipNorm(double* global_scale)
{
    std::unordered_set<Parameter*> seen;
    for(auto& node : nodes)
    {
        if(!node->params.empty())
        {
            for(auto* p : node->params) if(seen.insert(p).second) p->gradnorm(global_scale);
        }
        else if(node->clipnorm) node->clipnorm(global_scale);
    }
}
    
void GraphOperations::accumulate(double* global_scale, const float max_norm) 
{
    std::unordered_set<Parameter*> seen;
    for(auto& node : nodes)
    {
        if(!node->params.empty())
        {
            for(auto* p : node->params) if(seen.insert(p).second) p->accumulate_grad(global_scale);
        }
        else if(node->accumulate) node->accumulate(global_scale);
    }
    Clip_Scale<<<1,1>>>(global_scale, max_norm);
}

void GraphOperations::ParameterUpdate(const graph&X, const bool show, const float lr, const OptimizerType optim, const bool check_nan, const bool clip, const float max_norm) 
{
    if(X) nodes = topological_sort(X);
    if(show) std::cout << "Parameter Update of GraphOperations begin \n";
    if (nodes.size() == 0)
    {
        printf("Warning... Nodes list is empty and parameter update cannot run.. \n You may have forgotten to topologically sort \n");
        return;
    }

    if(clip)
    {
        if(max_norm <= 0.0f)
        {
            printf("ParameterUpdate: max_norm must be positive to clip... Received: %f \n", max_norm);
            std::exit(1);
        }
        double* global_scale;
        SafeCudaMalloc("Global Gradient Norm", global_scale, 1);
        cudaMemset(global_scale, 0, sizeof(double));
        accumulate(global_scale, max_norm);
        clipNorm(global_scale);
        cudaFree(global_scale);
    }

    std::unordered_set<Parameter*> seen;
    for(auto& node : nodes)
    {
        if(!node->params.empty())
        {
            for(auto* p : node->params)
            {
                if(seen.insert(p).second)
                {
                    p->update(lr, optim);
                    if(show) printHeadGPU(*p);
                    if(check_nan) { isNan(*p); isNan(*p, 1); CheckError("Isnane of " + p->op_name); }
                }
            }
        }
        else if(node->updateParams)
        {
            node->updateParams(lr, optim, show);
            if(check_nan) {isNan(node); isNan(node,1); CheckError("Isnane of " + node->op_name);}
        }
    } 
}

void GraphOperations::forward(const graph&X, const bool calc_loss, const bool show, const bool time, const bool check_nan) 
{   
    ++forward_step;
    if(X)nodes = topological_sort(X);
    if(show) std::cout << "Forward Pass of GraphOperations begin \n";
    if(calc_loss) calculate_loss = true;
    if (nodes.size() == 0)
    {
        printf("Warning... Nodes list is empty and forward cannot run.. \n You may have forgotten to topologically sort \n");
        return;
    }
    
    for (auto& node : nodes)
    {
        if (time)
        {
            Timing timer(node->op_name + " forward");
            CheckError("Before " + node->op_name + " forward");
            timer.start();
            if (node->forward)
            {
                if(show) std::cout << "Calling Node: " << node->op_name << "->forward() \n";
                if(node->op_name.compare(0, 5, "Route") == 0 && X==nullptr)
                {printf("Warning a Route Function is present in your graph and you forgot to pass in the loss function into forward for Re-sorting to track changes caused by Route \n");}
                node->forward();
                if(show && node->allocation) { printHeadGPU(node);} 
                if(check_nan && node->allocation) {isNan(node); CheckError("IsNan of " + node->op_name);}
            }
            CheckError("After " + node->op_name + " forward");
            timer.end();
        }
        else if (node->forward) 
        {  
            if(show) std::cout << "Calling Node: " << node->op_name << "->forward() \n";
            if(node->op_name.compare(0, 5, "Route") == 0 && X==nullptr)
            {printf("Warning a Route Function is present in your graph and you forgot to pass in the loss function into forward for Re-sorting to track changes caused by Route \n");
            }
            node->forward();
            if(show && node->allocation) { printHeadGPU(node);} 
            if(check_nan && node->allocation) {isNan(node); CheckError("IsNan of " + node->op_name);}
                    
        }
    }
    calculate_loss = false;
}

void GraphOperations::backward(const graph&X, const bool show, const bool time, const bool check_nan) 
{
    if(X) nodes = topological_sort(X);
    if(show) std::cout << "Backward Pass of GraphOperations begin \n";
    if (nodes.size() == 0)
    {
        printf("Warning... Nodes list is empty and bacward cannot run.. \n You may have forgotten to topologically sort \n");
        return;
    }
    for(auto it=nodes.rbegin();it!=nodes.rend();++it)
    {   
        if (time)
        {
            Timing timer((*it)->op_name + " backward");
            CheckError("Previous");
            timer.start();
            if((*it)->backward)
            {
                if(show) std::cout << "Calling Node: " << (*it)->op_name << "->bacward() \n";
                (*it)->backward();
                if(check_nan && (*it)->allocation) {isNan((*it),1); CheckError("IsNan of " + (*it)->op_name);}
                if(show && (*it)->allocation) { printHeadGPU((*it), 1);}
            }
            CheckError("After " + (*it)->op_name + " backward");
            timer.end();
        }
        else if((*it)->backward) 
        {
            if(show) std::cout << "Calling Node: " << (*it)->op_name << "->bacward() \n";
            (*it)->backward(); 
            if(check_nan && (*it)->allocation) {isNan((*it),1); CheckError("IsNan of " + (*it)->op_name);}
            if(show && (*it)->allocation) { printHeadGPU((*it), 1);} 
        }
        if((*it)->end_backward) break;
    } 
}

void GraphOperations::zero_grad(const graph&X, const bool show, const bool time, const bool zero_params, const bool check_nan) 
{   
    if(X) nodes = topological_sort(X);
    if(show) std::cout << "Calling maxed zero grad \n";
    for (auto& node : nodes)
    {
        if (time)
        {
            Timing timer(node->op_name + "-> max zero grad");
            CheckError("Before " + node->op_name + " max zero grad");
            timer.start();
            if (node->zero_grad)
            {
                if(show) std::cout << "Calling Node: " << node->op_name << "->zero_grad() \n";
                node->zero_grad(zero_params);
                if(check_nan && node->allocation) {isNan(node, 1); CheckError("IsNan of " + node->op_name);}
                if(show && node->allocation) { printHeadGPU(node, 1);}
            }
            CheckError("After " + node->op_name + " max zero grad");
            timer.end();
        }
        else if (node->zero_grad) 
        {  
            if(show) std::cout << "Calling Node: " << node->op_name << "->zero_grad() \n";
            node->zero_grad(zero_params);
            if(check_nan && node->allocation) {isNan(node, 1); CheckError("IsNan of " + node->op_name);}
            if(show && node->allocation) { printHeadGPU(node, 1);}           
        }
    }
}

void GraphOperations::printNodes(const graph&X, const int show) 
{
    if(X) nodes = topological_sort(X);
    for (auto& node : nodes) if (node->zero_grad) 
    {
        std::cout << "Calling Node: " << node->op_name << "\n"; 
        Dimension(node);
        if (show == 1 && node->allocation) printHeadGPU(node);
        if (show == 2 && node->allocation) printHeadGPU(node,1);
    }
}

void GraphOperations::ParamCount(const graph&X) 
{
    if(X) nodes = topological_sort(X);
    std::unordered_set<NodeBackProp*> visited;
    std::unordered_set<Parameter*> seen_params;
    unsigned long long total_params = 0;
    for (auto& node : nodes) 
    { 
        if (!node->params.empty())
        {
            for (auto* p : node->params)
                if (seen_params.insert(p).second) total_params += p->total;
        }
        else if (node->param_count && !visited.count(node.get()))
        {
            node->param_count(&total_params);
            visited.insert(node.get());
        }}
    std::cout << "Total number of parameters: " << total_params << "\n";
    clear_graph(nodes, false);
}

void GraphOperations::printParams(const graph&X, const bool show) 
{
    if(X) nodes = topological_sort(X);
    for (auto& node : nodes) {
    if (node->printparams) node->printparams(show);}
}

void GraphOperations::clear_graph(const graph&X, const bool show)
{
    if(X) nodes = topological_sort(X);
    for (auto &node: nodes)
    {
        if(node->free)
        {   
            if(show) std::cout << "Freeing Node: " << node->op_name << "\n";
            if(!node->freed){ node->free();} 
        }
    }
    nodes.clear();
    CheckError("Clearing of Graphs");
}

void GraphOperations::clear_graph(const graph_tree& nodes, const bool show)
{
    for (auto &node: nodes)
    {
        if(node->free)
        {   
            if(show) std::cout << "Freeing Node: " << node->op_name << "\n";
            if(!node->freed){node->free();} 
        }
    }
}

void GraphOperations::clean_clear_graph(const graph&X, const bool show)
{
    if(X) nodes = topological_sort(X);
    for (auto &node: nodes)
    {
        auto sfree = node->serious_free;
        if(node->free)
        {
            if(show) std::cout << "Freeing Node: " << node->op_name << "\n";
            if(!node->freed){ node->free();} 
        }

        if(sfree)
        { 
            if(show) std::cout << "Deleting Parameters for Node: " << node->op_name << "\n";
            sfree();
        }
    }
    nodes.clear();
}

double GraphOperations::GB = 0.0; bool GraphOperations::calculate_loss = false; uint64_t GraphOperations::forward_step = 0; float GraphOperations::loss = 0.0f;

Linear::Linear(const int input, const int output, const str name, const bool bias) : in(input), out(output), bias(bias),
W1(name + " W1",1,1,in,out), B1(name + " B1",1,1,1,out, NORM, bias ? 1 : 0) 
{   
    if (name != "") op_name = name;   
}
void Linear::save(std::ofstream& f) const{W1.save(f); if(bias) B1.save(f);}
void Linear::load(std::ifstream& f){W1.load(f); if(bias) B1.load(f);}
void Linear::old_save(std::ofstream& f) const{W1.old_save(f); if(bias) B1.old_save(f);}
void Linear::old_load(std::ifstream& f){W1.old_load(f); if(bias) B1.old_load(f);}
void Linear::operator=(const Linear& other) {W1 = other.W1; if(bias) B1 = other.B1;}
graph Linear::forward(const graph & X)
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
        const int n = X->dim[3];
        const int p = out;
        const int tpb = THREADSPERBLOCK;
        auto node = std::make_shared<NodeBackProp>(op_name, batch, channels, m, p, 1);
        dim3 block(BLOCK_SIZE, BLOCK_SIZE);
        dim3 grid((p+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);
        dim3 grid_dA((n+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);   
        dim3 grid_dB((p+BLOCK_SIZE-1)/BLOCK_SIZE,(n+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);

        node->inputs = {X};
        node->params.push_back(&W1);
        if (bias) node->params.push_back(&B1);

        node->forward = [=]()
        {   
            bcmm<<<grid, block>>>(X->output, W1.output, node->output,batch,channels, m, n, p, 0, 3, 0, 3);
            //CheckError("MatMul... X*W1 in Linear Layer forward");

            if(bias) 
            {
                BCumAdd<<<(tpb+(unsigned long long)batch*channels*m-1)/tpb, tpb>>>(node->output, B1.output,batch,channels, m, p);
            //CheckError("Add... X*W1+B1 in Linear Layer forward");
            }
            

        };

        node->backward= [=]()
        {
            bcmmABT<<<grid_dA, block>>>(node->grad, W1.output, X->grad, batch,channels, m, p, n,1,3,0,3);
            //CheckError("MatMul... ∂Z*W^T in " + op_name + " backward");

            bcmmATB<<<grid_dB, block>>>(X->output, node->grad, W1.grad, batch,channels, n, m, p,1,3,3,0);
            //CheckError("MatMul... X^T*∂Z in " + op_name + " backward");

            if(bias)
            {
                BCompress<<<out, tpb>>>(node->grad, B1.grad, batch, channels, m, p);
                //CheckError("Compress... Squeeze(∂Z)->∂b in Lineary Layer backward");
            }
        };
        
        node->free = [=](){node->clear();};

        node->serious_free = [=]()
        {
            W1.clear();
            B1.clear();
        };

        node->zero_grad = [=](const bool also_params)
        {
            Zerograd(node);
            if(also_params) Zerograd(W1);
            if(also_params && bias) Zerograd(B1);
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

        node->updateParams = [=](const float lr, const OptimizerType optim, const bool show = false)
        {
            W1.update(lr, optim);
            if(bias) B1.update(lr, optim);
            if(show) {printHeadGPU(W1); printHeadGPU(B1);}
        };
        
        node->param_count = [=](unsigned long long* num_params)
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

LeftLinear::LeftLinear(const int out_, const int in_, const int X3, const str name, const bool bias) : 
in(in_), out(out_), bias(bias), W1(name + " W1",1,1, out_, in_), B1(name + " B1",1,1,1, X3, NORM, bias ? 1 : 0){}
graph LeftLinear::forward(const graph & X)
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
        const int m = W1.dim[2];
        const int n = W1.dim[3];
        const int p = X->dim[3];
        const int tpb = THREADSPERBLOCK;
        auto node = std::make_shared<NodeBackProp>(op_name, batch, channels, m, p, 1);
        dim3 block(BLOCK_SIZE, BLOCK_SIZE);
        dim3 grid   ((p+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);
        dim3 grid_dA((n+BLOCK_SIZE-1)/BLOCK_SIZE,(m+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);   
        dim3 grid_dB((p+BLOCK_SIZE-1)/BLOCK_SIZE,(n+BLOCK_SIZE-1)/BLOCK_SIZE,batch*channels);
        node->inputs = {X};
        node->params.push_back(&W1);
        if (bias) node->params.push_back(&B1);
        node->forward = [=]()
        {   
            bcmm<<<grid, block>>>(W1.output, X->output, node->output,batch,channels, m, n, p, 0, 0, 3, 3);
            //CheckError("MatMul... X*W1 in Linear Layer forward");

            if(bias)  {BCumAdd<<<(tpb+(unsigned long long)batch*channels*m-1)/tpb, tpb>>>(node->output, B1.output,batch,channels, m, p);
                //CheckError("Add... W1 * X +B1 in Linear Layer forward");
            }
        };

        node->backward= [=]()
        {
            bcmmABT<<<grid_dA, block>>>(node->grad, X->output, W1.grad, batch,channels, m, p, n,1,3,3,0);
            bcmmATB<<<grid_dB, block>>>(W1.output, node->grad, X->grad, batch,channels, n, m, p,1,0,3,3);

            if(bias)
            {
                BCompress<<<p, tpb>>>(node->grad, B1.grad, batch, channels, m, p);
                //CheckError("Compress... Squeeze(∂Z)->∂b in Lineary Layer backward");
            }
        };
        
        node->free = [=](){node->clear();};

        node->serious_free = [=]()
        {
            W1.clear();
            B1.clear();
        };

        node->zero_grad = [=](const bool also_params)
        {
            Zerograd(node);
            if(also_params) Zerograd(W1);
            if(also_params && bias) Zerograd(B1);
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

        node->updateParams = [=](const float lr, const OptimizerType optim, const bool show = false)
        {
            W1.update(lr, optim);
            if(bias) B1.update(lr, optim);
            if(show) {printHeadGPU(W1); printHeadGPU(B1);}
        };

        node->param_count = [=](unsigned long long* num_params)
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
void LeftLinear::save(std::ofstream& f) const{W1.save(f); if(bias) B1.save(f);}
void LeftLinear::load(std::ifstream& f) {W1.load(f); if(bias) B1.load(f);}
void LeftLinear::old_save(std::ofstream& f) const{W1.old_save(f); if(bias) B1.old_save(f);}
void LeftLinear::old_load(std::ifstream& f) {W1.old_load(f); if(bias) B1.old_load(f);}


Convolute2D::Convolute2D(int Input, int Output, int C, int D, int stride, int padding, str param) : out(Output), inp(Input), c(C), d(D), pad(padding), 
    stride(stride), name(param),
    W1(name + " Weight ", out, inp, c, d),
    B1(name + " Bias ",     1, out, 1, 1)
{   

}
void Convolute2D::save(std::ofstream& f) const{W1.save(f); B1.save(f);}
void Convolute2D::load(std::ifstream& f){W1.load(f); B1.load(f);}
void Convolute2D::old_save(std::ofstream& f) const{W1.old_save(f); B1.old_save(f);}
void Convolute2D::old_load(std::ifstream& f){W1.old_load(f); B1.old_load(f);}
graph Convolute2D::forward(const graph& X)
{   
    if(X->dim[1] != inp)
    {
        std::cout << "Dimension Mismatch! in "<< name <<": \n"; Dimension(X);
        std::cout << "Actual input (Batch x depth): (" << X->dim[0] << "x" << X->dim[1] <<  ") \n";
        std::cout << "Expected input (Batch x depth): (" << X->dim[0] << "x" << inp <<  ") \n"; std::exit(1);
    }

    if(stride == 0)
    {
        printf("Stride is 0.. Kernel will have float operation (core dumped).. exiting early");
        exit(1);
    }
    
    const int batch = X->dim[0];
    const int a = X->dim[2];  
    const int b = X->dim[3];  
    const int outR = (2 * pad + a - c) / stride + 1;
    const int outC = (2 * pad + b - d) / stride + 1;
    if (outR <= 0 || outC <= 0)
    {
        std::cerr << "Convolute2D: non-positive output dimensions (" << outR << " x " << outC << ")\n";
        std::exit(1);
    }

    dim3 block_fwd(8, 8, 16);
    if (((long long)batch * out + block_fwd.z - 1) / block_fwd.z > 65535 || ((long long)batch * inp + block_fwd.z - 1) / block_fwd.z > 65535)
    {
        std::cerr << "Convolute2D: gridDim.z exceeds 65535\n";
        std::exit(1);
    }

    auto node = std::make_shared<NodeBackProp>(name, batch, out, outR, outC, 1);
    node->inputs = {X};
    node->params.push_back(&W1);
    node->params.push_back(&B1);

    const bool is_3x3 = c == 3 && d == 3 && stride == 1;
    const int tiles_out = batch * ((outR + 3) / 4) * ((outC + 3) / 4);
    const int tiles_inp = batch * ((a + 3) / 4) * ((b + 3) / 4);
    const int quads_out = batch * outR * ((outC + 3) / 4);
    const int quads_inp = batch * ((a + stride - 1) / stride) * (((b + stride - 1) / stride + 3) / 4);
    const int rounds = is_3x3 ? (tiles_out + 5) / 6 : (quads_out + 1) / 2;
    const int blocks = is_3x3 ? ((inp + 15) / 16) * ((out + 31) / 32) : ((inp * c * d + 255) / 256) * ((out + 63) / 64);
    const int splits = std::max(1, std::min(rounds / 16, (96 + blocks - 1) / blocks));
    const int split_size = (rounds + splits - 1) / splits;
    dim3 block_tiled(16, 8);
    dim3 grid_fwd_3x3((tiles_out + 15) / 16, (out + 31) / 32);
    dim3 grid_wgrad_3x3((inp + 15) / 16, (out + 31) / 32, (rounds + split_size - 1) / split_size);
    dim3 grid_igrad_3x3((tiles_inp + 15) / 16, (inp + 31) / 32);
    dim3 grid_fwd_tiled((quads_out + 63) / 64, (out + 63) / 64);
    dim3 grid_wgrad_tiled((inp * c * d + 255) / 256, (out + 63) / 64, (rounds + split_size - 1) / split_size);
    dim3 grid_igrad_tiled((quads_inp + 63) / 64, (inp + 63) / 64, stride * stride);
    node->forward = [=]()
    {
        if(is_3x3) CV2D_3x3<<<grid_fwd_3x3, 288>>>(X->output,W1.output,B1.output,node->output,batch,out,inp,a,b,pad);
        else CV2D_Tiled<<<grid_fwd_tiled, block_tiled>>>(X->output,W1.output,B1.output,node->output,batch,out,inp,a,b,c,d,pad,stride);
    };
    
    node->backward = [=]()
    {
        if(is_3x3)
        {
            GV2D_3x3<<<grid_wgrad_3x3, 288>>>(X->output,node->grad,W1.grad,B1.grad,batch,out,inp,a,b,pad,split_size);
            CV2D_GradInput_3x3<<<grid_igrad_3x3, 288>>>(node->grad,W1.output,X->grad,batch,out,inp,a,b,outR,outC,pad);
        }
        else
        {
            GV2D_Tiled<<<grid_wgrad_tiled, block_tiled>>>(X->output,node->grad,W1.grad,B1.grad,batch,out,inp,a,b,c,d,pad,stride,split_size);
            CV2D_GradInput_Tiled<<<grid_igrad_tiled, block_tiled>>>(node->grad,W1.output,X->grad,batch,out,inp,a,b,c,d,outR,outC,pad,stride);
        }
    };

    node->zero_grad = [=](const bool also_params)
    {
        Zerograd(node);
        if(also_params) Zerograd(W1);
        if(also_params) Zerograd(B1);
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
    
    node->updateParams = [=](const float lr, const OptimizerType optim, const bool show = false)
    {
        W1.update(lr, optim);
        B1.update(lr, optim);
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

Convolute2DT::Convolute2DT(int Input, int Output, int C, int D, int stride, int padding, str param) 
    :out(Output), inp(Input), c(C), d(D), pad(padding), stride(stride), name(param),
    W1(name + " Weight ",  out, inp, c, d), B1(name + " Bias ", 1, out, 1, 1)

{   

}
void Convolute2DT::save(std::ofstream& f) const{W1.save(f); B1.save(f);}
void Convolute2DT::load(std::ifstream& f) {W1.load(f); B1.load(f);}
void Convolute2DT::old_save(std::ofstream& f) const{W1.old_save(f); B1.old_save(f);}
void Convolute2DT::old_load(std::ifstream& f) {W1.old_load(f); B1.old_load(f);}
graph Convolute2DT::forward(const graph& X)
{   
    if(X->dim[1] != inp)
    {
        std::cout << "Dimension Mismatch! in " << name << ": \n";
        Dimension(X);
        std::cout << "Actual input (Batch x depth): (" << X->dim[0] << "x" << X->dim[1] <<  ") \n";
        std::cout << "Expected input (Batch x depth): (" << X->dim[0] << "x" << inp <<  ") \n";
        std::exit(1);
    }

    if(stride == 0)
    {
        printf("Stride is 0.. Kernel will have float operation (core dumped).. exiting early");
        exit(1);
    }
    
    const int batch = X->dim[0];
    const int inp_h = X->dim[2];
    const int inp_w = X->dim[3];
    const int out_h = (inp_h - 1) * stride - 2 * pad + c;
    const int out_w = (inp_w - 1) * stride - 2 * pad + d;
    if (out_h <= 0 || out_w <= 0)
    {
        std::cerr << "Convolute2DT: non-positive output dimensions (" << out_h << " x " << out_w << ")\n";
        std::exit(1);
    }

    dim3 block(8, 8, 16);
    if (((long long)batch * out + block.z - 1) / block.z > 65535 || ((long long)batch * inp + block.z - 1) / block.z > 65535)
    {
        std::cerr << "Convolute2DT: gridDim.z exceeds 65535\n";
        std::exit(1);
    }
    
    auto node = std::make_shared<NodeBackProp>(name, batch, out, out_h, out_w, 1);
    node->inputs = {X};
    node->params.push_back(&W1);
    node->params.push_back(&B1);
    
    const int tpb = THREADSPERBLOCK;
    dim3 grid_fwd((out_w + block.x - 1) / block.x, (out_h + block.y - 1) / block.y,(batch * out + block.z - 1) / block.z);
    dim3 grid_igrad((inp_w + block.x - 1)/block.x,(inp_h + block.y - 1) / block.y, (batch * inp + block.z - 1) / block.z);

    const bool is_2x2 = c == 2 && d == 2 && stride == 2 && pad == 0 && inp_w % 4 == 0;
    const int rounds = (batch * inp_h * inp_w + 7) / 8;
    const int tiles = ((inp + 127) / 128) * ((out + 31) / 32);
    const int splits = std::max(1, std::min(rounds / 16, (96 + tiles - 1) / tiles));
    const int split_size = (rounds + splits - 1) / splits;
    dim3 block_2x2(16, 16, 1);
    dim3 grid_fwd_2x2((batch * inp_h * inp_w + 127) / 128, (out + 31) / 32, 1);
    dim3 grid_wgrad_2x2((inp + 127) / 128, (out + 31) / 32, (rounds + split_size - 1) / split_size);
    dim3 grid_igrad_2x2((batch * inp_h * inp_w + 127) / 128, (inp + 127) / 128, 1);

    node->forward = [=]()
    {
        if(is_2x2) CVT2D_2x2<<<grid_fwd_2x2, block_2x2>>>(X->output, W1.output, B1.output, node->output, batch, out, inp, inp_h, inp_w);
        else CVT2D<<<grid_fwd, block>>>(X->output, W1.output, B1.output, node->output, batch, out, inp, inp_h, inp_w, c, d, pad, stride);
    };

    node->backward = [=]()
    {
        if(is_2x2)
        {
            GVT2D_2x2<<<grid_wgrad_2x2, block_2x2>>>(X->output, node->grad, W1.grad, B1.grad, batch, out, inp, inp_h, inp_w, split_size);
            CVT2D_GradInput_2x2<<<grid_igrad_2x2, block_2x2>>>(node->grad, W1.output, X->grad, batch, out, inp, inp_h, inp_w);
        }
        else
        {
            GVT2D<<<out,tpb>>>(X->output, node->grad, W1.grad, batch, out, inp, inp_h, inp_w, c, d, pad, stride);
            Channel_Squeeze1D<<<out,tpb>>>(node->grad, B1.grad, batch, out, out_h, out_w);
            CVT2D_GradInput<<<grid_igrad, block>>>(node->grad, W1.output, X->grad, batch, out, inp, inp_h, inp_w, c, d, pad, stride);
        }
    };

    node->zero_grad = [=](const bool also_params)
    {
        Zerograd(node);
        if(also_params) Zerograd(W1);
        if(also_params) Zerograd(B1);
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

    node->updateParams = [=](const float lr, const OptimizerType optim, const bool show = false)
    {
        W1.update(lr, optim);
        B1.update(lr, optim);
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

TimeMLPBlock::TimeMLPBlock(const int t_embed_dim, const int t_hidden) : L0(t_embed_dim, t_hidden, "Time MLP L0"), L1(t_hidden, t_hidden, "Time MLP L1") {}

graph TimeMLPBlock::forward(const graph & X)
{
    auto first = L0.forward(X);
    auto activate = GraphOperations::SILU(first); 
    auto node = L1.forward(activate);
    return node;
}

void TimeMLPBlock::save(std::ofstream& f) const{L0.save(f);L1.save(f);}
void TimeMLPBlock::load(std::ifstream& f)      {L0.load(f); L1.load(f);}
void TimeMLPBlock::old_save(std::ofstream& f) const{L0.old_save(f);L1.old_save(f);}
void TimeMLPBlock::old_load(std::ifstream& f)      {L0.old_load(f); L1.old_load(f);}

Multi_Linear_Residual_Block::Multi_Linear_Residual_Block(const int input, const int output, const int num_residuals, const int layers, const int hidden_size): 
input_dim(input), output_dim(output), residuals(num_residuals), hidden_dim(hidden_size), layers(layers)
    {
        sequence.push_back(std::make_unique<Linear>(input, hidden_size, "res_in"));
        for (int i = 0; i < num_residuals * layers; ++i)
            sequence.push_back(std::make_unique<Linear>(hidden_size, hidden_size, "res_" + std::to_string(i)));
        sequence.push_back(std::make_unique<Linear>(hidden_size, output, "res_out"));
    }
void Multi_Linear_Residual_Block::save(std::ofstream& f) const{for(const auto &p : sequence) p->save(f);}
void Multi_Linear_Residual_Block::load(std::ifstream& f){for(auto&p : sequence) p->load(f);}
void Multi_Linear_Residual_Block::old_save(std::ofstream& f) const{for(const auto &p : sequence) p->old_save(f);}
void Multi_Linear_Residual_Block::old_load(std::ifstream& f){for(auto&p : sequence) p->old_load(f);}

void Noise(const graph & input, const float mean, const float std, const str type)
{
    std::random_device rd;
    const uint64_t seed =  ((uint64_t)rd() << 32) | rd();
    const unsigned int tpb = THREADSPERBLOCK;
    const unsigned int bpg = (input->total + tpb-1)/tpb;
    if(type == "gaussian") GaussianNoise<<<bpg,tpb>>>(input->output, mean, std, input->total, seed);
    if(type == "uniform")      UnifNoise<<<bpg,tpb>>>(input->output, mean, std, input->total, seed);
}

