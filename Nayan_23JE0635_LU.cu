#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <iomanip>
#include <cmath>

using namespace std;

#define CUDA_TRY(cmd) \
    { \
        cudaError_t res = cmd; \
        if (res != cudaSuccess) { \
            cerr << "Dev Err: " << cudaGetErrorString(res) << " line " << __LINE__ << endl; \
            exit(1); \
        } \
    }

__global__ void k_norm_col(float *arr, int len, int piv) {
    int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row_idx = piv + 1 + t_idx;
    
    if (row_idx < len) {
        arr[row_idx * len + piv] /= arr[piv * len + piv];
    }
}

__global__ void k_sub_outer(float *arr, int len, int piv) {
    int col_idx = piv + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    int row_idx = piv + 1 + blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row_idx < len && col_idx < len) {
        arr[row_idx * len + col_idx] -= arr[row_idx * len + piv] * arr[piv * len + col_idx];
    }
}

void run_device_lu(float *ptr_g, int sz) {
    for (int p = 0; p < sz - 1; ++p) {
        int rem = sz - 1 - p;
        k_norm_col<<<(rem + 255) / 256, 256>>>(ptr_g, sz, p);
        cudaDeviceSynchronize();

        dim3 b_dim(16, 16);
        int sub_sz = sz - 1 - p;
        dim3 g_dim((sub_sz + 15) / 16, (sub_sz + 15) / 16);
        k_sub_outer<<<g_dim, b_dim>>>(ptr_g, sz, p);
        cudaDeviceSynchronize();
    }
}

int main() {
    int dim_sz = 4;
    size_t bytes = dim_sz * dim_sz * sizeof(float);
    
    vector<float> vec_host(dim_sz * dim_sz);
    float raw_input[] = {
        6.0f, 2.0f, 1.0f, 0.5f,
        2.0f, 7.0f, 3.0f, 1.0f,
        1.0f, 3.0f, 9.0f, 2.0f,
        0.5f, 1.0f, 2.0f, 8.0f
    };
    for (int x = 0; x < dim_sz * dim_sz; ++x) vec_host[x] = raw_input[x];

    cout << "--- Input Data ---" << endl;
    for (int r = 0; r < dim_sz; ++r) {
        for (int c = 0; c < dim_sz; ++c) {
            cout << setw(8) << fixed << setprecision(4) << vec_host[r * dim_sz + c] << " ";
        }
        cout << endl;
    }

    float *ptr_gpu;
    CUDA_TRY(cudaMalloc(&ptr_gpu, bytes));
    CUDA_TRY(cudaMemcpy(ptr_gpu, vec_host.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t ev_start, ev_stop;
    CUDA_TRY(cudaEventCreate(&ev_start));
    CUDA_TRY(cudaEventCreate(&ev_stop));

    cout << "Starting Factorization (Size=" << dim_sz << ")..." << endl;

    CUDA_TRY(cudaEventRecord(ev_start));
    run_device_lu(ptr_gpu, dim_sz);
    CUDA_TRY(cudaEventRecord(ev_stop));
    CUDA_TRY(cudaEventSynchronize(ev_stop));

    float dur_ms = 0;
    CUDA_TRY(cudaEventElapsedTime(&dur_ms, ev_start, ev_stop));
    cout << "Elapsed: " << dur_ms << " ms" << endl;

    CUDA_TRY(cudaMemcpy(vec_host.data(), ptr_gpu, bytes, cudaMemcpyDeviceToHost));
    
    cout << "\nL Component:" << endl;
    
    vector<float> l_mat(dim_sz * dim_sz, 0.0f);
    vector<float> u_mat(dim_sz * dim_sz, 0.0f);

    for (int r = 0; r < dim_sz; ++r) {
        for (int c = 0; c < dim_sz; ++c) {
            float v = (r == c) ? 1.0f : ((r > c) ? vec_host[r * dim_sz + c] : 0.0f);
            l_mat[r * dim_sz + c] = v;
            cout << setw(8) << fixed << setprecision(4) << v << " ";
        }
        cout << endl;
    }

    cout << "\nU Component:" << endl;
    for (int r = 0; r < dim_sz; ++r) {
        for (int c = 0; c < dim_sz; ++c) {
            float v = (r <= c) ? vec_host[r * dim_sz + c] : 0.0f;
            u_mat[r * dim_sz + c] = v;
            cout << setw(8) << fixed << setprecision(4) << v << " ";
        }
        cout << endl;
    }

    float err_max = 0.0f;
    for(int r = 0; r < dim_sz; ++r) {
        for(int c = 0; c < dim_sz; ++c) {
            float dot = 0.0f;
            for(int k = 0; k < dim_sz; ++k) {
                dot += l_mat[r * dim_sz + k] * u_mat[k * dim_sz + c];
            }
            float delta = abs(dot - raw_input[r * dim_sz + c]);
            if(delta > err_max) err_max = delta;
        }
    }
    cout << "\nCheck Diff: " << err_max << endl;
    
    cudaFree(ptr_gpu);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    
    return 0;
}