#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <cmath>
#include <iomanip>

using namespace std;

#define SAFE_CALL(x) \
    { \
        cudaError_t err = x; \
        if (err != cudaSuccess) { \
            cerr << "CUDA Failure: " << cudaGetErrorString(err) << " " << __LINE__ << endl; \
            exit(1); \
        } \
    }

__global__ void compute_sq_mag(float *mat, int dim, int col_idx, float *out_val) {
    int t_id = threadIdx.x;
    float acc = 0.0f;
    for (int r = t_id; r < dim; r += blockDim.x) {
        float val = mat[r * dim + col_idx];
        acc += val * val;
    }
    
    __shared__ float s_data[256];
    s_data[t_id] = acc;
    __syncthreads();
    
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (t_id < offset) s_data[t_id] += s_data[t_id + offset];
        __syncthreads();
    }
    
    if (t_id == 0) *out_val = s_data[0];
}

__global__ void apply_norm(float *mat, int dim, int col_idx, float *sq_ptr) {
    int g_id = blockIdx.x * blockDim.x + threadIdx.x;
    float mag = sqrtf(*sq_ptr);
    if (g_id < dim) {
        mat[g_id * dim + col_idx] /= mag;
    }
}

__global__ void compute_projection(float *mat, int dim, int piv, float *res_vec) {
    int target = piv + 1 + blockIdx.x;
    int t_id = threadIdx.x;
    
    if (target < dim) {
        float acc = 0.0f;
        for (int r = t_id; r < dim; r += blockDim.x) {
            acc += mat[r * dim + piv] * mat[r * dim + target];
        }
        
        __shared__ float s_data[256];
        s_data[t_id] = acc;
        __syncthreads();
        
        for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
            if (t_id < offset) s_data[t_id] += s_data[t_id + offset];
            __syncthreads();
        }
        
        if (t_id == 0) res_vec[target] = s_data[0];
    }
}

__global__ void subtract_projection(float *mat, int dim, int piv, float *res_vec) {
    int target = piv + 1 + blockIdx.x;
    int t_id = threadIdx.x;
    
    if (target < dim) {
        float scalar = res_vec[target];
        for (int r = t_id; r < dim; r += blockDim.x) {
            mat[r * dim + target] -= scalar * mat[r * dim + piv];
        }
    }
}

void run_qr_device(float *ptr_mat, int dim, float *r_out) {
    float *ptr_sq, *ptr_vec;
    SAFE_CALL(cudaMalloc(&ptr_sq, sizeof(float)));
    SAFE_CALL(cudaMalloc(&ptr_vec, dim * sizeof(float)));

    for (int k = 0; k < dim; ++k) {
        compute_sq_mag<<<1, 256>>>(ptr_mat, dim, k, ptr_sq);
        cudaDeviceSynchronize();
        
        float val_sq;
        SAFE_CALL(cudaMemcpy(&val_sq, ptr_sq, sizeof(float), cudaMemcpyDeviceToHost));
        r_out[k * dim + k] = sqrtf(val_sq);
        
        apply_norm<<<(dim + 255) / 256, 256>>>(ptr_mat, dim, k, ptr_sq);
        cudaDeviceSynchronize();
        
        if (k < dim - 1) {
            int rem = dim - 1 - k;
            
            compute_projection<<<rem, 256>>>(ptr_mat, dim, k, ptr_vec);
            cudaDeviceSynchronize();
            
            vector<float> tmp_vec(dim);
            SAFE_CALL(cudaMemcpy(tmp_vec.data(), ptr_vec, dim * sizeof(float), cudaMemcpyDeviceToHost));
            for(int j = k + 1; j < dim; ++j) {
                r_out[k * dim + j] = tmp_vec[j];
            }
            
            subtract_projection<<<rem, 256>>>(ptr_mat, dim, k, ptr_vec);
            cudaDeviceSynchronize();
        }
    }
    
    cudaFree(ptr_sq);
    cudaFree(ptr_vec);
}

int main() {
    int matrix_dim = 4;
    size_t bytes = matrix_dim * matrix_dim * sizeof(float);
    
    vector<float> host_mat(matrix_dim * matrix_dim);
    vector<float> ref_mat(matrix_dim * matrix_dim);
    
    float raw_vals[] = {
        2.0f, 0.5f, 1.0f, 0.0f,
        0.5f, 2.0f, 1.0f, 0.0f,
        1.0f, 1.0f, 2.0f, 0.5f,
        0.0f, 0.5f, 0.5f, 2.0f
    };

    for (int i = 0; i < matrix_dim * matrix_dim; ++i) {
        host_mat[i] = raw_vals[i];
        ref_mat[i] = raw_vals[i];
    }

    cout << "--- Source Matrix ---" << endl;
    for (int i = 0; i < matrix_dim; ++i) {
        for (int j = 0; j < matrix_dim; ++j) {
            cout << setw(8) << fixed << setprecision(4) << host_mat[i * matrix_dim + j] << " ";
        }
        cout << endl;
    }

    float *dev_mat;
    SAFE_CALL(cudaMalloc(&dev_mat, bytes));
    SAFE_CALL(cudaMemcpy(dev_mat, host_mat.data(), bytes, cudaMemcpyHostToDevice));
    
    vector<float> res_r(matrix_dim * matrix_dim, 0.0f);
    
    cudaEvent_t ev_start, ev_stop;
    SAFE_CALL(cudaEventCreate(&ev_start));
    SAFE_CALL(cudaEventCreate(&ev_stop));

    cout << "Executing Device QR (Size=" << matrix_dim << ")..." << endl;

    SAFE_CALL(cudaEventRecord(ev_start));
    run_qr_device(dev_mat, matrix_dim, res_r.data());
    SAFE_CALL(cudaEventRecord(ev_stop));
    SAFE_CALL(cudaEventSynchronize(ev_stop));
    
    float dur_ms = 0;
    SAFE_CALL(cudaEventElapsedTime(&dur_ms, ev_start, ev_stop));
    cout << "Duration: " << dur_ms << " ms" << endl;
    
    SAFE_CALL(cudaMemcpy(host_mat.data(), dev_mat, bytes, cudaMemcpyDeviceToHost));
    
    cout << "--- Q Component ---" << endl;
    for (int i = 0; i < matrix_dim; ++i) {
        for (int j = 0; j < matrix_dim; ++j) {
            cout << setw(8) << fixed << setprecision(4) << host_mat[i * matrix_dim + j] << " ";
        }
        cout << endl;
    }

    cout << "--- R Component ---" << endl;
    for (int i = 0; i < matrix_dim; ++i) {
        for (int j = 0; j < matrix_dim; ++j) {
            cout << setw(8) << fixed << setprecision(4) << res_r[i * matrix_dim + j] << " ";
        }
        cout << endl;
    }
    
    float max_diff = 0.0f;
    for (int i = 0; i < matrix_dim; ++i) {
        for (int j = 0; j < matrix_dim; ++j) {
            float dot = 0.0f;
            for (int k = 0; k < matrix_dim; ++k) {
                dot += host_mat[i * matrix_dim + k] * res_r[k * matrix_dim + j];
            }
            float delta = abs(dot - ref_mat[i * matrix_dim + j]);
            if (delta > max_diff) max_diff = delta;
        }
    }
    cout << "\nCheck Error (A - Q*R): " << max_diff << endl;
    
    cudaFree(dev_mat);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    
    return 0;
}