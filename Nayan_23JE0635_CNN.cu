#include <iostream>
#include <vector>
#include <cuda_runtime.h>

using namespace std;

void check_status(cudaError_t stat, const char *fname, int l_num) {
   if (stat != cudaSuccess) {
      cerr << "Device Error: " << cudaGetErrorString(stat) << " " << fname << " " << l_num << endl;
      exit(stat);
   }
}
#define C_CHECK(cmd) check_status(cmd, __FILE__, __LINE__)

__global__ void run_conv_layer(float *src, float *flt, float *dst, int n_bt, int d_in, int d_out, int h_src, int w_src, int f_dim, int h_dst, int w_dst) {
    int b_idx = blockIdx.z;
    int f_idx = blockIdx.y;
    int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    int r = g_idx / w_dst;
    int c = g_idx % w_dst;

    if (b_idx < n_bt && f_idx < d_out && r < h_dst && c < w_dst) {
        float accum = 0.0f;
        for (int ch = 0; ch < d_in; ++ch) {
            for (int kr = 0; kr < f_dim; ++kr) {
                for (int kc = 0; kc < f_dim; ++kc) {
                    int cur_row = r + kr;
                    int cur_col = c + kc;
                    int idx_src = ((b_idx * d_in + ch) * h_src + cur_row) * w_src + cur_col;
                    int idx_flt = ((f_idx * d_in + ch) * f_dim + kr) * f_dim + kc;
                    accum += src[idx_src] * flt[idx_flt];
                }
            }
        }
        int idx_dst = ((b_idx * d_out + f_idx) * h_dst + r) * w_dst + c;
        dst[idx_dst] = accum;
    }
}

__global__ void calc_kernel_grads(float *src, float *grad_in, float *grad_k, int n_bt, int d_in, int d_out, int h_src, int w_src, int f_dim, int h_dst, int w_dst) {
    int f_idx = blockIdx.y;
    int ch_idx = blockIdx.x;
    
    int t_idx = threadIdx.x;
    int kr = t_idx / f_dim;
    int kc = t_idx % f_dim;

    if (f_idx < d_out && ch_idx < d_in && kr < f_dim && kc < f_dim) {
        float sum_g = 0.0f;
        for (int b = 0; b < n_bt; ++b) {
            for (int r = 0; r < h_dst; ++r) {
                for (int c = 0; c < w_dst; ++c) {
                    int cur_row = r + kr;
                    int cur_col = c + kc;
                    
                    int idx_src = ((b * d_in + ch_idx) * h_src + cur_row) * w_src + cur_col;
                    int idx_grad = ((b * d_out + f_idx) * h_dst + r) * w_dst + c;
                    
                    sum_g += src[idx_src] * grad_in[idx_grad];
                }
            }
        }
        int idx_out = ((f_idx * d_in + ch_idx) * f_dim + kr) * f_dim + kc;
        grad_k[idx_out] = sum_g;
    }
}

int main() {
    int batches = 1;
    int chs_in = 1; 
    int img_h = 5;
    int img_w = 5;
    int filter_sz = 3;
    int chs_out = 1;
    
    int map_h = img_h - filter_sz + 1;
    int map_w = img_w - filter_sz + 1;

    size_t sz_inp = batches * chs_in * img_h * img_w * sizeof(float);
    size_t sz_filt = chs_out * chs_in * filter_sz * filter_sz * sizeof(float);
    size_t sz_out = batches * chs_out * map_h * map_w * sizeof(float);

    vector<float> vec_in(batches * chs_in * img_h * img_w, 1.0f);
    vector<float> vec_filt(chs_out * chs_in * filter_sz * filter_sz, 0.5f);
    vector<float> vec_din(batches * chs_out * map_h * map_w, 0.1f);
    vector<float> vec_out(batches * chs_out * map_h * map_w);
    vector<float> vec_dw(chs_out * chs_in * filter_sz * filter_sz);

    cout << "--- Source Data ---" << endl;
    for(int r=0; r<img_h; ++r) {
        for(int c=0; c<img_w; ++c) {
            cout << vec_in[r*img_w + c] << " ";
        }
        cout << endl;
    }

    float *ptr_src, *ptr_filt, *ptr_res, *ptr_din, *ptr_dw;
    C_CHECK(cudaMalloc(&ptr_src, sz_inp));
    C_CHECK(cudaMalloc(&ptr_filt, sz_filt));
    C_CHECK(cudaMalloc(&ptr_res, sz_out));
    C_CHECK(cudaMalloc(&ptr_din, sz_out));
    C_CHECK(cudaMalloc(&ptr_dw, sz_filt));

    C_CHECK(cudaMemcpy(ptr_src, vec_in.data(), sz_inp, cudaMemcpyHostToDevice));
    C_CHECK(cudaMemcpy(ptr_filt, vec_filt.data(), sz_filt, cudaMemcpyHostToDevice));
    C_CHECK(cudaMemcpy(ptr_din, vec_din.data(), sz_out, cudaMemcpyHostToDevice));

    cudaEvent_t ev_start, ev_end;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_end);

    dim3 blk_dim(256);
    dim3 grd_dim((map_h * map_w + 255) / 256, chs_out, batches);
    
    cudaEventRecord(ev_start);
    run_conv_layer<<<grd_dim, blk_dim>>>(ptr_src, ptr_filt, ptr_res, batches, chs_in, chs_out, img_h, img_w, filter_sz, map_h, map_w);
    cudaEventRecord(ev_end);
    cudaEventSynchronize(ev_end);
    
    float dur_ms = 0;
    cudaEventElapsedTime(&dur_ms, ev_start, ev_end);
    cout << "Conv FWD Exec Time: " << dur_ms << " ms" << endl;

    C_CHECK(cudaMemcpy(vec_out.data(), ptr_res, sz_out, cudaMemcpyDeviceToHost));
    
    cout << "--- Forward Results ---" << endl;
    for(int r=0; r<map_h; ++r) {
        for(int c=0; c<map_w; ++c) {
            cout << vec_out[r*map_w + c] << " ";
        }
        cout << endl;
    }

    dim3 blk_bk(filter_sz * filter_sz);
    dim3 grd_bk(chs_in, chs_out);
    
    cudaEventRecord(ev_start);
    calc_kernel_grads<<<grd_bk, blk_bk>>>(ptr_src, ptr_din, ptr_dw, batches, chs_in, chs_out, img_h, img_w, filter_sz, map_h, map_w);
    cudaEventRecord(ev_end);
    cudaEventSynchronize(ev_end);
    
    cudaEventElapsedTime(&dur_ms, ev_start, ev_end);
    cout << "Filter Grad Calc Time: " << dur_ms << " ms" << endl;

    C_CHECK(cudaMemcpy(vec_dw.data(), ptr_dw, sz_filt, cudaMemcpyDeviceToHost));
    
    cout << "--- Incoming Gradients (dY) ---" << endl;
    for(int r=0; r<map_h; ++r) {
        for(int c=0; c<map_w; ++c) {
            cout << vec_din[r*map_w + c] << " ";
        }
        cout << endl;
    }

    cout << "--- Computed Filter Gradients (dW) ---" << endl;
    for(int r=0; r<filter_sz; ++r) {
        for(int c=0; c<filter_sz; ++c) {
            cout << vec_dw[r*filter_sz + c] << " ";
        }
        cout << endl;
    }
    
    cudaFree(ptr_src);
    cudaFree(ptr_filt);
    cudaFree(ptr_res);
    cudaFree(ptr_din);
    cudaFree(ptr_dw);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_end);

    return 0;
}