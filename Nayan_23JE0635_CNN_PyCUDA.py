import numpy as np
import pycuda.driver as drv
import pycuda.autoinit
from pycuda.compiler import SourceModule
import tensorflow as tf
import time

cuda_src = """
#include <math.h>

__global__ void k_conv(float *inp, float *ker, float *out, int num_b, int ch_in, int ch_out, int h_in, int w_in, int k_dim, int h_res, int w_res) {
    int b_idx = blockIdx.z;
    int ch_idx = blockIdx.y;
    int r_idx = blockIdx.x / w_res;
    int c_idx = blockIdx.x % w_res;

    if (b_idx < num_b && ch_idx < ch_out && r_idx < h_res && c_idx < w_res) {
        float accum = 0.0f;
        for (int ci = 0; ci < ch_in; ++ci) {
            for (int kr = 0; kr < k_dim; ++kr) {
                for (int kc = 0; kc < k_dim; ++kc) {
                    int cur_r = r_idx + kr;
                    int cur_c = c_idx + kc;
                    if (cur_r >= 0 && cur_r < h_in && cur_c >= 0 && cur_c < w_in) {
                        int map_loc = ((b_idx * ch_in + ci) * h_in + cur_r) * w_in + cur_c;
                        int ker_loc = ((ch_idx * ch_in + ci) * k_dim + kr) * k_dim + kc;
                        accum += inp[map_loc] * ker[ker_loc];
                    }
                }
            }
        }
        int res_loc = ((b_idx * ch_out + ch_idx) * h_res + r_idx) * w_res + c_idx;
        out[res_loc] = accum;
    }
}

__global__ void k_rect(float *vals, int limit) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < limit) vals[tid] = fmaxf(0.0f, vals[tid]);
}

__global__ void k_subsample(float *src, float *dst, int *locs, int n_b, int n_c, int h_orig, int w_orig, int h_targ, int w_targ, int sz) {
    int g_id = blockIdx.x * blockDim.x + threadIdx.x;
    int vol = n_b * n_c * h_targ * w_targ;

    if (g_id < vol) {
        int c_id = (g_id / (w_targ * h_targ)) % n_c;
        int b_id = g_id / (w_targ * h_targ * n_c);
        int w_pos = g_id % w_targ;
        int h_pos = (g_id / w_targ) % h_targ;

        int r_start = h_pos * sz;
        int c_start = w_pos * sz;
        int r_stop = min(r_start + sz, h_orig);
        int c_stop = min(c_start + sz, w_orig);

        float max_val = -1e30f;
        int max_idx = -1;

        for (int r = r_start; r < r_stop; ++r) {
            for (int c = c_start; c < c_stop; ++c) {
                int flat_idx = ((b_id * n_c + c_id) * h_orig + r) * w_orig + c;
                float tmp = src[flat_idx];
                if (tmp > max_val) {
                    max_val = tmp;
                    max_idx = flat_idx;
                }
            }
        }
        dst[g_id] = max_val;
        locs[g_id] = max_idx;
    }
}

__global__ void k_dense_pass(float *vec_in, float *mat_w, float *vec_b, float *vec_out, int n_batch, int d_in, int d_out) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (r < n_batch && c < d_out) {
        float s = 0.0f;
        for (int k = 0; k < d_in; ++k) {
            s += vec_in[r * d_in + k] * mat_w[k * d_out + c];
        }
        vec_out[r * d_out + c] = s + vec_b[c];
    }
}

__global__ void k_sig(float *arr, int len) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < len) arr[x] = 1.0f / (1.0f + expf(-arr[x]));
}

__global__ void k_dense_grad_w(float *act_in, float *delta, float *grad_w, int n_batch, int d_in, int d_out) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (r < d_in && c < d_out) {
        float agg = 0.0f;
        for (int i = 0; i < n_batch; ++i) {
            agg += act_in[i * d_in + r] * delta[i * d_out + c];
        }
        grad_w[r * d_out + c] = agg;
    }
}

__global__ void k_dense_grad_b(float *delta, float *grad_b, int n_batch, int d_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < d_out) {
        float agg = 0.0f;
        for (int i = 0; i < n_batch; ++i) {
            agg += delta[i * d_out + idx];
        }
        grad_b[idx] = agg;
    }
}
"""

class GpuNet:
    def __init__(self):
        self.prog = SourceModule(cuda_src)
        self.op_conv = self.prog.get_function("k_conv")
        self.op_act = self.prog.get_function("k_rect")
        self.op_pool = self.prog.get_function("k_subsample")
        self.op_dense = self.prog.get_function("k_dense_pass")
        self.op_sig = self.prog.get_function("k_sig")
        self.op_dw = self.prog.get_function("k_dense_grad_w")
        self.op_db = self.prog.get_function("k_dense_grad_b")

    def run_training(self, raw_x, raw_y, iterations=1, chunk_size=32, step_size=0.01):
        print("Initializing Logic...")
        cnt, rows, cols, chs = raw_x.shape
        f_size = 3
        num_filters = 4
        
        h_feat = rows - f_size + 1
        w_feat = cols - f_size + 1
        h_sub = h_feat // 2
        w_sub = w_feat // 2
        
        flat_dim = num_filters * h_sub * w_sub
        
        filt_vals = np.random.randn(num_filters, chs, f_size, f_size).astype(np.float32) * 0.1
        dense_w = np.random.randn(flat_dim, 1).astype(np.float32) * 0.1
        dense_b = np.zeros(1).astype(np.float32)

        gpu_filt = drv.mem_alloc(filt_vals.nbytes)
        drv.memcpy_htod(gpu_filt, filt_vals)
        
        gpu_dense_w = drv.mem_alloc(dense_w.nbytes)
        drv.memcpy_htod(gpu_dense_w, dense_w)
        
        gpu_dense_b = drv.mem_alloc(dense_b.nbytes)
        drv.memcpy_htod(gpu_dense_b, dense_b)

        for it in range(iterations):
            start_t = time.time()
            sum_err = 0
            hits = 0
            count_processed = 0
            num_chunks = cnt // chunk_size
            
            for step in range(num_chunks):
                p1 = step * chunk_size
                p2 = p1 + chunk_size
                
                batch_x = raw_x[p1:p2].astype(np.float32).transpose(0, 3, 1, 2).copy()
                batch_y = raw_y[p1:p2].astype(np.float32).reshape(-1, 1)
                
                gpu_in = drv.mem_alloc(batch_x.nbytes)
                drv.memcpy_htod(gpu_in, batch_x)
                
                gpu_maps = drv.mem_alloc(chunk_size * num_filters * h_feat * w_feat * 4)
                self.op_conv(gpu_in, gpu_filt, gpu_maps, 
                          np.int32(chunk_size), np.int32(chs), np.int32(num_filters),
                          np.int32(rows), np.int32(cols), np.int32(f_size),
                          np.int32(h_feat), np.int32(w_feat),
                          block=(1, 1, 1), grid=(h_feat * w_feat, num_filters, chunk_size))
                
                total_pts = chunk_size * num_filters * h_feat * w_feat
                self.op_act(gpu_maps, np.int32(total_pts), block=(256, 1, 1), grid=((total_pts + 255)//256, 1))
                
                gpu_subs = drv.mem_alloc(chunk_size * num_filters * h_sub * w_sub * 4)
                gpu_indices = drv.mem_alloc(chunk_size * num_filters * h_sub * w_sub * 4)
                total_sub = chunk_size * num_filters * h_sub * w_sub
                
                self.op_pool(gpu_maps, gpu_subs, gpu_indices,
                          np.int32(chunk_size), np.int32(num_filters),
                          np.int32(h_feat), np.int32(w_feat),
                          np.int32(h_sub), np.int32(w_sub), np.int32(2),
                          block=(256, 1, 1), grid=((total_sub + 255)//256, 1))

                gpu_final = drv.mem_alloc(chunk_size * 4)
                self.op_dense(gpu_subs, gpu_dense_w, gpu_dense_b, gpu_final,
                        np.int32(chunk_size), np.int32(flat_dim), np.int32(1),
                        block=(1, 1, 1), grid=(1, chunk_size))
                
                self.op_sig(gpu_final, np.int32(chunk_size), block=(1, 1, 1), grid=(1, chunk_size))
                
                res_host = np.zeros((chunk_size, 1), dtype=np.float32)
                drv.memcpy_dtoh(res_host, gpu_final)
                
                guesses = (res_host > 0.5).astype(np.float32)
                hits += np.sum(guesses == batch_y)
                count_processed += chunk_size
                
                res_host = np.clip(res_host, 1e-7, 1.0 - 1e-7)
                cost = -np.mean(batch_y * np.log(res_host) + (1 - batch_y) * np.log(1 - res_host))
                sum_err += cost

                err_diff = (res_host - batch_y) / chunk_size
                gpu_err = drv.mem_alloc(err_diff.nbytes)
                drv.memcpy_htod(gpu_err, err_diff)
                
                gpu_d_w = drv.mem_alloc(dense_w.nbytes)
                gpu_d_b = drv.mem_alloc(dense_b.nbytes)
                
                self.op_dw(gpu_subs, gpu_err, gpu_d_w,
                           np.int32(chunk_size), np.int32(flat_dim), np.int32(1),
                           block=(1, 16, 1), grid=(1, (flat_dim + 15)//16))
                           
                self.op_db(gpu_err, gpu_d_b, np.int32(chunk_size), np.int32(1), block=(1,1,1), grid=(1,1))
                
                delta_w = np.zeros_like(dense_w)
                delta_b = np.zeros_like(dense_b)
                drv.memcpy_dtoh(delta_w, gpu_d_w)
                drv.memcpy_dtoh(delta_b, gpu_d_b)
                
                dense_w -= step_size * delta_w
                dense_b -= step_size * delta_b
                
                drv.memcpy_htod(gpu_dense_w, dense_w)
                drv.memcpy_htod(gpu_dense_b, dense_b)
                
            mean_cost = sum_err / num_chunks
            acc = hits / count_processed * 100.0
            print(f"Cycle {it+1}/{iterations}, Error: {mean_cost:.4f}, Score: {acc:.2f}%, Duration: {time.time()-start_t:.2f}s")
        
        print(f"Execution finished.")
        print(f"Final Error: {mean_cost:.4f}")
        print(f"Final Score: {acc:.2f}%")
        
        val_lbl = batch_y[0, 0]
        val_prob = res_host[0, 0]
        val_cls = 1.0 if val_prob > 0.5 else 0.0
        
        vis_img = batch_x[0, 0]
        
        print(f"\nVisual Check (28x28):")
        
        for r in range(28):
            line = ""
            for c in range(28):
                if vis_img[r, c] > 0.5:
                    line += "# "
                else:
                    line += "  "
            print(line)

        print(f"\nActual: {val_lbl}")
        print(f"Computed Prob: {val_prob:.4f}")
        print(f"Decision: {val_cls}")

def fetch_data():
    print("Acquiring Dataset...")
    (x_data, y_data), _ = tf.keras.datasets.mnist.load_data()
    keeper = np.isin(y_data, [0, 1])
    x_data = x_data[keeper].astype(np.float32) / 255.0
    x_data = np.expand_dims(x_data, -1)
    y_data = y_data[keeper]
    print(f"Total Vectors: {len(x_data)}")
    return x_data, y_data

if __name__ == "__main__":
    inputs, targets = fetch_data()
    engine = GpuNet()
    engine.run_training(inputs, targets, iterations=2, chunk_size=64)