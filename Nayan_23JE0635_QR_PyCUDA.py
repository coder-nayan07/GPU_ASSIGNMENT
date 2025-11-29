import numpy as np
import pycuda.driver as drv
import pycuda.autoinit
from pycuda.compiler import SourceModule

src_gpu = """
__global__ void k_get_sq_len(float *mat, int dim, int col, float *out_val) {
    int tid = threadIdx.x;
    float accum = 0.0f;
    for (int r = tid; r < dim; r += blockDim.x) {
        accum += mat[r * dim + col] * mat[r * dim + col];
    }
    
    __shared__ float buff[256];
    buff[tid] = accum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) buff[tid] += buff[tid + s];
        __syncthreads();
    }
    
    if (tid == 0) *out_val = buff[0];
}

__global__ void k_normalize(float *mat, int dim, int col, float *sq_len_ptr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float mag = sqrtf(*sq_len_ptr);
    if (idx < dim) {
        mat[idx * dim + col] /= mag;
    }
}

__global__ void k_dot_prod(float *mat, int dim, int piv, float *res_vec) {
    int target_col = piv + 1 + blockIdx.x; 
    int tid = threadIdx.x;
    
    if (target_col < dim) {
        float dot = 0.0f;
        for (int r = tid; r < dim; r += blockDim.x) {
            dot += mat[r * dim + piv] * mat[r * dim + target_col];
        }
        
        __shared__ float cache[256];
        cache[tid] = dot;
        __syncthreads();
        
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) cache[tid] += cache[tid + s];
            __syncthreads();
        }
        
        if (tid == 0) res_vec[target_col] = cache[0];
    }
}

__global__ void k_sub_proj(float *mat, int dim, int piv, float *res_vec) {
    int target_col = piv + 1 + blockIdx.x;
    int tid = threadIdx.x;
    
    if (target_col < dim) {
        float factor = res_vec[target_col];
        for (int r = tid; r < dim; r += blockDim.x) {
            mat[r * dim + target_col] -= factor * mat[r * dim + piv];
        }
    }
}
"""

class CudaQr:
    def __init__(self):
        self.prog = SourceModule(src_gpu)
        self.op_len = self.prog.get_function("k_get_sq_len")
        self.op_norm = self.prog.get_function("k_normalize")
        self.op_dot = self.prog.get_function("k_dot_prod")
        self.op_update = self.prog.get_function("k_sub_proj")

    def run(self, input_mat):
        sz = input_mat.shape[0]
        dev_mat = drv.mem_alloc(input_mat.nbytes)
        drv.memcpy_htod(dev_mat, input_mat)
        
        dev_single = drv.mem_alloc(4) 
        dev_r_row = drv.mem_alloc(sz * 4)
        
        r_mat_host = np.zeros((sz, sz), dtype=np.float32)
        
        t_start = drv.Event()
        t_end = drv.Event()
        t_start.record()
        
        for i in range(sz):
            self.op_len(dev_mat, np.int32(sz), np.int32(i), dev_single, block=(256,1,1), grid=(1,1))
            
            host_sq = np.zeros(1, dtype=np.float32)
            drv.memcpy_dtoh(host_sq, dev_single)
            r_mat_host[i, i] = np.sqrt(host_sq[0])
            
            g_dim = ((sz + 255) // 256, 1)
            self.op_norm(dev_mat, np.int32(sz), np.int32(i), dev_single, block=(256,1,1), grid=g_dim)
            
            if i < sz - 1:
                rem_cols = sz - 1 - i
                self.op_dot(dev_mat, np.int32(sz), np.int32(i), dev_r_row, block=(256,1,1), grid=(rem_cols, 1))
                
                tmp_row = np.zeros(sz, dtype=np.float32)
                drv.memcpy_dtoh(tmp_row, dev_r_row)
                r_mat_host[i, i+1:] = tmp_row[i+1:]
                
                self.op_update(dev_mat, np.int32(sz), np.int32(i), dev_r_row, block=(256,1,1), grid=(rem_cols, 1))
                
        t_end.record()
        t_end.synchronize()
        print(f"Device Duration: {t_start.time_till(t_end):.4f} ms")
        
        q_res = np.empty_like(input_mat)
        drv.memcpy_dtoh(q_res, dev_mat)
        return q_res, r_mat_host

if __name__ == "__main__":
    Dim = 4
    print(f"Matrix Size: {Dim}x{Dim}")
    
    raw_data = np.array([
        [2.0, 0.5, 1.0, 0.0],
        [0.5, 2.0, 1.0, 0.0],
        [1.0, 1.0, 2.0, 0.5],
        [0.0, 0.5, 0.5, 2.0]
    ], dtype=np.float32)
    
    src_a = raw_data.copy()
    
    print("Initial Matrix:")
    for r in range(Dim):
        line = " ".join([f"{v:8.4f}" for v in src_a[r]])
        print(line)
    
    solver = CudaQr()
    mat_q, mat_r = solver.run(src_a)
    
    print("\nResult Q:")
    for r in range(Dim):
        line = " ".join([f"{v:8.4f}" for v in mat_q[r]])
        print(line)

    print("\nResult R:")
    for r in range(Dim):
        line = " ".join([f"{v:8.4f}" for v in mat_r[r]])
        print(line)
        
    check = np.dot(mat_q, mat_r)
    diff = np.max(np.abs(raw_data - check))
    print(f"\nVerification Diff: {diff:.6f}")