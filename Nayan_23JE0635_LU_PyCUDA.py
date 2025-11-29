import numpy as np
import pycuda.driver as drv
import pycuda.autoinit
from pycuda.compiler import SourceModule

kern_src = """
__global__ void k_div_col(float *vec, int sz, int p_idx) {
    int t_id = blockIdx.x * blockDim.x + threadIdx.x;
    int cur_r = p_idx + 1 + t_id;
    
    if (cur_r < sz) {
        vec[cur_r * sz + p_idx] /= vec[p_idx * sz + p_idx];
    }
}

__global__ void k_sub_mat(float *vec, int sz, int p_idx) {
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    
    int cur_c = p_idx + 1 + tx;
    int cur_r = p_idx + 1 + ty;
    
    if (cur_r < sz && cur_c < sz) {
        vec[cur_r * sz + cur_c] -= vec[cur_r * sz + p_idx] * vec[p_idx * sz + cur_c];
    }
}
"""

class CudaLu:
    def __init__(self):
        self.prog = SourceModule(kern_src)
        self.op_scale = self.prog.get_function("k_div_col")
        self.op_update = self.prog.get_function("k_sub_mat")

    def run(self, inp_mat):
        dim = inp_mat.shape[0]
        dev_mem = drv.mem_alloc(inp_mat.nbytes)
        drv.memcpy_htod(dev_mem, inp_mat)
        
        t1 = drv.Event()
        t2 = drv.Event()
        
        t1.record()
        
        for i in range(dim - 1):
            rem_len = dim - 1 - i
            b_dim_1 = (256, 1, 1)
            g_dim_1 = ((rem_len + 255) // 256, 1)
            
            self.op_scale(dev_mem, np.int32(dim), np.int32(i), block=b_dim_1, grid=g_dim_1)
            
            b_dim_2 = (16, 16, 1)
            g_dim_2 = ((rem_len + 15) // 16, (rem_len + 15) // 16)
            
            self.op_update(dev_mem, np.int32(dim), np.int32(i), block=b_dim_2, grid=g_dim_2)
            
        t2.record()
        t2.synchronize()
        
        dur = t1.time_till(t2)
        print(f"Device Time: {dur:.4f} ms")
        
        out_host = np.empty_like(inp_mat)
        drv.memcpy_dtoh(out_host, dev_mem)
        return out_host

if __name__ == "__main__":
    Size = 4
    print(f"Processing Matrix Size: {Size}x{Size}")
    
    raw_data = np.array([
        [6.0, 2.0, 1.0, 0.5],
        [2.0, 7.0, 3.0, 1.0],
        [1.0, 3.0, 9.0, 2.0],
        [0.5, 1.0, 2.0, 8.0]
    ], dtype=np.float32)
    
    proc_mat = raw_data.copy()
    
    print("Source:")
    for r in range(Size):
        line = " ".join([f"{v:8.4f}" for v in proc_mat[r]])
        print(line)
    
    solver = CudaLu()
    res_flat = solver.run(proc_mat)
    
    low_part = np.tril(res_flat, -1) + np.eye(Size)
    up_part = np.triu(res_flat)

    print("\nResult L:")
    for r in range(Size):
        line = " ".join([f"{v:8.4f}" for v in low_part[r]])
        print(line)

    print("\nResult U:")
    for r in range(Size):
        line = " ".join([f"{v:8.4f}" for v in up_part[r]])
        print(line)
        
    check_prod = np.dot(low_part, up_part)
    diff_val = np.max(np.abs(raw_data - check_prod))
    print(f"\nVerification Diff: {diff_val:.6f}")