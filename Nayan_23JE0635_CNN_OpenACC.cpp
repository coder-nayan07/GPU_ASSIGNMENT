#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <openacc.h>

using namespace std;

int main() {
    int batch_cnt = 1;
    int feats_in = 1;
    int map_h = 5;
    int map_w = 5;
    int ker_size = 3;
    int feats_out = 1;

    int map_h_out = map_h - ker_size + 1;
    int map_w_out = map_w - ker_size + 1;

    int sz_src = batch_cnt * feats_in * map_h * map_w;
    int sz_w = feats_out * feats_in * ker_size * ker_size;
    int sz_dst = batch_cnt * feats_out * map_h_out * map_w_out;

    vector<float> src_vec(sz_src, 1.0f);
    vector<float> w_vec(sz_w, 0.5f);
    vector<float> dst_vec(sz_dst);
    vector<float> dy_vec(sz_dst, 0.1f);
    vector<float> dw_vec(sz_w);

    float *p_src = src_vec.data();
    float *p_w = w_vec.data();
    float *p_dst = dst_vec.data();
    float *p_dy = dy_vec.data();
    float *p_dw = dw_vec.data();

    cout << "Source Matrix:" << endl;
    for (int r = 0; r < map_h; ++r) {
        for (int c = 0; c < map_w; ++c) {
            cout << src_vec[r * map_w + c] << " ";
        }
        cout << endl;
    }

    cout << "Initializing Device..." << endl;
    
    #pragma acc parallel loop
    for(int x = 0; x < 10; ++x) {
        p_dst[0] = 0.0f;
    }

    auto t1 = chrono::high_resolution_clock::now();

    #pragma acc data copyin(p_src[0:sz_src], p_w[0:sz_w]) copyout(p_dst[0:sz_dst])
    {
        #pragma acc parallel loop collapse(3)
        for (int b = 0; b < batch_cnt; ++b) {
            for (int fo = 0; fo < feats_out; ++fo) {
                for (int h = 0; h < map_h_out; ++h) {
                    #pragma acc loop vector
                    for (int w = 0; w < map_w_out; ++w) {
                        float val = 0.0f;
                        for (int fi = 0; fi < feats_in; ++fi) {
                            for (int kh = 0; kh < ker_size; ++kh) {
                                for (int kw = 0; kw < ker_size; ++kw) {
                                    int cur_h = h + kh;
                                    int cur_w = w + kw;
                                    int idx_src = ((b * feats_in + fi) * map_h + cur_h) * map_w + cur_w;
                                    int idx_w = ((fo * feats_in + fi) * ker_size + kh) * ker_size + kw;
                                    val += p_src[idx_src] * p_w[idx_w];
                                }
                            }
                        }
                        int idx_dst = ((b * feats_out + fo) * map_h_out + h) * map_w_out + w;
                        p_dst[idx_dst] = val;
                    }
                }
            }
        }
    }

    auto t2 = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> dur_fwd = t2 - t1;
    cout << "FWD Time: " << dur_fwd.count() << " ms" << endl;

    cout << "Result Map:" << endl;
    for (int r = 0; r < map_h_out; ++r) {
        for (int c = 0; c < map_w_out; ++c) {
            cout << dst_vec[r * map_w_out + c] << " ";
        }
        cout << endl;
    }

    auto t3 = chrono::high_resolution_clock::now();

    #pragma acc data copyin(p_src[0:sz_src], p_dy[0:sz_dst]) copyout(p_dw[0:sz_w])
    {
        #pragma acc parallel loop collapse(2)
        for (int fo = 0; fo < feats_out; ++fo) {
            for (int fi = 0; fi < feats_in; ++fi) {
                #pragma acc loop worker
                for (int kh = 0; kh < ker_size; ++kh) {
                    #pragma acc loop vector
                    for (int kw = 0; kw < ker_size; ++kw) {
                        float val = 0.0f;
                        for (int b = 0; b < batch_cnt; ++b) {
                            for (int h = 0; h < map_h_out; ++h) {
                                for (int w = 0; w < map_w_out; ++w) {
                                    int cur_h = h + kh;
                                    int cur_w = w + kw;
                                    int idx_src = ((b * feats_in + fi) * map_h + cur_h) * map_w + cur_w;
                                    int idx_dy = ((b * feats_out + fo) * map_h_out + h) * map_w_out + w;
                                    val += p_src[idx_src] * p_dy[idx_dy];
                                }
                            }
                        }
                        int idx_dw = ((fo * feats_in + fi) * ker_size + kh) * ker_size + kw;
                        p_dw[idx_dw] = val;
                    }
                }
            }
        }
    }

    auto t4 = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> dur_bwd = t4 - t3;
    cout << "BWD Time: " << dur_bwd.count() << " ms" << endl;

    cout << "Gradient In:" << endl;
    for (int r = 0; r < map_h_out; ++r) {
        for (int c = 0; c < map_w_out; ++c) {
            cout << dy_vec[r * map_w_out + c] << " ";
        }
        cout << endl;
    }

    cout << "Gradient Kernel Out:" << endl;
    for (int r = 0; r < ker_size; ++r) {
        for (int c = 0; c < ker_size; ++c) {
            cout << dw_vec[r * ker_size + c] << " ";
        }
        cout << endl;
    }

    return 0;
}