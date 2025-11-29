#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <openacc.h>

using namespace std;

int main() {
    int dim_n = 4;
    vector<float> mat_q(dim_n * dim_n);
    vector<float> mat_ref(dim_n * dim_n);
    
    float raw_vals[] = {
        2.0f, 0.5f, 1.0f, 0.0f,
        0.5f, 2.0f, 1.0f, 0.0f,
        1.0f, 1.0f, 2.0f, 0.5f,
        0.0f, 0.5f, 0.5f, 2.0f
    };

    for (int i = 0; i < dim_n * dim_n; ++i) {
        mat_q[i] = raw_vals[i];
        mat_ref[i] = raw_vals[i];
    }

    float *ptr_q = mat_q.data();
    vector<float> mat_r(dim_n * dim_n, 0.0f); 
    float *ptr_r = mat_r.data();

    cout << "--- Initial Data ---" << endl;
    for (int i = 0; i < dim_n; ++i) {
        for (int j = 0; j < dim_n; ++j) {
            cout << setw(8) << fixed << setprecision(4) << mat_q[i * dim_n + j] << " ";
        }
        cout << endl;
    }

    cout << "Starting QR Factorization (S=" << dim_n << ")..." << endl;

    auto t1 = chrono::high_resolution_clock::now();

    #pragma acc data copy(ptr_q[0:dim_n*dim_n]) copyout(ptr_r[0:dim_n*dim_n])
    {
        for (int k = 0; k < dim_n; ++k) {
            float sq_sum = 0.0f;
            
            #pragma acc parallel loop reduction(+:sq_sum) present(ptr_q)
            for (int i = 0; i < dim_n; ++i) {
                float v = ptr_q[i * dim_n + k];
                sq_sum += v * v;
            }
            
            float mag = sqrt(sq_sum);
            
            #pragma acc serial present(ptr_r)
            {
                ptr_r[k * dim_n + k] = mag;
            }
            
            #pragma acc parallel loop present(ptr_q)
            for (int i = 0; i < dim_n; ++i) {
                ptr_q[i * dim_n + k] /= mag;
            }
            
            #pragma acc parallel loop present(ptr_q, ptr_r)
            for (int j = k + 1; j < dim_n; ++j) {
                float proj = 0.0f;
                
                #pragma acc loop reduction(+:proj)
                for (int i = 0; i < dim_n; ++i) {
                    proj += ptr_q[i * dim_n + k] * ptr_q[i * dim_n + j];
                }
                
                ptr_r[k * dim_n + j] = proj;
                
                #pragma acc loop
                for (int i = 0; i < dim_n; ++i) {
                    ptr_q[i * dim_n + j] -= proj * ptr_q[i * dim_n + k];
                }
            }
        }
    }

    auto t2 = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> dur = t2 - t1;
    cout << "Execution Time: " << dur.count() << " ms" << endl;

    cout << "--- Q Component ---" << endl;
    for (int i = 0; i < dim_n; ++i) {
        for (int j = 0; j < dim_n; ++j) {
            cout << setw(8) << fixed << setprecision(4) << mat_q[i * dim_n + j] << " ";
        }
        cout << endl;
    }

    cout << "--- R Component ---" << endl;
    for (int i = 0; i < dim_n; ++i) {
        for (int j = 0; j < dim_n; ++j) {
            cout << setw(8) << fixed << setprecision(4) << mat_r[i * dim_n + j] << " ";
        }
        cout << endl;
    }

    float err_val = 0.0f;
    for (int i = 0; i < dim_n; ++i) {
        for (int j = 0; j < dim_n; ++j) {
            float accum = 0.0f;
            for (int k = 0; k < dim_n; ++k) {
                accum += mat_q[i * dim_n + k] * mat_r[k * dim_n + j];
            }
            float delta = abs(accum - mat_ref[i * dim_n + j]);
            if (delta > err_val) err_val = delta;
        }
    }
    cout << "\nCheck Error (Max Diff): " << err_val << endl;

    return 0;
}