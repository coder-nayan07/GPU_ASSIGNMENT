#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <openacc.h>

using namespace std;

int main() {
    int dim = 4;
    int size = dim * dim;
    vector<float> mat(size);
    
    float raw_vals[] = {
        6.0f, 2.0f, 1.0f, 0.5f,
        2.0f, 7.0f, 3.0f, 1.0f,
        1.0f, 3.0f, 9.0f, 2.0f,
        0.5f, 1.0f, 2.0f, 8.0f
    };

    for (int x = 0; x < size; ++x) mat[x] = raw_vals[x];

    float *ptr_m = mat.data();

    cout << "--- Original Matrix ---" << endl;
    for (int r = 0; r < dim; ++r) {
        for (int c = 0; c < dim; ++c) {
            cout << setw(8) << fixed << setprecision(4) << mat[r * dim + c] << " ";
        }
        cout << endl;
    }

    cout << "Executing LU Factorization (Size=" << dim << ")..." << endl;

    auto t_begin = chrono::high_resolution_clock::now();

    #pragma acc data copy(ptr_m[0:size])
    {
        for (int p = 0; p < dim - 1; ++p) {
            
            #pragma acc parallel loop present(ptr_m)
            for (int r = p + 1; r < dim; ++r) {
                ptr_m[r * dim + p] /= ptr_m[p * dim + p];
            }

            #pragma acc parallel loop collapse(2) present(ptr_m)
            for (int r = p + 1; r < dim; ++r) {
                for (int c = p + 1; c < dim; ++c) {
                    ptr_m[r * dim + c] -= ptr_m[r * dim + p] * ptr_m[p * dim + c];
                }
            }
        }
    }

    auto t_stop = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> dur = t_stop - t_begin;
    cout << "Execution Duration: " << dur.count() << " ms" << endl;

    cout << "\nLower Matrix (L):" << endl;
    for (int r = 0; r < dim; ++r) {
        for (int c = 0; c < dim; ++c) {
            float val = (r == c) ? 1.0f : ((r > c) ? mat[r * dim + c] : 0.0f);
            cout << setw(8) << fixed << setprecision(4) << val << " ";
        }
        cout << endl;
    }

    cout << "\nUpper Matrix (U):" << endl;
    for (int r = 0; r < dim; ++r) {
        for (int c = 0; c < dim; ++c) {
            float val = (r <= c) ? mat[r * dim + c] : 0.0f;
            cout << setw(8) << fixed << setprecision(4) << val << " ";
        }
        cout << endl;
    }

    vector<float> low_mat(size, 0.0f);
    vector<float> up_mat(size, 0.0f);
    
    for(int r = 0; r < dim; ++r) {
        for(int c = 0; c < dim; ++c) {
            if(r == c) low_mat[r * dim + c] = 1.0f;
            else if(r > c) low_mat[r * dim + c] = mat[r * dim + c];
            
            if(r <= c) up_mat[r * dim + c] = mat[r * dim + c];
        }
    }
    
    float err_max = 0.0f;
    for(int r = 0; r < dim; ++r) {
        for(int c = 0; c < dim; ++c) {
            float dot = 0.0f;
            for(int k = 0; k < dim; ++k) {
                dot += low_mat[r * dim + k] * up_mat[k * dim + c];
            }
            float delta = abs(dot - raw_vals[r * dim + c]);
            if(delta > err_max) err_max = delta;
        }
    }
    cout << "\nCheck Error (A - L*U): " << err_max << endl;

    return 0;
}