#pragma once
#include"tensor.h"
Matrix matrix_multiply(const Matrix&A,const Matrix&B);
Matrix linear(const Matrix&X,const Matrix&W,const vector<float>&bias);
float gelu(float x);
vector<float>softmax(const vector<float>&x);
