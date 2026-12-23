#pragma once
#include"tensor.h"
//GPT-2 small
struct layer_normalization_weights{
	vector<float>gamma,beta;//768
};
struct attention_weights{
	Matrix W_QKV;//768 x 2304, get Q, K and V in one multiplication
	vector<float>b_QKV;//2304, bias for Q, K and V
	Matrix W_O;//768 x 768, mix the outputs of all 12 heads
	vector<float>b_O;//768, output bias
};
struct mlp_weights{
	Matrix W1;//768 x 3072
	vector<float>b1;//3072
	Matrix W2;//3072 x 768
	vector<float>b2;//768
};
struct block_weights{
	layer_normalization_weights ln1;
	attention_weights attention;
	layer_normalization_weights ln2;
	mlp_weights mlp;
};
//declare the weights here with extern, define them once in loader.cpp
extern Matrix token_embedding;//50257 x 768, also used to score the next token in logits()
extern Matrix position_embedding;//1024 x 768
extern block_weights layers[NUMBER_OF_LAYERS];
extern layer_normalization_weights final_ln;
