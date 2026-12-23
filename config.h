#pragma once
#include<bits/stdc++.h>
using namespace std;
//GPT-2 small splits each 768-wide row into 12 heads of 64 values each.
const int VOCABULARY_SIZE=50257,CONTEXT_LENGTH=1024,NUMBER_OF_LAYERS=12,NUMBER_OF_HEADS=12;
const int DIMENSION=768,HEAD_DIMENSION=64,MLP_DIMENSION=3072;
const double EPSILON=1e-5;
const long long EXPECTED_PARAMETER_COUNT=124439808;
