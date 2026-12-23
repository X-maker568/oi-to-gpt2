#pragma once
#include"weights.h"
void read_header(string path);//call this before load_weights() to get each tensor offset
void print_header();
void load_weights();
void check_all_tensors_used(bool verbose=true);
void print_parameter_count(bool verbose=true);
void print_samples();
