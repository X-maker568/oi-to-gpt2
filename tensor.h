#pragma once
#include"config.h"
//several .cpp files include this, so I need inline to avoid multiple definitions
inline void check(bool condition,string message){
	if(!condition){cout<<"error: "<<message<<endl;exit(1);}
}
struct Matrix{//row by row, so A[i][j] is data[i*columns+j]
	int rows,columns;
	vector<float>data;
	Matrix(){
		rows=columns=0;
	}
	Matrix(int rows_,int columns_){
		rows=rows_;
		columns=columns_;
		data.assign(rows*columns,0);//matrix_multiply adds each product with +=
	}
	float& operator()(int i,int j){
		return data[i*columns+j];
	}
	float operator()(int i,int j)const{
		return data[i*columns+j];
	}
};
