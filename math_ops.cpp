#include"math_ops.h"
//i-k-j, fix A(i,k) and add a whole row at a time. C[i] += A(i,k) * B[k]
Matrix matrix_multiply(const Matrix&A,const Matrix&B){
	check(A.columns==B.rows,"matrix_multiply: shape mismatch");
	Matrix C(A.rows,B.columns);
	for(int i=0;i<A.rows;i++){
		for(int k=0;k<A.columns;k++){
			float value=A(i,k);
			for(int j=0;j<B.columns;j++)C(i,j)+=value*B(k,j);
		}
	}
	return C;
}
Matrix linear(const Matrix&X,const Matrix&W,const vector<float>&bias){//Y = XW + b
	check(W.columns==(int)bias.size(),"linear: bias size mismatch");
	Matrix Y=matrix_multiply(X,W);
	for(int i=0;i<Y.rows;i++){
		for(int j=0;j<Y.columns;j++)Y(i,j)+=bias[j];
	}
	return Y;
}
float gelu(float x){//tanh approximation, 0.7978845608 = sqrt(2/pi)
	return 0.5f*x*(1.0f+tanh(0.7978845608f*(x+0.044715f*x*x*x)));
}
vector<float> softmax(const vector<float>&x){//subtract the max first so exp won't overflow
	check(!x.empty(),"softmax: empty input");
	check(x.size()<=INT_MAX,"softmax: input too long");
	int length=(int)x.size();
	vector<float>probability(length,0);
	float maximum=x[0];
	for(int i=1;i<length;i++)maximum=max(maximum,x[i]);
	if(maximum==-numeric_limits<float>::infinity()){//No valid key. Subtracting -inf from itself would give NaN.
		for(int i=0;i<length;i++)check(x[i]==maximum,"softmax: NaN input");
		return probability;
	}
	double sum=0;
	for(int i=0;i<length;i++){
		probability[i]=exp(x[i]-maximum);
		sum+=probability[i];
	}
	check(isfinite(sum)&&sum>0,"softmax: NaN or +Inf input");
	for(int i=0;i<length;i++)probability[i]=(float)(probability[i]/sum);
	return probability;
}
