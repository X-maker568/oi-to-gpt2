#include<bits/stdc++.h>
using namespace std;

struct Mat{
	int r,c;
	vector<double> a;
	Mat(){r=c=0;}
	Mat(int r_,int c_){r=r_;c=c_;a.assign(r*c,0);}
	double& operator()(int i,int j){return a[(i-1)*c+(j-1)];}
	double operator()(int i,int j)const{return a[(i-1)*c+(j-1)];}
};

Mat mul(const Mat&x,const Mat&y){
	Mat res(x.r,y.c);
	for(int i=1;i<=x.r;i++){
		for(int k=1;k<=x.c;k++){
			double t=x(i,k);
			for(int j=1;j<=y.c;j++)res(i,j)+=t*y(k,j);
		}
	}
	return res;
}
Mat tr(const Mat&x){
	Mat res(x.c,x.r);
	for(int i=1;i<=x.r;i++){
		for(int j=1;j<=x.c;j++)res(j,i)=x(i,j);
	}
	return res;
}
void read(Mat&x,int r,int c){
	x=Mat(r,c);
	for(int i=1;i<=r;i++){
		for(int j=1;j<=c;j++)cin>>x(i,j);
	}
}
void print(const Mat&x){
	for(int i=1;i<=x.r;i++){
		for(int j=1;j<=x.c;j++)cout<<x(i,j)<<(j==x.c?'\n':' ');
	}
}

int T,d;
double sq,loss;
Mat X,WQ,WK,WV,Y;
Mat Q,K,V,A,O;//token i can only see j<=i
Mat dO,dA,dV,dS,dQ,dK,dWQ,dWK,dWV,dX;

void forward(){
	Q=mul(X,WQ);
	K=mul(X,WK);
	V=mul(X,WV);
	A=Mat(T,T);
	O=Mat(T,d);
	for(int i=1;i<=T;i++){
		double mx=-numeric_limits<double>::infinity(),S=0;
		for(int j=1;j<=i;j++){//store the scores here first
			double s=0;
			for(int c=1;c<=d;c++)s+=Q(i,c)*K(j,c);
			A(i,j)=s/sq;
			mx=max(mx,A(i,j));
		}
		for(int j=1;j<=i;j++){
			A(i,j)=exp(A(i,j)-mx);
			S+=A(i,j);
		}
		for(int j=1;j<=i;j++){//now A holds the weights
			A(i,j)/=S;
			for(int c=1;c<=d;c++)O(i,c)+=A(i,j)*V(j,c);
		}
	}
	loss=0;
	for(int i=1;i<=T;i++){
		for(int c=1;c<=d;c++)loss+=(O(i,c)-Y(i,c))*(O(i,c)-Y(i,c));
	}
}
void backward(){
	dO=Mat(T,d);//0. start from the squared error
	for(int i=1;i<=T;i++){
		for(int c=1;c<=d;c++)dO(i,c)=2*(O(i,c)-Y(i,c));
	}
	dA=Mat(T,T);//1. O[i] = sum of A(i,j)*V[j]
	dV=Mat(T,d);
	for(int i=1;i<=T;i++){
		for(int j=1;j<=i;j++){
			for(int c=1;c<=d;c++){
				dA(i,j)+=dO(i,c)*V(j,c);
				dV(j,c)+=A(i,j)*dO(i,c);//every i>=j used V[j], so use +=
			}
		}
	}
	dS=Mat(T,T);//2. softmax, one row at a time
	for(int i=1;i<=T;i++){
		double rr=0;
		for(int j=1;j<=i;j++)rr+=A(i,j)*dA(i,j);
		for(int j=1;j<=i;j++)dS(i,j)=A(i,j)*(dA(i,j)-rr);
	}
	dQ=Mat(T,d);//3. score = dot(Q[i],K[j])/sqrt(d)
	dK=Mat(T,d);
	for(int i=1;i<=T;i++){
		for(int j=1;j<=i;j++){
			for(int c=1;c<=d;c++){
				dQ(i,c)+=dS(i,j)*K(j,c)/sq;
				dK(j,c)+=dS(i,j)*Q(i,c)/sq;//same reason as dV
			}
		}
	}
	Mat Xt=tr(X);//4. Q=X*WQ, K=X*WK, V=X*WV
	dWQ=mul(Xt,dQ);
	dWK=mul(Xt,dK);
	dWV=mul(Xt,dV);
	dX=mul(dQ,tr(WQ));//X was used three times. Add all three gradients.
	Mat t1=mul(dK,tr(WK)),t2=mul(dV,tr(WV));
	for(int i=1;i<=T;i++){
		for(int c=1;c<=d;c++)dX(i,c)+=t1(i,c)+t2(i,c);
	}
}
int main(){
	cin>>T>>d;
	read(X,T,d);
	read(WQ,d,d);
	read(WK,d,d);
	read(WV,d,d);
	read(Y,T,d);
	sq=sqrt((double)d);
	forward();
	backward();
	cout<<fixed<<setprecision(6);
	print(O);
	cout<<loss<<endl;
	print(dWQ);
	print(dWK);
	print(dWV);
	print(dX);
	return 0;
}
