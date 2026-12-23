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

double study_rate;
int V,K,D,L,E,B,n,N,m;
vector<int> d,seq,target;
vector<vector<int>> ctx;
Mat emb,gemb,prob;
vector<Mat> w,gw,h,rh,delta;
vector<vector<double>> b,gb;

double forward(){
	double loss=0;
	rh[1]=Mat(m,d[1]);
	for(int s=1;s<=m;s++){
		for(int p=1;p<=K;p++){
			int c=ctx[s][p];
			for(int j=1;j<=D;j++)rh[1](s,(p-1)*D+j)=emb(c,j);//put the K embeddings side by side
		}
	}
	for(int i=2;i<=L;i++){
		h[i]=mul(rh[i-1],tr(w[i]));
		rh[i]=Mat(m,d[i]);
		for(int s=1;s<=m;s++){
			for(int j=1;j<=d[i];j++){
				h[i](s,j)+=b[i][j];
				rh[i](s,j)=(h[i](s,j)>0?h[i](s,j):0);//ReLU
			}
		}
	}
	prob=Mat(m,V);
	for(int s=1;s<=m;s++){
		double mx=h[L](s,1);
		for(int j=2;j<=V;j++)mx=max(mx,h[L](s,j));
		double S=0;
		for(int j=1;j<=V;j++){
			prob(s,j)=exp(h[L](s,j)-mx);
			S+=prob(s,j);
		}
		loss+=log(S)+(mx-h[L](s,target[s]));
		for(int j=1;j<=V;j++)prob(s,j)/=S;
	}
	return loss;
}
void backward(){
	delta[L]=prob;
	for(int s=1;s<=m;s++)delta[L](s,target[s])-=1;
	for(int i=L;i>1;i--){
		//I thought there was no sum here. That only works for one sample.
		//gw[i](j,k) adds delta[i](s,j)*rh[i-1](s,k) over all s.
		gw[i]=mul(tr(delta[i]),rh[i-1]);
		for(int j=1;j<=d[i];j++){
			gb[i][j]=0;
			for(int s=1;s<=m;s++)gb[i][j]+=delta[i](s,j);
		}
		delta[i-1]=mul(delta[i],w[i]);
		if(i>2){
			for(int s=1;s<=m;s++){
				for(int j=1;j<=d[i-1];j++){
					if(h[i-1](s,j)<=0)delta[i-1](s,j)=0;//ReLU was off here
				}
			}
		}
	}
	gemb=Mat(V,D);
	for(int s=1;s<=m;s++){
		for(int p=1;p<=K;p++){
			int c=ctx[s][p];
			for(int j=1;j<=D;j++)gemb(c,j)+=delta[1](s,(p-1)*D+j);
		}
	}
}
void update(){
	for(int i=2;i<=L;i++){
		for(int j=1;j<=d[i];j++){
			for(int k=1;k<=d[i-1];k++){
				w[i](j,k)-=study_rate*(gw[i](j,k)/m);
			}
			b[i][j]-=study_rate*(gb[i][j]/m);
		}
	}
	for(int c=1;c<=V;c++){
		for(int j=1;j<=D;j++){
			emb(c,j)-=study_rate*(gemb(c,j)/m);
		}
	}
}
int main(){
	cin>>V>>K>>D>>L;
	d.assign(L+1,0);
	for(int i=1;i<=L;i++)cin>>d[i];
	cin>>study_rate>>E>>B;

	emb=Mat(V,D);
	for(int c=1;c<=V;c++){
		for(int j=1;j<=D;j++)cin>>emb(c,j);
	}
	w.assign(L+1,Mat()); gw.assign(L+1,Mat());
	h.assign(L+1,Mat()); rh.assign(L+1,Mat()); delta.assign(L+1,Mat());
	b.assign(L+1,{}); gb.assign(L+1,{});
	for(int i=2;i<=L;i++){//layer 1 is the input
		w[i]=Mat(d[i],d[i-1]);
		b[i].assign(d[i]+1,0);
		gb[i].assign(d[i]+1,0);
		for(int j=1;j<=d[i];j++){//d[i] neurons in layer i
			for(int k=1;k<=d[i-1];k++)cin>>w[i](j,k);
			cin>>b[i][j];
		}
	}

	cin>>n;
	seq.assign(n+1,0);
	for(int i=1;i<=n;i++){
		cin>>seq[i];
		seq[i]++;//the input starts at 0, my matrix starts at 1
	}
	N=n-K;//each window needs one more token as its target

	cout<<fixed<<setprecision(6);
	for(int e=1;e<=E;e++){//E epochs
		double total=0;
		for(int l=1;l<=N;l+=B){
			int r=min(N,l+B-1);
			m=r-l+1;
			ctx.assign(m+1,vector<int>(K+1,0));
			target.assign(m+1,0);
			for(int s=1;s<=m;s++){
				int st=l+s-1;
				for(int p=1;p<=K;p++)ctx[s][p]=seq[st+p-1];
				target[s]=seq[st+K];
			}
			total+=forward();
			backward();
			update();
		}
		cout<<total/N<<endl;
	}

	for(int c=1;c<=V;c++){
		for(int j=1;j<=D;j++)cout<<emb(c,j)<<(j==D?'\n':' ');
	}
	for(int i=2;i<=L;i++){
		for(int j=1;j<=d[i];j++){
			for(int k=1;k<=d[i-1];k++)cout<<w[i](j,k)<<' ';
			cout<<b[i][j]<<endl;
		}
	}
	return 0;
}
