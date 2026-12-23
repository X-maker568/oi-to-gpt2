#include<bits/stdc++.h>
using namespace std;
double study_rate;
int L,n;
vector<int> d;
vector<vector<vector<double>>> w,gw;
vector<vector<double>> b,gb,h,rh,delta;
vector<double> input,target;

void forward(){
	for(int i=1;i<=d[1];i++)rh[1][i]=input[i];
	for(int i=2;i<=L;i++){
		for(int j=1;j<=d[i];j++){
			h[i][j]=b[i][j];
			for(int k=1;k<=d[i-1];k++){
				h[i][j]+=rh[i-1][k]*w[i][j][k];
			}
			rh[i][j]=(h[i][j]>0?h[i][j]:0);
		}
	}
}
void backward(){
	for(int i=1;i<=L;i++)fill(delta[i].begin(),delta[i].end(),0);
	for(int i=1;i<=d[L];i++){
		delta[L][i]=-2*(target[i]-h[L][i]);
	}
	for(int i=L;i>1;i--){
		for(int j=1;j<=d[i];j++){
			gb[i][j]+=delta[i][j];
			for(int k=1;k<=d[i-1];k++){
				gw[i][j][k]+=rh[i-1][k]*delta[i][j];
				delta[i-1][k]+=w[i][j][k]*delta[i][j];
			}
		}
		for(int j=1;j<=d[i-1];j++){
			if(h[i-1][j]<=0)delta[i-1][j]=0;
		}
	}
}
void clear_gradient(){//once per batch
	for(int i=2;i<=L;i++){
		for(int j=1;j<=d[i];j++){
			fill(gw[i][j].begin(),gw[i][j].end(),0);
			gb[i][j]=0;
		}
	}
}
void update(){
	for(int i=2;i<=L;i++){
		for(int j=1;j<=d[i];j++){
			for(int k=1;k<=d[i-1];k++){
				w[i][j][k]-=study_rate*(gw[i][j][k]/n);
			}
			b[i][j]-=study_rate*(gb[i][j]/n);
		}
	}
}
int main(){
	cin>>L;
	d.assign(L+1,0);
	for(int i=1;i<=L;i++)cin>>d[i];
	cin>>study_rate;

	w.assign(L+1,{}); gw.assign(L+1,{});
	b.assign(L+1,{}); gb.assign(L+1,{});
	h.assign(L+1,{}); rh.assign(L+1,{}); delta.assign(L+1,{});
	for(int i=1;i<=L;i++){
		h[i].assign(d[i]+1,0);
		rh[i].assign(d[i]+1,0);
		delta[i].assign(d[i]+1,0);
		b[i].assign(d[i]+1,0);
		gb[i].assign(d[i]+1,0);
		if(i>=2){
			w[i].assign(d[i]+1,vector<double>(d[i-1]+1,0));
			gw[i].assign(d[i]+1,vector<double>(d[i-1]+1,0));
		}
	}
	input.assign(d[1]+1,0);
	target.assign(d[L]+1,0);

	for(int i=2;i<=L;i++){
		for(int j=1;j<=d[i];j++){
			for(int k=1;k<=d[i-1];k++)cin>>w[i][j][k];
			cin>>b[i][j];
		}
	}

	cin>>n;
	clear_gradient();
	for(int s=1;s<=n;s++){
		for(int i=1;i<=d[1];i++)cin>>input[i];
		for(int i=1;i<=d[L];i++)cin>>target[i];
		forward();
		backward();
	}
	update();

	cout<<fixed<<setprecision(6);
	for(int i=2;i<=L;i++){
		for(int j=1;j<=d[i];j++){
			for(int k=1;k<=d[i-1];k++)cout<<w[i][j][k]<<' ';
			cout<<b[i][j]<<endl;
		}
	}
	return 0;
}
