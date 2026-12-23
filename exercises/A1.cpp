#include<bits/stdc++.h>
using namespace std;
const int N=100;
double study_rate;
int L,d[N];
double w[N][N][N],b[N][N],input[N],target[N],h[N][N],rh[N][N],gb[N][N],gw[N][N][N];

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
	memset(gb,0,sizeof(gb));
	memset(gw,0,sizeof(gw));
	for(int i=1;i<=d[L];i++){
		gb[L][i]=-2*(target[i]-h[L][i]);
	}
	for(int i=L;i>1;i--){
		for(int j=1;j<=d[i];j++){
			for(int k=1;k<=d[i-1];k++){
				gw[i][j][k]=rh[i-1][k]*gb[i][j];
				gb[i-1][k]+=w[i][j][k]*gb[i][j];
			}
		}
		for(int j=1;j<=d[i-1];j++){
			if(h[i-1][j]<=0)gb[i-1][j]=0;
		}
	}
}
void update(){
	for(int i=2;i<=L;i++){
		for(int j=1;j<=d[i];j++){
			for(int k=1;k<=d[i-1];k++){
				w[i][j][k]-=study_rate*gw[i][j][k];
			}
			b[i][j]-=study_rate*gb[i][j];
		}
	}
}
int main(){
	cin>>L;
	for(int i=1;i<=L;i++)cin>>d[i];
	cin>>study_rate;
	for(int i=2;i<=L;i++){
		for(int j=1;j<=d[i];j++){
			for(int k=1;k<=d[i-1];k++){
				cin>>w[i][j][k];
			}
			cin>>b[i][j];
		}
	}
	for(int i=1;i<=d[1];i++)cin>>input[i];
	for(int i=1;i<=d[L];i++)cin>>target[i];
	forward();
	double loss=0;//the last layer uses h, before ReLU
	for(int j=1;j<=d[L];j++)loss+=(target[j]-h[L][j])*(target[j]-h[L][j]);
	cout<<loss<<endl;
	backward();
	for(int i=2;i<=L;i++){
		for(int j=1;j<=d[i];j++){
			for(int k=1;k<=d[i-1];k++){
				cout<<gw[i][j][k]<<' ';
			}
			cout<<endl;
			cout<<gb[i][j]<<endl;
		}
	}
	update();
	for(int i=2;i<=L;i++){
		for(int j=1;j<=d[i];j++){
			for(int k=1;k<=d[i-1];k++){
				cout<<w[i][j][k]<<' ';
			}
			cout<<b[i][j]<<endl;
		}
	}

	return 0;
}
