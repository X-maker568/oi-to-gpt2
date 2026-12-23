#include<bits/stdc++.h>
using namespace std;
const int N=100;
double study_rate;
int L,n,d[N];
double w[N][N][N],b[N][N],input[N],target[N],h[N][N],rh[N][N],gb[N][N],gw[N][N][N],delta[N][N];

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
	memset(delta,0,sizeof(delta));//clear delta for this sample, keep gw and gb for the whole batch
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
	cin>>n;
	for(int i=1;i<=n;i++){
		for(int j=1;j<=d[1];j++)cin>>input[j];
		for(int j=1;j<=d[L];j++)cin>>target[j];
		forward();
		backward();
	}
	update();
	cout<<fixed<<setprecision(6);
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
