#include<bits/stdc++.h>
using namespace std;
const int N=500;
double study_rate;
int V,d,k,H,n,m,s[N],x[N][N],y[N];
double tot,E[N][N],w[5][N][N],b[5][N],u[N],h[N],z[N],p[N],delta[10][N],wd[5][N][N],bd[5][N],ed[N][N];
vector<double>a;
void forward(int ind){
	a.clear();
	a.push_back(0);
	for(int i=1;i<=k;i++){
		for(int j=1;j<=d;j++){
			a.push_back(E[x[ind][i]][j]);
		}
	}
	memset(h,0,sizeof(h));
	for(int i=1;i<=H;i++){
		for(int j=1;j<=k*d;j++){
			h[i]+=a[j]*w[1][j][i];
		}
		h[i]+=b[1][i];
		h[i]=tanh(h[i]);
	}
	memset(z,0,sizeof(z));
	for(int i=1;i<=V;i++){
		for(int j=1;j<=H;j++){
			z[i]+=h[j]*w[2][j][i];
		}
		z[i]+=b[2][i];
	}
}
void cal_gradient_and_backward(int ind){//one target here, so the loss is -log(p[y[ind]])
	memset(delta,0,sizeof(delta));
	double maxn=z[1],sum=0;
	for(int i=1;i<=V;i++)maxn=max(maxn,z[i]);
	for(int i=1;i<=V;i++){
		p[i]=exp(z[i]-maxn);
		sum+=p[i];
	}
	tot+=log(sum)+(maxn-z[y[ind]]);
	for(int i=1;i<=V;i++){
		p[i]/=sum;
		delta[1][i]=p[i]-(i==y[ind]);
		bd[2][i]+=delta[1][i];
	}
	for(int i=1;i<=H;i++){//go back through the output layer
		for(int j=1;j<=V;j++){
			wd[2][i][j]+=delta[1][j]*h[i];
			delta[2][i]+=delta[1][j]*w[2][i][j];
		}
		delta[2][i]*=(1-h[i]*h[i]);
		bd[1][i]+=delta[2][i];
	}
	for(int i=1;i<=k*d;i++){//now back to the k embeddings
		for(int j=1;j<=H;j++){
			wd[1][i][j]+=delta[2][j]*a[i];
			delta[3][i]+=delta[2][j]*w[1][i][j];
		}
	}
	for(int i=1;i<=k;i++){
		for(int j=1;j<=d;j++){
			ed[x[ind][i]][j]+=delta[3][(i-1)*d+j];//same token twice? add both gradients
		}
	}
}
void update(){
	for(int i=1;i<=V;i++){
		for(int j=1;j<=d;j++){
			E[i][j]-=study_rate*(ed[i][j]/n);
		}
	}
	for(int i=1;i<=k*d;i++){
		for(int j=1;j<=H;j++){
			w[1][i][j]-=study_rate*(wd[1][i][j]/n);
		}
	}
	for(int i=1;i<=H;i++)b[1][i]-=study_rate*(bd[1][i]/n);
	for(int i=1;i<=H;i++){
		for(int j=1;j<=V;j++){
			w[2][i][j]-=study_rate*(wd[2][i][j]/n);
		}
	}
	for(int i=1;i<=V;i++){
		b[2][i]-=study_rate*(bd[2][i]/n);
	}
}
int run(int ind,int cnt){
	for(int i=1;i<=k;i++)x[ind][i]=s[i];
	forward(ind);
	double maxn=z[1],sum=0;
	for(int i=1;i<=V;i++)maxn=max(maxn,z[i]);
	for(int i=1;i<=V;i++){
		p[i]=exp(z[i]-maxn);
		sum+=p[i];
	}
	for(int i=1;i<=V;i++){
		p[i]/=sum;
	}
	bool b=0;
	sum=0;
	int ans=0;
	for(int i=1;i<=V;i++){
		sum+=p[i];
		if(sum>u[cnt]){
			b=1;
			ans=i;
			break;
		}
	}
	if(!b)ans=V;
	for(int i=1;i<k;i++){
		s[i]=s[i+1];
	}
	s[k]=ans;
	return ans;
}
int main(){
	cin>>V>>d>>k>>H>>study_rate;
	for(int i=1;i<=V;i++){
		for(int j=1;j<=d;j++)cin>>E[i][j];//embedding table
	}
	for(int i=1;i<=H;i++){
		for(int j=1;j<=k*d;j++)cin>>w[1][j][i];
	}
	for(int i=1;i<=H;i++)cin>>b[1][i];
	for(int i=1;i<=V;i++){
		for(int j=1;j<=H;j++)cin>>w[2][j][i];
	}
	for(int i=1;i<=V;i++)cin>>b[2][i];
	cin>>n;
	for(int i=1;i<=n;i++){
		for(int j=1;j<=k;j++){
			cin>>x[i][j];
		}
		cin>>y[i];
		forward(i);
		cal_gradient_and_backward(i);
	}
	update();
	cout<<fixed<<setprecision(6);
	cout<<tot/n<<endl;
	for(int i=1;i<=V;i++){
		for(int j=1;j<=d;j++)cout<<E[i][j]<<' ';
		cout<<endl;
	}
	for(int i=1;i<=H;i++){
		for(int j=1;j<=k*d;j++)cout<<w[1][j][i]<<' ';
		cout<<endl;
	}
	for(int i=1;i<=H;i++)cout<<b[1][i]<<' ';
	cout<<endl;
	for(int i=1;i<=V;i++){
		for(int j=1;j<=H;j++)cout<<w[2][j][i]<<' ';
		cout<<endl;
	}
	for(int i=1;i<=V;i++)cout<<b[2][i]<<' ';
	cout<<endl;
	cin>>m;
	for(int i=1;i<=k;i++)cin>>s[i];
	for(int i=1;i<=m;i++){
		cin>>u[i];
		cout<<run(0,i)<<(i==m?'\n':' ');//reuse row 0 after training
	}
	return 0;
}
