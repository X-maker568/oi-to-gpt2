#include<bits/stdc++.h>
using namespace std;
const int N=505;
int v,n,m,start;
double study_rate,rnd[N],w[N][N],delta[N][N],p[N],tot;
struct sample{
	int x,y;
}s[N];
void forward(int x,int y=0){
	double sum=0,c=w[x][1];
	for(int i=1;i<=v;i++)c=max(c,w[x][i]);
	for(int i=1;i<=v;i++){
		p[i]=exp(w[x][i]-c);
		sum+=p[i];
	}
	for(int i=1;i<=v;i++)p[i]/=sum;
	if(!y)return;//when I sample, there's no right answer to compare with
	tot+=log(sum)+(c-w[x][y]);
	for(int i=1;i<=v;i++)delta[x][i]+=p[i]-(i==y);
}
void update(){
	for(int i=1;i<=v;i++){
		for(int j=1;j<=v;j++){
			w[i][j]-=study_rate*(delta[i][j]/n);
		}
	}
}
int main(){
	cin>>v>>study_rate;
	for(int i=1;i<=v;i++){
		for(int j=1;j<=v;j++){
			cin>>w[i][j];
		}
	}
	cin>>n;
	for(int i=1;i<=n;i++){
		cin>>s[i].x>>s[i].y;
		forward(s[i].x,s[i].y);
	}
	update();
	cin>>m>>start;
	for(int i=1;i<=m;i++)cin>>rnd[i];
	cout<<tot/n<<endl;
	for(int i=1;i<=v;i++){
		for(int j=1;j<=v;j++){
			cout<<w[i][j]<<' ';
		}
		cout<<endl;
	}
	for(int i=1;i<=m;i++){
		double sum=0;
		forward(start);
		start=v;//if the probabilities add up to just under 1
		for(int j=1;j<=v;j++){
			sum+=p[j];
			if(sum>rnd[i]){
				start=j;
				break;
			}
		}
		cout<<start<<(i==m?'\n':' ');
	}
	return 0;
}
