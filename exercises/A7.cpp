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
Mat linear(const Mat&x,const Mat&w,const Mat&b){
	Mat res=mul(x,w);
	for(int i=1;i<=res.r;i++){
		for(int j=1;j<=res.c;j++)res(i,j)+=b(1,j);
	}
	return res;
}
void add(Mat&x,const Mat&y){
	for(int i=0;i<(int)x.a.size();i++)x.a[i]+=y.a[i];
}
void colsum(const Mat&x,Mat&g){
	for(int i=1;i<=x.r;i++){
		for(int j=1;j<=x.c;j++)g(1,j)+=x(i,j);
	}
}

const double eps=1e-5;
const double kap=sqrt(2/acos(-1.0));
double study_rate;
int C,D,H,dff,T,dh,n,m,l,len;
vector<int> tok,target;
Mat emb,pos,ln1g,ln1b,wq,bq,wk,bk,wv,bv,wo,bo,ln2g,ln2b,wup,bup,wdn,bdn,lnfg,lnfb,wlm;
Mat gemb,gpos,gln1g,gln1b,gwq,gbq,gwk,gbk,gwv,gbv,gwo,gbo,gln2g,gln2b,gwup,gbup,gwdn,gbdn,glnfg,glnfb,gwlm;
vector<Mat*> par,gpar;
Mat X,Xh,Xt,Q,K,V,O,R,Rh,Rt,U,G,F,Fh,Ft,prob;
vector<Mat> A;
vector<double> rho1,rho2,rhof;

Mat ln(const Mat&x,const Mat&g,const Mat&b,Mat&xh,vector<double>&rho){
	Mat res(x.r,D);
	xh=Mat(x.r,D);
	rho.assign(x.r+1,0);
	for(int i=1;i<=x.r;i++){
		double mu=0,var=0;
		for(int j=1;j<=D;j++)mu+=x(i,j);
		mu/=D;
		for(int j=1;j<=D;j++)var+=(x(i,j)-mu)*(x(i,j)-mu);
		var/=D;
		rho[i]=1/sqrt(var+eps);
		for(int j=1;j<=D;j++){
			xh(i,j)=(x(i,j)-mu)*rho[i];
			res(i,j)=g(1,j)*xh(i,j)+b(1,j);
		}
	}
	return res;
}
void lnback(const Mat&dy,const Mat&xh,const vector<double>&rho,const Mat&g,Mat&gg,Mat&gb,Mat&dx){
	vector<double> t(D+1);
	for(int i=1;i<=dy.r;i++){
		double s1=0,s2=0;
		for(int j=1;j<=D;j++){
			gg(1,j)+=dy(i,j)*xh(i,j);
			gb(1,j)+=dy(i,j);
			t[j]=dy(i,j)*g(1,j);
			s1+=t[j];
			s2+=t[j]*xh(i,j);
		}
		s1/=D;s2/=D;
		for(int j=1;j<=D;j++)dx(i,j)+=rho[i]*(t[j]-s1-xh(i,j)*s2);
	}
}
double gelu(double u){
	return 0.5*u*(1+tanh(kap*(u+0.044715*u*u*u)));
}
double dgelu(double u){
	double t=tanh(kap*(u+0.044715*u*u*u));
	return 0.5*(1+t)+0.5*u*(1-t*t)*kap*(1+3*0.044715*u*u);
}

double forward(bool training){
	double loss=0;
	len=tok.size()-1;
	X=Mat(len,D);
	for(int i=1;i<=len;i++){
		for(int j=1;j<=D;j++)X(i,j)=emb(tok[i],j)+pos(i,j);
	}
	Xt=ln(X,ln1g,ln1b,Xh,rho1);
	Q=linear(Xt,wq,bq);
	K=linear(Xt,wk,bk);
	V=linear(Xt,wv,bv);
	A.assign(H+1,Mat());
	O=Mat(len,D);
	for(int h=1;h<=H;h++){
		A[h]=Mat(len,len);//same triangle as A6, once per head
		int lo=(h-1)*dh+1,hi=h*dh;
		for(int i=1;i<=len;i++){
			double mx=-numeric_limits<double>::infinity();
			for(int j=1;j<=i;j++){
				double s=0;
				for(int k=lo;k<=hi;k++)s+=Q(i,k)*K(j,k);
				A[h](i,j)=s/sqrt(dh);
				mx=max(mx,A[h](i,j));
			}
			double S=0;
			for(int j=1;j<=i;j++){
				A[h](i,j)=exp(A[h](i,j)-mx);
				S+=A[h](i,j);
			}
			for(int j=1;j<=i;j++)A[h](i,j)/=S;
			for(int j=1;j<=i;j++){
				for(int k=lo;k<=hi;k++)O(i,k)+=A[h](i,j)*V(j,k);
			}
		}
	}
	R=linear(O,wo,bo);
	add(R,X);
	Rt=ln(R,ln2g,ln2b,Rh,rho2);
	U=linear(Rt,wup,bup);
	G=Mat(len,dff);
	for(int i=1;i<=len;i++){
		for(int j=1;j<=dff;j++)G(i,j)=gelu(U(i,j));
	}
	F=linear(G,wdn,bdn);
	add(F,R);
	Ft=ln(F,lnfg,lnfb,Fh,rhof);
	Mat Z=mul(Ft,wlm);
	prob=Mat(len,C);
	for(int i=1;i<=len;i++){
		double mx=Z(i,1);
		for(int j=2;j<=C;j++)mx=max(mx,Z(i,j));
		double S=0;
		for(int j=1;j<=C;j++){
			prob(i,j)=exp(Z(i,j)-mx);
			S+=prob(i,j);
		}
		if(training)loss+=log(S)+(mx-Z(i,target[i]));
		for(int j=1;j<=C;j++)prob(i,j)/=S;
	}
	return loss;
}
void backward(){
	Mat dZ=prob;
	for(int i=1;i<=len;i++)dZ(i,target[i])-=1;
	add(gwlm,mul(tr(Ft),dZ));
	Mat dFt=mul(dZ,tr(wlm));
	Mat dF(len,D);
	lnback(dFt,Fh,rhof,lnfg,glnfg,glnfb,dF);
	add(gwdn,mul(tr(G),dF));
	colsum(dF,gbdn);
	Mat dG=mul(dF,tr(wdn));
	Mat dU(len,dff);
	for(int i=1;i<=len;i++){
		for(int j=1;j<=dff;j++)dU(i,j)=dG(i,j)*dgelu(U(i,j));
	}
	add(gwup,mul(tr(Rt),dU));
	colsum(dU,gbup);
	Mat dRt=mul(dU,tr(wup));
	Mat dR=dF;//F includes R, so this part of the gradient goes straight back
	lnback(dRt,Rh,rho2,ln2g,gln2g,gln2b,dR);
	add(gwo,mul(tr(O),dR));
	colsum(dR,gbo);
	Mat dO=mul(dR,tr(wo));
	Mat dQ(len,D),dK(len,D),dV(len,D);
	for(int h=1;h<=H;h++){
		int lo=(h-1)*dh+1,hi=h*dh;
		for(int i=1;i<=len;i++){
			vector<double> dA(i+1,0);
			double s=0;
			for(int j=1;j<=i;j++){
				for(int k=lo;k<=hi;k++)dA[j]+=dO(i,k)*V(j,k);
				s+=A[h](i,j)*dA[j];
			}
			for(int j=1;j<=i;j++){
				double dS=A[h](i,j)*(dA[j]-s)/sqrt(dh);
				for(int k=lo;k<=hi;k++){
					dQ(i,k)+=dS*K(j,k);
					dK(j,k)+=dS*Q(i,k);
					dV(j,k)+=A[h](i,j)*dO(i,k);
				}
			}
		}
	}
	add(gwq,mul(tr(Xt),dQ));
	colsum(dQ,gbq);
	add(gwk,mul(tr(Xt),dK));
	colsum(dK,gbk);
	add(gwv,mul(tr(Xt),dV));
	colsum(dV,gbv);
	Mat dXt=mul(dQ,tr(wq));
	add(dXt,mul(dK,tr(wk)));
	add(dXt,mul(dV,tr(wv)));
	Mat dX=dR;
	lnback(dXt,Xh,rho1,ln1g,gln1g,gln1b,dX);
	for(int i=1;i<=len;i++){
		for(int j=1;j<=D;j++){
			gemb(tok[i],j)+=dX(i,j);
			gpos(i,j)+=dX(i,j);
		}
	}
}
void update(){
	for(int t=0;t<21;t++){
		Mat&p=*par[t];
		Mat&g=*gpar[t];
		for(int i=0;i<(int)p.a.size();i++)p.a[i]-=study_rate*(g.a[i]/(n*T));
	}
}
int main(){
	cin>>C>>D>>H>>dff>>T>>study_rate;
	dh=D/H;
	par={&emb,&pos,&ln1g,&ln1b,&wq,&bq,&wk,&bk,&wv,&bv,&wo,&bo,&ln2g,&ln2b,&wup,&bup,&wdn,&bdn,&lnfg,&lnfb,&wlm};
	gpar={&gemb,&gpos,&gln1g,&gln1b,&gwq,&gbq,&gwk,&gbk,&gwv,&gbv,&gwo,&gbo,&gln2g,&gln2b,&gwup,&gbup,&gwdn,&gbdn,&glnfg,&glnfb,&gwlm};
	int rs[21]={C,T,1,1,D,1,D,1,D,1,D,1,1,1,D,1,dff,1,1,1,D};
	int cs[21]={D,D,D,D,D,D,D,D,D,D,D,D,D,D,dff,dff,D,D,D,D,C};
	for(int t=0;t<21;t++){
		*par[t]=Mat(rs[t],cs[t]);
		*gpar[t]=Mat(rs[t],cs[t]);
		Mat&p=*par[t];
		for(int i=1;i<=p.r;i++){
			for(int j=1;j<=p.c;j++)cin>>p(i,j);
		}
	}

	cin>>n;
	vector<vector<int>> seq(n+1,vector<int>(T+2,0));
	for(int s=1;s<=n;s++){
		for(int i=1;i<=T+1;i++)cin>>seq[s][i];
	}

	cout<<fixed<<setprecision(6);
	double total=0;
	vector<Mat> A1;
	for(int s=1;s<=n;s++){
		tok.assign(T+1,0);
		target.assign(T+1,0);
		for(int i=1;i<=T;i++){
			tok[i]=seq[s][i];
			target[i]=seq[s][i+1];
		}
		total+=forward(true);
		if(s==1)A1=A;
		backward();
	}
	cout<<total/(n*T)<<endl;
	for(int h=1;h<=H;h++){
		for(int i=1;i<=T;i++){
			for(int j=1;j<=T;j++)cout<<A1[h](i,j)<<(j==T?'\n':' ');
		}
	}

	update();
	for(int t=0;t<21;t++){
		Mat&p=*par[t];
		for(int i=1;i<=p.r;i++){
			for(int j=1;j<=p.c;j++)cout<<p(i,j)<<(j==p.c?'\n':' ');
		}
	}

	cin>>m>>l;
	vector<int> cur(l+1,0),out;
	for(int i=1;i<=l;i++)cin>>cur[i];
	for(int step=1;step<=m;step++){
		double u;
		cin>>u;
		int sz=cur.size()-1,L=min(sz,T);//only the last T tokens fit
		tok.assign(L+1,0);
		for(int i=1;i<=L;i++)tok[i]=cur[sz-L+i];
		forward(false);
		int pick=C;
		double S=0;
		for(int c=1;c<=C;c++){
			S+=prob(len,c);
			if(S>u){pick=c;break;}
		}
		cur.push_back(pick);
		out.push_back(pick);
	}
	for(int i=0;i<(int)out.size();i++)cout<<out[i]<<(i+1==(int)out.size()?"":" ");
	cout<<endl;
	return 0;
}
