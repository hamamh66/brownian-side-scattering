// Independent transport kernel. Mie amplitudes are read from a shared table.
// Run from the Python driver, which also defines the grid and binning.
#include <random>
#include <complex>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace std;
using C=complex<double>;
struct R {double x,y,z;
 R operator+(R b)const{return{x+b.x,y+b.y,z+b.z};}
 R operator*(double a)const{return{x*a,y*a,z*a};}
 double dot(R b)const{return x*b.x+y*b.y+z*b.z;}
 R cross(R b)const{return{y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 R unit()const{return *this*(1/sqrt(dot(*this)));}
};
struct E{C x,y,z; C proj(R a)const{return x*a.x+y*a.y+z*a.z;}};
const int N=16000;
C S[N+1],P[N+1];double cdf[N+1];
C interp(C* A,double t){int j=min(N-1,int(t));return A[j]+(A[j+1]-A[j])*(t-j);}
E scatter(R d,R u,E e,double scale){
 R h=d.cross(u).unit(),a=h.cross(d),b=h.cross(u);
 double t=clamp((1+d.dot(u))*N/2.,0.,double(N));
 C p=e.proj(a)*interp(P,t)*scale,s=e.proj(h)*interp(S,t)*scale;
 return {p*b.x+s*h.x,p*b.y+s*h.y,p*b.z+s*h.z};
}
int main(int argc,char**argv){
 int batches=atoi(argv[1]),paths=atoi(argv[2]);double mu,albedo;
 cin>>mu>>albedo;
 for(int j=0;j<=N;j++){double a,b,c,d;cin>>a>>b>>c>>d>>cdf[j];S[j]={a,b};P[j]={c,d};}
 if(!cin)return 1;
 cout<<setprecision(16);
 for(int l=0;l<batches;l++){
 double data[2][6][5][50][2]={};
 mt19937_64 rng(84731+1297*l);normal_distribution<double> g(0,.3);
 auto U=[&](){return generate_canonical<double,53>(rng);};
 for(int it=0;it<paths;it++){
 R r={g(rng),g(rng),0},d={0,0,1};E e[2]={ {1.,0.,0.},{0.,1.,0.} };
 double weight=1;
 for(int o=0;o<80;o++){
 r=r+d*(-log(1-U())/mu);
 if(abs(r.x)>5||abs(r.y)>15||r.z<0||r.z>10)break;
 weight*=albedo;
 double t=.05/1.33*sqrt(U()),a=6.283185307179586*U();
 R u={sqrt(1-t*t),t*cos(a),t*sin(a)};
 double L=(5-r.x)/u.x,y=r.y-r.x*u.y/u.x,z=r.z-r.x*u.z/u.x;
 if(abs(y)<2.5&&z>=0&&z<5){
 double w=weight*exp(-mu*L);
 for(int j=0;j<2;j++){
 E v=scatter(d,u,e[j],1);
 double *bin=data[j][min(o,5)][int(z)][int((y+2.5)*10)];
 bin[0]+=w*(norm(v.y)+norm(v.z));bin[1]+=2*w*imag(conj(v.y)*v.z);
 }}
 double h=U();int i=clamp(int(lower_bound(cdf,cdf+N+1,h)-cdf),1,N);
 double dt=cdf[i]-cdf[i-1],c=2*(i-1+(h-cdf[i-1])/dt)/N-1;
 // Always rotate from the actual direction, including near both poles.
 R p=d.cross(abs(d.x)<.8?R{1,0,0}:R{0,1,0}).unit(),q=d.cross(p);
 double b=6.283185307179586*U();
 R v=(d*c+(p*cos(b)+q*sin(b))*sqrt(max(0.,1-c*c))).unit();
 double scale=1/sqrt(.25*(norm(S[i])+norm(P[i])+norm(S[i-1])+norm(P[i-1])));
 for(auto &f:e)f=scatter(d,v,f,scale);
 d=v;
 }}
 for(auto &j:data)for(auto&o:j)for(auto&z:o)for(auto&y:z)cout<<y[0]<<" "<<y[1]<<"\n";
 }
}
