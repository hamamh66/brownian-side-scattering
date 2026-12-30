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
struct Phase{C S[N+1],P[N+1];double cdf[N+1],norm0;}; Phase table[2];int species;
C interp(C* A,double t){int j=min(N-1,int(t));return A[j]+(A[j+1]-A[j])*(t-j);}
E scatter(R d,R u,E e,double scale){
 R h=d.cross(u).unit(),a=h.cross(d),b=h.cross(u);
 double t=clamp((1+d.dot(u))*N/2.,0.,double(N));
 C p=e.proj(a)*interp(table[species].P,t)*scale,s=e.proj(h)*interp(table[species].S,t)*scale;
 return {p*b.x+s*h.x,p*b.y+s*h.y,p*b.z+s*h.z};
}
constexpr double tau=6.283185307179586;
mt19937_64 rng;
double U(){return generate_canonical<double,53>(rng);}
R sphere(){double a=tau*U(),z=2*U()-1,s=sqrt(1-z*z);return {s*cos(a),s*sin(a),z};}
E axis_scatter(R axis,R u,E e){
 R p=axis+u*(-axis.dot(u));C a=e.proj(axis)*sqrt(4.5);
 return {a*p.x,a*p.y,a*p.z};
}
// Effective water/air boundary. Propagate to a collision, reflecting at box faces.
bool fly(R &r,R &d,E (&e)[2],double length,bool walls){
 for(int hit=0;hit<100;hit++){
 double tx=d.x?(copysign(5.,d.x)-r.x)/d.x:1e99,ty=d.y?(copysign(15.,d.y)-r.y)/d.y:1e99;
 double tz=d.z?((d.z>0?10.:0.)-r.z)/d.z:1e99;
 double t=min({tx,ty,tz});
 if(t>=length){r=r+d*length;return true;}
 if(!walls)return false;
 r=r+d*t;length-=t;
 R n=t==tx?R{copysign(1.,d.x),0,0}:t==ty?R{0,copysign(1.,d.y),0}:R{0,0,copysign(1.,d.z)};
 double c=n.dot(d),m=1.33;
 C ct=sqrt(C(1-m*m*(1-c*c),0)),rs=(m*c-ct)/(m*c+ct),rp=(c-m*ct)/(c+m*ct);
 double prob=min(1.,max(norm(rs),norm(rp)));if(U()>=prob)return false;
 R h=(c>1-1e-14?d.cross(abs(d.x)<.8?R{1,0,0}:R{0,1,0}):d.cross(n)).unit();
 R v=d+n*(-2*c),p=h.cross(v);
 for(auto &a:e){C f=a.proj(h)*rs/sqrt(prob),g=a.proj(h.cross(d))*rp/sqrt(prob);
 a={h.x*f+p.x*g,h.y*f+p.y*g,h.z*f+p.z*g};}d=v;
 }
 return false;
}
int main(int argc,char**argv){
 int nb=atoi(argv[1]),paths=atoi(argv[2]),mode=atoi(argv[3]); double mu,albedo,frac;
 cin>>mu>>albedo>>frac;
 for(auto &T:table){
 cin>>T.norm0;
 for(int j=0;j<=N;j++){double a,b,c,d;cin>>a>>b>>c>>d>>T.cdf[j];T.S[j]={a,b};T.P[j]={c,d};}}
 if(!cin)return 1;
 cout<<setprecision(15);
 for(int l=0;l<nb;l++){
 double data[2][3][50][4]={};
 rng.seed(928411+1297*l+100000*mode);normal_distribution<double> g(0,(mode==2||mode==5||mode==7)?1.2:.3);
 for(int it=0;it<paths;it++){
 R r={g(rng),g(rng),0},d={0,0,1};E e[2]={ {1.,0.,0.},{0.,1.,0.} };
 if(abs(r.x)>5||abs(r.y)>15)continue;
 double weight=1;
 for(int o=0;o<80;o++){
 if(!fly(r,d,e,-log(1-U())/mu,mode==1||mode>=5))break;
 weight*=albedo;
 species=U()<frac?1:0;
 auto &T=table[species];bool dip=mode==4&&U()<.1;R axis=dip?sphere():R{0,0,0};
 double t=.05/1.33*sqrt(U()),a=tau*U();
 R u={sqrt(1-t*t),t*cos(a),t*sin(a)};
 double L=(5-r.x)/u.x,y=r.y-r.x*u.y/u.x,z=r.z-r.x*u.z/u.x;
 if(abs(y)<2.5&&z>=0&&z<5&&r.z+L*u.z>=0&&r.z+L*u.z<=10){
 double w=weight*exp(-mu*L);
 for(int j=0;j<2;j++){
 E v=dip?axis_scatter(axis,u,e[j]):scatter(d,u,e[j],T.norm0);
 double *bin=data[j][min(o,2)][int((y+2.5)*10)];
 bin[0]+=w*(norm(v.y)+norm(v.z));bin[1]+=w*(norm(v.z)-norm(v.y));
 bin[2]+=2*w*real(conj(v.y)*v.z);bin[3]+=2*w*imag(conj(v.y)*v.z);
 }}
 if(dip){R v=sphere();for(auto &f:e)f=axis_scatter(axis,v,f);d=v;continue;}
 auto cdf=T.cdf;
 double h=U();int i=clamp(int(lower_bound(cdf,cdf+N+1,h)-cdf),1,N);
 double dt=cdf[i]-cdf[i-1],c=2*(i-1+(h-cdf[i-1])/dt)/N-1;
 R p=d.cross(abs(d.x)<.8?R{1,0,0}:R{0,1,0}).unit(),q=d.cross(p);
 double b=tau*U();
 R v=(d*c+(p*cos(b)+q*sin(b))*sqrt(max(0.,1-c*c))).unit();
 double scale=1/sqrt(.25*(norm(T.S[i])+norm(T.P[i])+norm(T.S[i-1])+norm(T.P[i-1])));
 for(auto &f:e)f=scatter(d,v,f,scale);
 d=v;
 }}
 for(auto &j:data)for(auto&o:j)for(auto&y:o)cout<<y[0]<<" "<<y[1]<<" "<<y[2]<<" "<<y[3]<<"\n";
 }
}
