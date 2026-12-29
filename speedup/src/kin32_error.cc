// runs the kernel's kin32/kin64 source on the CPU (same IEEE operations) and measures the error
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>
#include <thread>
#include "../../speedup/src/kinematics.hh"
using std::min; using std::max;
#define __device__
#define __forceinline__ inline
#define __noinline__ 
#define __constant__ static
template<class T,class S> T bc(S s){T t;memcpy(&t,&s,sizeof t);return t;}
#define __double_as_longlong bc<long long>
#define __longlong_as_double bc<double>
#define __float_as_int bc<int>
#define __int_as_float bc<float>
#include "kin_part.inc"
int main(){ std::vector<std::thread> th; double M[4][6]={}; for(int t=0;t<4;t++)th.emplace_back([&,t]{ std::mt19937_64 g(t+1); std::uniform_real_distribution<double> u(0,1); double*m=M[t]; for(long i=0;i<12000000;i++){ double pt=pow(10,-6.5+13*u(g)),f=6.283185307179586*u(g),y=(i&1?12:36)*(u(g)-.5),ms=(i%3==0)?0:pt*pow(10,-4+5*u(g)); if(i%7==0)f=0.7853981633974483*int(8*u(g))+1e-4*(u(g)-.5); double mt=sqrt(pt*pt+ms*ms),px=pt*cos(f),py=pt*sin(f),pz=mt*sinh(y),E=mt*cosh(y); Kin a=kin64(px,py,pz,E); K32 b=kin32(px,py,pz,E); double ry,rf; fakt::rap_phi_scalar(px,py,pz,E,px*px+py*py,ry,rf); double dy=fabs(b.y/67108864.0-a.y),df=remainder(double((unsigned)b.f)*6.283185307179586/4294967296.0-a.f,6.283185307179586); m[fabs(y)<6?0:1]=max(m[fabs(y)<6?0:1],dy); m[2]=max(m[2],fabs(df)); m[3]=max(m[3],fabs(b.k/a.k-1)); m[4]=max(m[4],fabs(a.y-ry)); m[5]=max(m[5],fabs(remainder(a.f-rf,6.283185307179586))); } }); for(auto&x:th)x.join(); for(int j=0;j<6;j++)for(int t=1;t<4;t++)M[0][j]=max(M[0][j],M[t][j]); printf("max err: y32(|y|<6) %.2e y32(|y|<18) %.2e phi32 %.2e k32(rel) %.2e | y64 vs libm %.1e phi64 vs libm %.1e\n",M[0][0],M[0][1],M[0][2],M[0][3],M[0][4],M[0][5]); }
