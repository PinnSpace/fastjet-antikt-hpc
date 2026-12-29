// Measures the FP32 kinematics of the batch engines (faktc::kin32) against the FP64 kinematics that decides ties, and
// compares the error with the margins the engines use. Both numbers must stay below 1.
// A distance vector is off by at most 2 sqrt(ey^2+ef^2) from the two jets, plus the rounding of the difference.
#include "fastakt_batch3.hh"
#include <random>
#include <thread>
#include <cstdio>
int main(int c,char**v){ const long n=(c>1?atol(v[1]):40000000)/4; struct M{ double y=0,f=0,k=0,m2=0,m3=0; } m[4]; std::vector<std::thread> th;
  for(int t=0;t<4;t++)th.emplace_back([&,t]{ std::mt19937_64 g(t+1); std::uniform_real_distribution<double> u(0,1); M&a=m[t]; alignas(32) double p[8][4]; for(long i=0;i<n;i+=8){ __m128 q[8]; double Y[8],F[8],K[8];
      for(int j=0;j<8;j++){ const long h=i+j; const double pt=pow(10,-6.5+13*u(g)),ms=h%3==0?0:pt*pow(10,-4+5*u(g)),y=(h&1?12:38)*(u(g)-.5); double f=6.283185307179586*u(g); if(h%7==0)f=0.7853981633974483*int(8*u(g))+1e-4*(u(g)-.5); const double mt=sqrt(pt*pt+ms*ms); p[j][0]=pt*cos(f);p[j][1]=pt*sin(f);p[j][2]=mt*sinh(y);p[j][3]=mt*cosh(y); const __m256d w=_mm256_load_pd(p[j]); q[j]=faktc::lc(w); fakt5::FastKinematics()(w,Y[j],F[j],K[j]); }
      __m256 ry,rk; __m256i rf; faktc::kin8(q,ry,rf,rk); alignas(32) float y[8],k[8]; alignas(32) int f[8]; _mm256_store_ps(y,ry);_mm256_store_ps(k,rk);_mm256_store_si256((__m256i*)f,rf);
      for(int j=0;j<8;j++){ const double S=faktc::S,ey=fabs(y[j]/S-Y[j]),ef=fabs(remainder(unsigned(f[j])/S-F[j],fakt::kTwoPi)),ay=fabs(Y[j]); if(ay>faktc::YMAX)continue; const double round=6e-8*2.4,e=2*sqrt(ey*ey+ef*ef)+round;   // differences up to R+... = 2.4 are rounded once
        a.y=std::max(a.y,ey);a.f=std::max(a.f,ef);a.k=std::max(a.k,fabs(k[j]/K[j]-1)); a.m2=std::max(a.m2,e/faktc::ERR); a.m3=std::max(a.m3,e/(1e-6+1.6e-7*ay)); } } });
  for(auto&t:th)t.join(); M r; for(auto&a:m){ r.y=std::max(r.y,a.y);r.f=std::max(r.f,a.f);r.k=std::max(r.k,a.k);r.m2=std::max(r.m2,a.m2);r.m3=std::max(r.m3,a.m3); }
  printf("%ld jets, |y|<=20: max error rapidity %.2e, azimuth %.2e, 1/pt^2 %.2e relative (margin %.0e: %.2f)\nerror/margin of a distance vector: batch2 %.2f, batch3 %.2f\n",4*n,r.y,r.f,r.k,double(faktc::EPSK),2*r.k/faktc::EPSK,r.m2,r.m3); return !(r.m2<1&&r.m3<1&&2*r.k<faktc::EPSK); }
