// Random events through both batch engines, in groups and one by one, against the single-event engine (which verify.cc
// compares with FastJet). Much faster than FastJet itself, so it reaches errors of one event in 10^5.
// usage: verify_stress SHAPE SEED SECONDS. shapes: 0 LHC-like |y|<5, N 600-1000; 1 one dense core; 2 small events;
// 3 |y|<5, any N; 4 N 1000-3000; 5 collinear clusters. Exit code 1 if any event differs.
#include "fastakt_batch3.hh"
#include "common.hh"
#include <random>
int main(int c,char**v){ const int shape=atoi(v[1]); std::mt19937_64 g(atoi(v[2])); const double T=atof(v[3]); std::uniform_real_distribution<double> u(0,1); faktc::Batch8 A; faktd::Batch B; fakt5::Clusterer C; long ne=0,bad[3]={}; const double t0=now();
  while(now()-t0<T){ std::vector<std::vector<double>> p(8); const double*pp[8]; int n[8]; const double R=u(g)<.4?.4:u(g)<.6?.8:.1+1.2*u(g);
    for(int e=0;e<8;e++){ n[e]=shape==0?600+int(400*u(g)):shape==1?100+int(900*u(g)):shape==2?1+int(200*u(g)):shape==4?1000+int(2000*u(g)):1+int(990*u(g)); double y0=0,f0=0; for(int i=0;i<n[e];i++){ double pt=.2-log(u(g)+1e-12)*(u(g)<.02?20:.6),y=10*u(g)-5,f=fakt::kTwoPi*u(g); if(shape==1){y=.4*(u(g)-.5);f=1+.4*(u(g)-.5);} if(shape==5){ if(i%6==0){y0=y;f0=f;} else { const double s=pow(10,-1-8*u(g)); y=y0+s*(u(g)-.5);f=f0+s*(u(g)-.5); } } p[e].insert(p[e].end(),{pt*cos(f),pt*sin(f),pt*sinh(y),pt*cosh(y)}); } pp[e]=p[e].data(); }
    const bool lock=shape!=4; if(lock)A.run(pp,n,8,R); B.run(pp,n,8,R); faktd::Batch&S=B; std::vector<std::vector<int>> lab(8); std::vector<int> nj(8); for(int e=0;e<8;e++){ lab[e].assign(B.ev[e].label.p,B.ev[e].label.p+n[e]); nj[e]=B.ev[e].njets; }
    for(int e=0;e<8;e++){ C.run(pp[e],n[e],R); auto same=[&](int k,const int*l){ if(k!=C.njets)return false; std::vector<int> m(k,-1); for(int i=0;i<n[e];i++){ int&x=m[C.label[i]]; if(x<0)x=l[i]; if(x!=l[i])return false; } return true; }; ne++; if(lock)bad[0]+=!same(A.ev[e].njets,A.ev[e].label); bad[1]+=!same(nj[e],lab[e].data()); S.run(pp+e,n+e,1,R); bad[2]+=!same(S.ev[0].njets,S.ev[0].label); } }
  printf("shape %d: %ld events; differing jets: batch2 %ld, batch3 %ld, batch3 one by one %ld\n",shape,ne,bad[0],bad[1],bad[2]); return bad[0]||bad[1]||bad[2]; }
