// Random events through both batch engines, in groups and one by one, against the single-event engine (which verify.cc
// compares with FastJet). Much faster than FastJet itself, so it reaches errors of one event in 10^5.
// usage: verify_stress SHAPE SEED SECONDS. shapes: 0 LHC-like |y|<5, N 600-1000; 1 one dense core; 2 small events;
// 3 |y|<5, any N; 4 N 1000-3000; 5 collinear clusters. Exit code 1 if any event differs.
#include "fastakt.hh"
#include "common.hh"
#include <random>

using Engine = fakt::Engine;
static_assert(Engine::select(300, .8, 4) == Engine::Path::lockstep);
static_assert(Engine::select(300, .8, 3) == Engine::Path::interleaved);
static_assert(Engine::select(301, .8, 8) == Engine::Path::interleaved);
static_assert(Engine::group(700, .4, 8) == 8 && Engine::group(701, .4, 8) == 1);
static_assert(Engine::select(2000, .4, 1) == Engine::Path::interleaved);
static_assert(Engine::select(2001, .4, 1) == Engine::Path::single);
static_assert(Engine::select(2000, .8, 1) == Engine::Path::single);
static_assert(Engine::select(5000, .8, 1) == Engine::Path::single);

int main(int c,char**v){ const int shape=atoi(v[1]); std::mt19937_64 g(atoi(v[2])); const double T=atof(v[3]); std::uniform_real_distribution<double> u(0,1); faktc::Batch8 A; faktd::Batch B,S; fakt5::Clusterer C; long ne=0,bad[3]={}; const double t0=now();
  while(now()-t0<T){ std::vector<std::vector<double>> p(8); const double*pp[8]; int n[8]; const double R=u(g)<.4?.4:u(g)<.6?.8:.1+1.2*u(g);
    for(int e=0;e<8;e++){ n[e]=shape==0?600+int(400*u(g)):shape==1?100+int(900*u(g)):shape==2?1+int(200*u(g)):shape==4?1000+int(2000*u(g)):1+int(990*u(g)); double y0=0,f0=0; for(int i=0;i<n[e];i++){ double pt=.2-log(u(g)+1e-12)*(u(g)<.02?20:.6),y=10*u(g)-5,f=fakt::kTwoPi*u(g); if(shape==1){y=.4*(u(g)-.5);f=1+.4*(u(g)-.5);} if(shape==5){ if(i%6==0){y0=y;f0=f;} else { const double s=pow(10,-1-8*u(g)); y=y0+s*(u(g)-.5);f=f0+s*(u(g)-.5); } } p[e].insert(p[e].end(),{pt*cos(f),pt*sin(f),pt*sinh(y),pt*cosh(y)}); } pp[e]=p[e].data(); }
    const bool lock=shape!=4; if(lock)A.run(pp,n,8,R); B.run(pp,n,8,R);
    for(int e=0;e<8;e++){
      C.run(pp[e],n[e],R);
      auto same=[&](const auto &event, auto momentum) {
        if(event.njets!=C.njets) return false;
        std::vector<int> forward(C.njets,-1), reverse(C.njets,-1);
        for(int i=0;i<n[e];++i){
          const int a=C.label[i], b=event.label[i];
          if(a<0 || a>=C.njets || b<0 || b>=C.njets) return false;
          if(forward[a]>=0){
            if(forward[a]!=b) return false;
            continue;
          }
          if(reverse[b]>=0) return false;
          forward[a]=b; reverse[b]=a;
          const double *p=C.P.p+4*C.jet_id[a], *q=momentum(event.jet_id[b]);
          for(int j=0;j<4;++j)
            if(!(std::abs(p[j]-q[j])/std::max(p[3],1e-300)<=2.2e-16)) return false;
        }
        return true;
      };
      ++ne;
      if(lock) bad[0]+=!same(A.ev[e],[&](int id){return A.ev[e].P.p+4*id;});
      bad[1]+=!same(B.ev[e],[&](int id){return B.ev[e].mom(id);});
      S.run(pp+e,n+e,1,R);
      bad[2]+=!same(S.ev[0],[&](int id){return S.ev[0].mom(id);});
    }
  }
  printf("shape %d: %ld events; differing jets: batch2 %ld, batch3 %ld, batch3 one by one %ld\n",shape,ne,bad[0],bad[1],bad[2]); return bad[0]||bad[1]||bad[2]; }
