// Batched throughput: unmodified FastJet and fastakt on 1..8 threads (OpenMP), interleaved rounds, medians.
// Both read ready input and drop results in thread-local storage. FastJet's PseudoJet input is built outside the timing.
#include "common.hh"
#include "fastakt.hh"
#include "fastjet/ClusterSequence.hh"
#include <omp.h>
#include <memory>
#include <cmath>
using namespace fastjet;
struct alignas(128) Arena{ fakt5::Clusterer one; fakt::Engine eight; long jets=0; char pad[128]; };
int main(int c,char**v){ std::string pre=v[1]; const int nevWanted=atoi(v[2]),rounds=c>3?atoi(v[3]):5; const int only=c>4?atoi(v[4]):0; const bool fj=!getenv("NOFJ");
  std::vector<std::unique_ptr<Arena>> ar(8); 
  printf("%5s %4s %6s %-16s","N","R","events","us/event at T="); for(int T:{1,2,4,8})printf("%9d",T); puts("");
  for(int N:{50,100,200,500,1000,2000,5000}){ if(only&&N!=only)continue; Events E; E.load(pre+std::to_string(N)+".bin"); const int nev=nevWanted; const size_t st=4*size_t(N);
    // more events than on file: rotate copies in phi so that every event is different
    std::vector<double> in(st*nev); for(int e=0;e<nev;e++){ const double*s=E.ev(e%E.nev); const double a=0.7*(e/E.nev),ca=cos(a),sa=sin(a); for(int i=0;i<N;i++){ double*d=&in[st*e+4*i]; d[0]=ca*s[4*i]-sa*s[4*i+1]; d[1]=sa*s[4*i]+ca*s[4*i+1]; d[2]=s[4*i+2]; d[3]=s[4*i+3]; } }
    const int nfj=std::min(nev,N>=2000?250:1000); std::vector<std::vector<PseudoJet>> pj; if(fj){ pj.resize(nfj); for(int e=0;e<nfj;e++)for(int i=0;i<N;i++){const double*d=&in[st*e+4*i];pj[e].emplace_back(d[0],d[1],d[2],d[3]);} }
    for(double R:{0.4,0.8}){ std::vector<double> t[4][4]; long ck[4]={}; 
      for(int r=-1;r<rounds;r++) for(int k=0;k<4;k++){ const int T=1<<k;
        for(int w=0;w<4;w++){ if(w==0&&!fj)continue;  long nj=0; const int ne=w==0?nfj:nev; const double t0=now();
          #pragma omp parallel num_threads(T) reduction(+:nj)
          { const int id=omp_get_thread_num(); if(!ar[id])ar[id].reset(new Arena); Arena&A=*ar[id]; 
            if(w==0){ const JetDefinition jd(antikt_algorithm,R);
              #pragma omp for schedule(dynamic,4)
              for(int e=0;e<ne;e++){ ClusterSequence cs(pj[e],jd); nj+=cs.inclusive_jets(0.0).size(); } }
            else if(w==1){
              #pragma omp for schedule(dynamic,8)
              for(int e=0;e<ne;e++){ A.one.run(&in[st*e],N,R); nj+=A.one.njets; } }
            else { const int G=w==3?1:fakt::Engine::group(N,R,T);
              #pragma omp for schedule(dynamic,1)
              for(int b=0;b<ne;b+=G){ const double*p[8];int n[8]; int L=std::min(G,ne-b); for(int l=0;l<L;l++){p[l]=&in[st*(b+l)];n[l]=N;} A.eight.run(p,n,L,R,[&](int,const fakt::Result&r){nj+=r.njets;}); } } }
          const double dt=(now()-t0)/ne*1e6; ck[w]=nj; if(r>=0)t[w][k].push_back(dt); } }
      const char*nm[]={"FastJet Best","fakt single(v5)","fakt batch","fakt one by one"}; for(int w=0;w<4;w++){ if(t[w][0].empty())continue; printf("%5d %4.1f %6d %-16s",N,R,w?nev:nfj,nm[w]); for(int k=0;k<4;k++)printf("%9.3f",median(t[w][k])); printf("   jets %ld\n",ck[w]); } fflush(stdout); } } }
