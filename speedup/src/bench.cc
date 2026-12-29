// Single-thread latency: unmodified FastJet vs fastakt, interleaved event by event in the same process.
// Ours is timed from raw (px,py,pz,E) to history + jets + constituent labels.
#include "common.hh"
#include ENGINE
#include "fastjet/ClusterSequence.hh"
using namespace fastjet;
int main(int c,char**v){ int nuse=atoi(v[1]); double budget=atof(v[2]); std::vector<int> Ns={50,100,200,500,1000,2000,5000}; if(c>4){Ns={atoi(v[4])};} ENGINE_CLASS cl; bool fj=!getenv("NOFJ");
  printf("%6s %4s %11s %11s %9s %8s\n","N","R","FastJet_us","ours_us","ns/part","speedup");
  for(int N:Ns){ Events E; if(!E.load(std::string(v[3])+std::to_string(N)+".bin"))return 1; int ne=std::min(nuse,E.nev);
    for(double R:{0.4,0.8}){ JetDefinition jd(antikt_algorithm,R); std::vector<std::vector<float>> T(ne),U(ne); std::vector<std::vector<PseudoJet>> in(ne);
      for(int e=0;e<ne;e++)for(int i=0;i<N;i++){const double*p=E.ev(e)+4*i;in[e].emplace_back(p[0],p[1],p[2],p[3]);} double s=0;
#ifdef FAKT_STATS
      cl.st=std::decay_t<decltype(cl.st)>();
#endif
      double end=now()+budget; int rep=0; while(rep<4||now()<end){ // alternate blocks, first pass is warm-up
        if(fj&&(rep&1)==0) for(int e=0;e<ne;e++){ double a=now(); ClusterSequence cs(in[e],jd); auto j=cs.inclusive_jets(0.0); double b=now(); s+=j.size(); if(rep)U[e].push_back(1e6*(b-a)); }
        for(int e=0;e<ne;e++){ double a=now(); cl.run(E.ev(e),N,R); double b=now(); s+=cl.njets; if(rep)T[e].push_back(1e6*(b-a)); } rep++; }
      std::vector<float> a,b; for(auto&x:T)a.push_back(median(x)); if(fj)for(auto&x:U)b.push_back(median(x)); double t=median(a),u=fj?median(b):0;
      printf("%6d %4.1f %11.2f %11.2f %9.1f %7.2fx\n",N,R,u,t,1e3*t/N,u/t);
#ifdef FAKT_STATS
      auto&q=cl.st; double k=1.0/(double(rep)*ne*N); cl.st.print(k,N);
#endif
      fflush(stdout); if(s<0)puts(""); } } }
