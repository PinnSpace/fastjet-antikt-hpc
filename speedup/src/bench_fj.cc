// Baseline: unmodified FastJet. Timed: ClusterSequence constructor + inclusive_jets(0).
// NOT timed: PseudoJet construction from (px,py,pz,E), destruction (both favour FastJet).
#include "common.hh"
#include "fastjet/ClusterSequence.hh"
using namespace fastjet;
int main(int c,char**v){ int nuse=atoi(v[1]); double budget=atof(v[2]); 
  printf("%6s %4s %10s %10s %10s %10s %8s %6s\n","N","R","Best_us","FJ35_us","Plain_us","Tiled_us","ns/part","strat");
  for(int N:{50,100,200,500,1000,2000,5000}){ Events E; if(!E.load(std::string(v[3])+std::to_string(N)+".bin"))return 1;
    for(double R:{0.4,0.8}){ double t[4]; int used=0; int k=0;
      for(Strategy s:{Best,BestFJ35,N2Plain,N2Tiled}){ if(s==N2Plain&&N>1000){t[k++]=0;continue;}
        JetDefinition jd(antikt_algorithm,R,E_scheme,s); int ne=std::min(nuse,E.nev); std::vector<std::vector<float>> T(ne);
        std::vector<std::vector<PseudoJet>> in(ne); for(int e=0;e<ne;e++)for(int i=0;i<N;i++){const double*p=E.ev(e)+4*i;in[e].emplace_back(p[0],p[1],p[2],p[3]);}
        double end=now()+budget; int rep=0; double sink=0;
        while(rep<4||now()<end){ for(int e=0;e<ne;e++){ double a=now(); { ClusterSequence cs(in[e],jd); auto j=cs.inclusive_jets(0.0); double b=now(); sink+=j.size(); if(rep)T[e].push_back(1e6*(b-a)); if(k==0)used=cs.strategy_used(); } } rep++; }
        std::vector<float> m; for(auto&x:T)m.push_back(median(x)); t[k++]=median(m); if(sink<0)puts(""); }
      printf("%6d %4.1f %10.2f %10.2f %10.2f %10.2f %8.1f %6d\n",N,R,t[0],t[1],t[2],t[3],1e3*t[0]/N,used); fflush(stdout); } } }
