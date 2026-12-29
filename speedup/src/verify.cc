// Compares fastakt with unmodified FastJet: jet count, constituents, 4-momenta, and the full merge history.
#include "common.hh"
#include ENGINE
#include "fastjet/ClusterSequence.hh"
#include <random>
#include <set>
using namespace fastjet;
struct Res{ long ev=0,hist_same=0,njet_same=0,const_same=0,jets=0,jets_match=0,bit=0; double maxrel=0,maxdij=0; long ties=0; };
template<class C> void check(C&cl,const std::vector<double>&p,int n,double R,Res&r,Strategy s=Best){
  std::vector<PseudoJet> in; for(int i=0;i<n;i++){in.emplace_back(p[4*i],p[4*i+1],p[4*i+2],p[4*i+3]);in.back().set_user_index(i);}
  JetDefinition jd(antikt_algorithm,R,E_scheme,s); ClusterSequence cs(in,jd); cl.run(p.data(),n,R); auto jets=cs.inclusive_jets(0.0); r.ev++; r.jets+=jets.size();
  // constituents
  std::vector<std::vector<int>> A(jets.size()),B(cl.njets); std::vector<int> ca=cs.particle_jet_indices(jets); for(int i=0;i<n;i++){A[ca[i]].push_back(i);B[cl.label[i]].push_back(i);}
  std::vector<int> ord(jets.size()); std::set<std::vector<int>> SB(B.begin(),B.end()); bool all=jets.size()==(size_t)cl.njets; r.njet_same+=all;
  for(size_t j=0;j<jets.size();j++){ int l=cl.label[A[j][0]]; if(B[l]==A[j]){ r.jets_match++; const double*q=&cl.P[4*cl.jet_id[l]]; double e=0,sc=std::max(jets[j].E(),1e-300); bool same=true; double v[4]={jets[j].px(),jets[j].py(),jets[j].pz(),jets[j].E()}; for(int t=0;t<4;t++){e=std::max(e,std::fabs(q[t]-v[t])/sc); same&=q[t]==v[t];} r.maxrel=std::max(r.maxrel,e); r.bit+=same; } else all=false; }
  r.const_same+=all;
  // history: same sequence of (parents, dij)?  FJ history index -> our id
  const auto&h=cs.history(); bool hs=(int)h.size()-n==cl.nhist(); std::vector<int> map(h.size()); for(int i=0;i<n;i++)map[i]=i; int id=n;
  // Exactly equal d_iB of several beam steps: the order among them is arbitrary (FastJet's own strategies differ). Align it, but count it.
  { std::vector<int> mp(h.size()); for(int i=0;i<n;i++)mp[i]=i; int q=n; bool t=false; if(hs)for(int s2=0;s2<cl.nhist();s2++){ auto&e=h[n+s2]; if(e.parent2>=0){mp[n+s2]=q++;continue;} auto&m=cl.hist[s2]; int a=mp[e.parent1]; if(m.b<0&&m.a!=a) for(int k=s2+1;k<cl.nhist()&&cl.hist[k].b<0&&std::fabs(cl.hist[k].dij-m.dij)<=1e-15*m.dij&&h[n+k].dij==e.dij;k++) if(cl.hist[k].a==a){ std::swap(cl.hist[k],cl.hist[s2]); t=true; break; } } r.ties+=t; }
  for(int s2=0;hs&&s2<cl.nhist();s2++){ auto&e=h[n+s2]; auto&m=cl.hist[s2]; int a=map[e.parent1],b=e.parent2>=0?map[e.parent2]:-1; if(b<0)hs=m.b<0&&m.a==a; else {hs=(m.a==a&&m.b==b)||(m.a==b&&m.b==a); map[n+s2]=id++;} if(hs&&e.dij>0)r.maxdij=std::max(r.maxdij,std::fabs(m.dij-e.dij)/e.dij); }
  r.hist_same+=hs; }
void pr(const char*t,const Res&r){ printf("%-34s ev %6ld | njet %7.3f%% | all constit. %7.3f%% | jets matched %ld/%ld bit-identical %.4f%% | max p rel err %.1e | history same %7.3f%% dij err %.1e | ev. with beam-step ties %ld\n",t,r.ev,100.*r.njet_same/r.ev,100.*r.const_same/r.ev,r.jets_match,r.jets,100.*r.bit/std::max(1L,r.jets_match),r.maxrel,100.*r.hist_same/r.ev,r.maxdij,r.ties); fflush(stdout); }
int main(int c,char**v){ std::string pre=v[1]; int nev=atoi(v[2]); std::string only=c>3?v[3]:"all"; ENGINE_CLASS cl;
  if(only=="all"||only=="phys") for(int N:{50,100,200,500,1000,2000,5000}){ Events E; E.load(pre+std::to_string(N)+".bin"); for(double R:{0.4,0.8}){ Res r; int ne=std::min(E.nev,N>=5000?nev/4:N>=2000?nev/2:nev); for(int e=0;e<ne;e++){std::vector<double> p(E.ev(e),E.ev(e)+4*N); check(cl,p,N,R,r);} char t[80]; sprintf(t,"LHC-like N=%d R=%.1f",N,R); pr(t,r);} }
  if(only=="all"||only=="edge"){ std::mt19937_64 g(7); std::uniform_real_distribution<double> u(0,1); auto add=[&](std::vector<double>&p,double pt,double y,double f,double m){double mt=sqrt(pt*pt+m*m);p.insert(p.end(),{pt*cos(f),pt*sin(f),mt*sinh(y),mt*cosh(y)});};
    const char*nm[]={"uniform random","collinear splittings 1e-3..1e-9","ultra-soft ghosts (1e-30 GeV)","phi = 0/2pi wrap-around","phi = +-pi","single dense core (R<0.4)","forward |y| up to 12","widely varying R, any N 1..300","N = 1..8","high multiplicity N=20000"};
    for(int k=0;k<10;k++){ Res r; int ne=k==9?6:nev; for(int e=0;e<ne;e++){ std::vector<double> p; double R=(e&1)?0.4:0.8; int n=k==8?1+int(8*u(g)):k==9?20000:k==7?1+int(300*u(g)):100+int(900*u(g)); if(k==7)R=0.05+2.9*u(g);
        for(int i=0;i<n;i++){ double pt=exp(-3*log(1e-3+u(g)))*0.3*0+0.2-1.0*log(u(g)+1e-12),y=10*u(g)-5,f=6.283185307179586*u(g),m=(g()&1)?0.13957:0; 
          if(k==1&&i&&(i&1)){ int q=int(4*(i-1)); double z=u(g),ep=pow(10,-3-6*u(g)); PseudoJet a(p[q],p[q+1],p[q+2],p[q+3]); pt=a.pt()*z+1e-3;y=a.rap()+ep*(u(g)-.5);f=a.phi()+ep*(u(g)-.5);m=0; }
          if(k==2&&(i%3))pt=1e-30*(1+u(g)); if(k==3)f=(g()&1?1:-1)*0.3*u(g)*pow(10,-double(g()%8)); if(k==4)f=3.14159265358979+(g()&1?1:-1)*0.3*u(g)*pow(10,-double(g()%8)); if(k==5){y=0.4*(u(g)-.5);f=1+0.4*(u(g)-.5);} if(k==6)y=24*u(g)-12;
          add(p,pt,y,f,m);} check(cl,p,n,R,r);} pr(nm[k],r);} } }
