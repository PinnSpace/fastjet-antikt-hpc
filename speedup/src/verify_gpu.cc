// Compares fastakt with unmodified FastJet: jet count, constituents, 4-momenta, and the full merge history.
#include "common.hh"
#include "fastakt_batch.hh"
#include "fastakt_gpu.hh"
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
// presents one lane of a batch through the interface that check() expects
struct Lane{ int njets=0; faktb::Event*e=nullptr; const double*P=nullptr; const int*jet_id=nullptr,*label=nullptr; std::vector<fakt5::Merge> hist; int nhist()const{return hist.size();}
  void set(faktb::Event&x,double R){ e=&x; njets=x.njets; P=x.P; jet_id=x.jet_id; label=x.label; faktb::Batch8::full_history(x,R,hist); } void run(const double*,int,double){} };
struct Group{ faktb::Batch8 B; Lane L; std::vector<std::vector<double>> ev; void add(const std::vector<double>&p,int n,double R,Res&r){ ev.push_back(p); if(ev.size()==8)flush(R,r); (void)n; }
  void flush(double R,Res&r){ if(ev.empty())return; const double*p[8]; int n[8]; for(size_t i=0;i<ev.size();i++){p[i]=ev[i].data();n[i]=ev[i].size()/4;} B.run(p,n,ev.size(),R); for(size_t i=0;i<ev.size();i++){ L.set(B.ev[i],R); check(L,ev[i],n[i],R,r); } ev.clear(); } };
// GPU results in the shape check() wants; momenta are the GPU's own (jets) , dij are recomputed on the host
struct GG{ faktg::Gpu g{"speedup/src"}; std::map<int,faktg::Slot> sl; faktb::Event e; fakt5::Clusterer slow; Lane L; std::vector<std::vector<double>> ev; long fallback=0,badP=0; static constexpr int B=80;
  void add(const std::vector<double>&p,int,double,Res&){ ev.push_back(p); }
  void flush(double R,Res&r){ if(ev.empty())return; std::map<int,std::vector<int>> by; for(size_t i=0;i<ev.size();i++)by[g.cls(ev[i].size()/4)].push_back(i);
    for(auto&kv:by){ const int nm=kv.first; if(!sl.count(nm))sl[nm]=g.make(nm>1000?256:nm>255?1024:4096,nm>1000?256*nm:nm>255?1024*nm:4096*nm,nm); auto&s=sl[nm]; s.ev=0;s.np=0;s.off[0]=0; std::vector<int> id; for(int i:kv.second){ std::copy(ev[i].begin(),ev[i].end(),s.in+4*s.np); s.np+=ev[i].size()/4; s.off[++s.ev]=s.np; id.push_back(i);} g.upload(s);g.launch(s,R,nm);g.download(s);g.wait(s);
      for(int k=0;k<s.ev;k++){ const auto&p=ev[id[k]]; const int n=p.size()/4,o=s.off[k]; if(s.head[4*k]<0){ fallback++; check(slow,p,n,R,r); continue; } const int nj=s.head[4*k],nm2=s.head[4*k+1],bs=s.head[4*k+2]; e.n=n;e.nmerge=nm2;e.njets=nj; size_t cp=2*n+8; e.P.need(4*cp);e.label.need(cp);e.jet_id.need(n+4);e.hist.need(2*cp); std::copy(p.begin(),p.end(),(double*)e.P);
        std::vector<char> dead(n+nm2,0); auto kin=[&](int i,double&y,double&f,double&kk){const double*q=e.P+4*i;double k2=q[0]*q[0]+q[1]*q[1];fakt::rap_phi_scalar(q[0],q[1],q[2],q[3],k2,y,f);kk=1/k2;};
        for(int t=0;t<nm2;t++){ unsigned h=s.hist[o+t]; int a=h&0xffff,b=h>>16; dead[a]=dead[b]=1; for(int j=0;j<4;j++)e.P[4*(n+t)+j]=e.P[4*a+j]+e.P[4*b+j]; double y1,f1,k1,y2,f2,k2; kin(a,y1,f1,k1);kin(b,y2,f2,k2); double df=std::fabs(f1-f2); df=std::min(df,fakt::kTwoPi-df); e.hist[t]={a,b,std::min(k1,k2)*(df*df+(y1-y2)*(y1-y2))/(R*R)}; }
        int q=0; for(int i=0;i<n+nm2;i++)if(!dead[i]){ e.jet_id[q]=i; if(q<nj&&memcmp(e.P+4*i,s.jets+4*(bs+q),32))badP++; q++; } if(q!=nj)badP++; for(int i=0;i<n;i++)e.label[i]=s.label[o+i]; L.set(e,R); check(L,p,n,R,r); } } ev.clear(); } };
int main(int c,char**v){ std::string pre=v[1]; int nev=atoi(v[2]); std::string only=c>3?v[3]:"all"; GG G;
  if(only=="all"||only=="phys") for(int N:{50,100,200,500,1000,2000,5000}){ Events E; E.load(pre+std::to_string(N)+".bin"); for(double R:{0.4,0.8}){ Res r; int ne=std::min(E.nev,N>=5000?nev/4:N>=2000?nev/2:nev); for(int e=0;e<ne;e++){std::vector<double> p(E.ev(e),E.ev(e)+4*N); G.add(p,N,R,r);} G.flush(R,r); char t[80]; sprintf(t,"LHC-like N=%d R=%.1f",N,R); pr(t,r);} }
  if(only=="all"||only=="edge"){ std::mt19937_64 g(7); std::uniform_real_distribution<double> u(0,1); auto add=[&](std::vector<double>&p,double pt,double y,double f,double m){double mt=sqrt(pt*pt+m*m);p.insert(p.end(),{pt*cos(f),pt*sin(f),mt*sinh(y),mt*cosh(y)});};
    const char*nm[]={"uniform random","collinear splittings 1e-3..1e-9","ultra-soft ghosts (1e-30 GeV)","phi = 0/2pi wrap-around","phi = +-pi","single dense core (R<0.4)","forward |y| up to 12","widely varying R, any N 1..300","N = 1..8","high multiplicity N=3000..5900"};
    for(int k=0;k<10;k++){ Res r; double Rv=0.4,Rl=0; int ne=k==9?nev/4:nev; for(int e=0;e<ne;e++){ std::vector<double> p; double R=((e>>3)&1)?0.4:0.8; int n=k==8?1+int(8*u(g)):k==9?3000+int(2900*u(g)):k==7?1+int(300*u(g)):100+int(900*u(g)); if(k==7&&e%8==0)Rv=0.05+1.45*u(g); if(k==7)R=Rv;
        for(int i=0;i<n;i++){ double pt=exp(-3*log(1e-3+u(g)))*0.3*0+0.2-1.0*log(u(g)+1e-12),y=10*u(g)-5,f=6.283185307179586*u(g),m=(g()&1)?0.13957:0; 
          if(k==1&&i&&(i&1)){ int q=int(4*(i-1)); double z=u(g),ep=pow(10,-3-6*u(g)); PseudoJet a(p[q],p[q+1],p[q+2],p[q+3]); pt=a.pt()*z+1e-3;y=a.rap()+ep*(u(g)-.5);f=a.phi()+ep*(u(g)-.5);m=0; }
          if(k==2&&(i%3))pt=1e-30*(1+u(g)); if(k==3)f=(g()&1?1:-1)*0.3*u(g)*pow(10,-double(g()%8)); if(k==4)f=3.14159265358979+(g()&1?1:-1)*0.3*u(g)*pow(10,-double(g()%8)); if(k==5){y=0.4*(u(g)-.5);f=1+0.4*(u(g)-.5);} if(k==6)y=24*u(g)-12;
          add(p,pt,y,f,m);} if(e%8==0&&e)G.flush(Rl,r); Rl=R; G.add(p,n,R,r);} G.flush(Rl,r); pr(nm[k],r);} }  printf("# fallback to CPU: %ld events; jets whose GPU momentum differs from host sum: %ld\n",G.fallback,G.badP); }
