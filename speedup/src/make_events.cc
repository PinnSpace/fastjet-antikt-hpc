// Builds fixed-multiplicity, LHC-like events: one hard QCD event (Pythia, ptmin 50) + min-bias pileup.
// |y|<5. If the hard event alone has >=N particles the N hardest are kept; otherwise pileup is
// overlaid and the last pileup event is randomly thinned to hit N exactly. Particle order is shuffled.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <string>
struct P{double p[4];};
typedef std::vector<P> Ev;
static std::vector<Ev> load(const std::string& cmd,size_t maxev){
  std::vector<Ev> out; Ev cur; FILE*f=popen(cmd.c_str(),"r"); char buf[512];
  while(fgets(buf,sizeof buf,f)&&out.size()<maxev){
    if(buf[0]=='#'){ if(buf[1]=='E'){ if(cur.size()) out.push_back(cur); cur.clear(); } continue; }
    char*e=buf; P q; for(int i=0;i<4;i++) q.p[i]=strtod(e,&e);
    double pt2=q.p[0]*q.p[0]+q.p[1]*q.p[1]; if(!(pt2>0)||!(q.p[3]>fabs(q.p[2])))continue;
    double y=0.5*log((q.p[3]+q.p[2])/(q.p[3]-q.p[2])); if(fabs(y)<5) cur.push_back(q);
  } pclose(f); return out; }
int main(int c,char**v){ // hard mbias.gz outprefix nev
  auto hard=load(std::string("cat '")+v[1]+"'",1000), mb=load(std::string("zcat '")+v[2]+"'",1000000);
  int nev=atoi(v[4]); size_t s=0; for(auto&e:hard)s+=e.size(); size_t m=0; for(auto&e:mb)m+=e.size();
  printf("hard %zu ev <n>=%.0f, minbias %zu ev <n>=%.0f\n",hard.size(),double(s)/hard.size(),mb.size(),double(m)/mb.size());
  auto pt2=[](const P&a){return a.p[0]*a.p[0]+a.p[1]*a.p[1];};
  for(int N:{50,100,200,500,1000,2000,5000}){ std::mt19937_64 g(1000+N);
    std::string fn=std::string(v[3])+std::to_string(N)+".bin"; FILE*f=fopen(fn.c_str(),"wb");
    int h[2]={nev,N}; fwrite(h,4,2,f);
    for(int i=0;i<nev;i++){ Ev e=hard[i%hard.size()];
      if((int)e.size()>=N){ std::sort(e.begin(),e.end(),[&](const P&a,const P&b){return pt2(a)>pt2(b);}); e.resize(N); }
      else while((int)e.size()<N){ Ev q=mb[g()%mb.size()]; double a=6.283185307179586*(g()>>11)*0x1p-53,ca=cos(a),sa=sin(a);
        for(auto&p:q.empty()?q:q){double x=p.p[0],y=p.p[1];p.p[0]=ca*x-sa*y;p.p[1]=sa*x+ca*y;}
        std::shuffle(q.begin(),q.end(),g); for(auto&p:q) if((int)e.size()<N) e.push_back(p); }
      std::shuffle(e.begin(),e.end(),g); fwrite(e.data(),sizeof(P),N,f); }
    fclose(f); } }
