#include "fastakt_batch.hh"
#include "common.hh"
#ifdef FAKT_STATS
faktb::BStats faktb::bst;
#endif
int main(int c,char**v){ faktb::Batch8 B; for(int N:{50,100,200,500,1000})for(double R:{0.4,0.8}){ Events E; E.load(std::string(v[1])+std::to_string(N)+".bin"); int ne=std::min(E.nev,std::max(80,50000/N))&~7; std::vector<double> T; double s=0; int n8[8]; for(int&x:n8)x=N;
#ifdef FAKT_STATS
 faktb::bst=faktb::BStats();
#endif
 for(int r=0;r<13;r++){ double a=now(); for(int e=0;e<ne;e+=8){ const double*p[8]; for(int l=0;l<8;l++)p[l]=E.ev(e+l); B.run(p,n8,8,R); s+=B.ev[0].njets;} T.push_back((now()-a)*1e9/ne/N);} std::sort(T.begin(),T.end()); printf("N=%4d R=%.1f %6.1f ns/particle",N,R,T[3]);
#ifdef FAKT_STATS
 auto&b=faktb::bst; double k=1/(13.0*ne*N); printf("  steps*8 %.3f queries %.3f research %.3f ambigNN %.4f ambigD %.4f ann %.4f expired %.4f fallback events %ld",b.steps*8*k,b.queries*k,b.research*k,b.ambigNN*k,b.ambigD*k,b.ann*k,b.expired*k,b.fallback);
#endif
 puts(s<0?"!":""); } }
