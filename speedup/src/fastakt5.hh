#pragma once
// fastakt v5: anti-kT (E-scheme), FP64 results, single thread, AVX2+FMA.
//
// Algorithm
//  * "The harder jet owns the pair": d_i = kt2_i*min(R^2, dR^2 to nearest jet that is not harder than i).
//    min_i d_i equals FastJet's min over all d_ij,d_iB. A merged jet is (for R<pi/2) harder than its parents,
//    so it practically never has to be announced to other jets.
//  * Lower bounds instead of neighbours: initially a particle only gets a cheap FP32 lower bound on d_i. Most
//    particles are absorbed by something harder before they reach the top and never need a real search.
//    The same mechanism covers jets whose neighbour has vanished.
//  * Seed chains: a jet that is again the global minimum after a recombination stays in registers; neither the
//    minimum tracker nor the tiles are touched until the chain ends.
//  * Certified shortlist: only the seed moves during a chain. One full scan stores the jets within rho of the
//    seed; after a displacement delta every other jet is still at least rho-delta away, so a neighbour closer than
//    that is the true one. The same scan bounds the displacement up to which no harder jet needs an announcement.
//    If a certificate fails, the full search runs.
// Hardware
//  * Searches run on an FP32 mirror (8 lanes) that only *selects candidates*, with an error margin that provably
//    contains the true nearest neighbour; the decision and the stored value are FP64.
//  * A neighbourhood is 3 straight runs of memory (phi rows, contiguous in y); ghost rows/columns in the start
//    table remove all clamping. A fixed number of vectors is read per run: over-reading is harmless and leaves
//    nothing to mispredict.
#include "kinematics.hh"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <new>
#include <algorithm>
#include <limits>
#ifndef F5_DENSE
#define F5_DENSE 64
#endif
#ifndef F5_W1
#define F5_W1 3.6
#endif
#ifndef F5_W2
#define F5_W2 9.0
#endif
#ifndef F5_LIST_AFTER
#define F5_LIST_AFTER 2
#endif
#ifndef F5_LIST_AIM
#define F5_LIST_AIM 48
#endif
#ifndef F5_LIST_MU
#define F5_LIST_MU 70
#endif
#ifndef F5_REB
#define F5_REB 0.5
#endif
namespace fakt5 {
using namespace fakt;
constexpr double INF=std::numeric_limits<double>::infinity(); constexpr float INFF=std::numeric_limits<float>::infinity();
struct Merge{ int a,b; double dij; };            // b=-1: beam. ids: 0..n-1 particles, then merged jets in order
#ifdef FAKT_STATS
struct Stats{ long steps=0,merges=0,research=0,updates=0,rebuild=0,overflow=0,scans=0,loops=0,ambig=0,exact=0,misplaced=0,bnext=0,lbpop=0;
  void print(double k,int)const{ printf("    steps %.3f merges %.3f research %.3f updates %.4f rebuild %.4f overflow %.4f scans %.3f loops %.3f ambig %.3f exact %.4f misplaced %.3f bnext %.3f lbpop %.3f\n",steps*k,merges*k,research*k,updates*k,rebuild*k,overflow*k,scans*k,loops*k,ambig*k,exact*k,misplaced*k,bnext*k,lbpop*k); } };
#define ST5(x) (st.x)
#else
#define ST5(x) ((void)0)
#endif
template<class T> struct Buf{ T*p=nullptr; size_t cap=0; Buf(){} Buf(const Buf&)=delete; ~Buf(){free(p);}
  void need(size_t n){ if(n>cap){ free(p); cap=n+n/2+64; size_t b=(cap*sizeof(T)+63)&~size_t(63); p=(T*)aligned_alloc(64,b); if(!p)throw std::bad_alloc(); memset((void*)p,0,b);} }
  template<class I> T&operator[](I i){return p[i];} template<class I> const T&operator[](I i)const{return p[i];} operator T*(){return p;} operator const T*()const{return p;} };
alignas(64) static const double LANE[32]={-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF};

// Where rapidity, azimuth and 1/pt^2 of merged jets come from. The default is vectorised and good to ~1 ulp.
struct FastKinematics{ __attribute__((always_inline)) inline void operator()(__m256d p,double&y,double&f,double&k){ const __m128d t=_mm256_castpd256_pd128(p); rap_phi1(p,_mm_cvtsd_f64(_mm_dp_pd(t,t,0x31)),y,f,k); } };
static inline double inverse_kt2(double kt2){ return kt2>1e-300?1.0/kt2:1e300; }

template<class Kinematics> class ClustererT{
  Kinematics kinematics;
public:
  int n=0,njets=0,nmerge=0;
  Buf<Merge> hist; Buf<double> P; Buf<int> jet_id,label;
#ifdef FAKT_STATS
  Stats st;
#endif
  int nhist()const{return hist_n;}
  // rfk (optional): the particles' rapidities[n], azimuths[n] and pt^2[n], used instead of computing them from p4
  void run(const double*p4,int n_,double R,const double*rfk=nullptr){ begin(p4,n_,R,rfk); if(n<=0)return; cluster(); finish(); }
#ifndef FAKT_OPEN
private:
#endif
  static const int OVF=16, SLOP=48; enum{UNRESOLVED=-2,BEAM=-1};
  double R_,R2,invR2,Rm,ymin,ymax_,wy,invwy,h,invwf,sigy,sigf; float ferr,R2f; int nphi,ny,G,NY,ovf,novf,nL1,nL2,alive,rebuild_at,hist_n,nid,mode; bool redo; int sentinel;
  Buf<double> kY,kF,kK,kN;                       // by jet id: rapidity, azimuth, 1/pt^2, stored bound on NN distance^2
  Buf<double> S; Buf<int> Sj;                    // by jet id: pre-computed merger with neighbour Sj: px,py,pz,E,rap,phi,1/pt^2
  Buf<int> kNN,kC,pos;                           // by jet id: neighbour id (or BEAM/UNRESOLVED), cell, entry (-1: gone)
  Buf<float> Yf,Ff,Kf,Nf; Buf<double> D,L1,L2; Buf<int> ID;   // by entry (memory order: phi row, y cell)
  Buf<float> Yt,Ft,Kt,Nt; Buf<double> Dt; Buf<int> It,start; float*wbuf=nullptr; Buf<float> wb; Buf<int> wbase; float shD[130],shU[130];
  // shortlist of the current chain
  static const int LCAP=64; alignas(32) float LY[LCAP+8],LF[LCAP+8],LK[LCAP+8]; int LI[LCAP+8]; int ln=0; bool use_list; double ly,lf,lk,lrho,lgap,feps;
  static constexpr float ETA=1.0f+1.0f/1024;
  float infl(double d)const{ return float(d)*ETA+ferr; }

  void begin(const double*p4,int n_,double R,const double*rfk){ n=n_; njets=nmerge=hist_n=0; redo=false; if(n<=0)return; R_=R;R2=R*R;invR2=1/R2;Rm=R*(1+1e-9);
    size_t m=2*size_t(n)+8; P.need(4*m); hist.need(m); pos.need(m); jet_id.need(n+4); label.need(m); kY.need(m);kF.need(m);kK.need(m);kN.need(m);kNN.need(m);kC.need(m); S.need(8*m); Sj.need(m);
    // The three tile rows are disjoint and together hold at most n slots.
    // Allow for the overflow row and independent rounding to eight lanes.
    const size_t vectors = (size_t(n)+OVF)/8+4;
    wbase.need(vectors); wb.need(8*vectors); wbuf=wb; sentinel=2*n+6; kY[sentinel]=1e100;kF[sentinel]=0;kK[sentinel]=INF;
    const __m256d tiny=_mm256_set1_pd(1e-300),one=_mm256_set1_pd(1),huge=_mm256_set1_pd(1e300); __m256d lo=_mm256_set1_pd(INF),hi=_mm256_set1_pd(-INF);
    alignas(32) double tail[16];
    if(rfk){ memcpy(P.p,p4,32*size_t(n)); ymin=INF;ymax_=-INF; for(int i=0;i<n;i++){ kY[i]=rfk[i];kF[i]=rfk[n+i];kK[i]=inverse_kt2(rfk[2*n+i]); ymin=std::min(ymin,rfk[i]);ymax_=std::max(ymax_,rfk[i]); } }
    else { for(int i=0;i<n;i+=4){ const double*s=p4+4*i; if(i+4>n){ for(int j=0;j<4;j++)for(int t=0;t<4;t++)tail[4*j+t]=p4[4*std::min(i+j,n-1)+t]; s=tail; }
      __m256d a=_mm256_loadu_pd(s),b=_mm256_loadu_pd(s+4),c=_mm256_loadu_pd(s+8),d=_mm256_loadu_pd(s+12); _mm256_store_pd(P+4*i,a);_mm256_store_pd(P+4*i+4,b);_mm256_store_pd(P+4*i+8,c);_mm256_store_pd(P+4*i+12,d);
      __m256d t0=_mm256_unpacklo_pd(a,b),t1=_mm256_unpackhi_pd(a,b),t2=_mm256_unpacklo_pd(c,d),t3=_mm256_unpackhi_pd(c,d);
      __m256d x=_mm256_permute2f128_pd(t0,t2,0x20),y=_mm256_permute2f128_pd(t1,t3,0x20),z=_mm256_permute2f128_pd(t0,t2,0x31),e=_mm256_permute2f128_pd(t1,t3,0x31);
      __m256d k=_mm256_fmadd_pd(x,x,_mm256_mul_pd(y,y)),r,f; rap_phi4(x,y,z,e,k,r,f); lo=_mm256_min_pd(lo,r); hi=_mm256_max_pd(hi,r);
      _mm256_store_pd(kY+i,r);_mm256_store_pd(kF+i,f); _mm256_store_pd(kK+i,_mm256_blendv_pd(huge,_mm256_div_pd(one,k),_mm256_cmp_pd(k,tiny,_CMP_GT_OQ))); }
    alignas(32) double l[4],h[4]; _mm256_store_pd(l,lo);_mm256_store_pd(h,hi); ymin=std::min(std::min(l[0],l[1]),std::min(l[2],l[3])); ymax_=std::max(std::max(h[0],h[1]),std::max(h[2],h[3])); }
    // FP32 error budget: |sqrt(df)-sqrt(d)|<=eps ; candidates df<=best*(1+eta)+4eps^2(1+1/eta)
    double ymx=std::max(std::fabs(ymin),std::fabs(ymax_)), eps=1.5*0x1p-24*(std::max(2*ymx,20.0)+4); feps=eps; ferr=float(4*eps*eps*1030*1.01); R2f=infl(R2);
    if(ymin<-8)ymin=-8; if(ymax_>8)ymax_=8; if(!(ymax_>ymin)){ymin=-1;ymax_=1;} }

  // ---- tiles ---------------------------------------------------------------------------------------
  // cell index = (row+1)*NY + col+G. Rows -1 and nphi are copies of rows nphi-1 and 0; G guard columns before, G+1 after.
  int row(double f)const{ int r=int(f*invwf); return r<nphi?r:nphi-1; }
  int col(double y)const{ double c=(y-ymin)*invwy, t=ny-1; c=c>0?c:0; return int(c<t?c:t); }
  int cell(int w,double y)const{ return (w+1)*NY+G+col(y); }
  void geometry(int m, double tile_R){ nphi=int(kTwoPi/(tile_R*1.03)); if(nphi>126)nphi=126; const double ext=std::max(ymax_-ymin,1e-3);
    if(nphi<4||m<=F5_DENSE){ mode=0; use_list=false; nphi=1;G=0;ny=1;NY=1; invwf=0;invwy=0;return; }
    h=kTwoPi/nphi; invwf=nphi/kTwoPi; sigf=0.49*(h-tile_R*(1+1e-9)); sigy=0.03*tile_R; const double mu0=m*2.4*tile_R*h/(ext*kTwoPi); G=mu0<1.5?2:mu0<12?3:5;
    wy=(tile_R*(1+1e-9)+2.02*sigy)/G; ny=int(ext/wy)+1; if(ny>400){ny=400;wy=std::max(wy,ext/400);} invwy=1/wy; NY=ny+2*G+1;
    const double mu=m*(2*G+1)*wy*h/(ext*kTwoPi); mode=mu<F5_W1?1:mu<F5_W2?2:3; use_list=mu>=F5_LIST_MU; // the list pays off once a run holds many jets

    for(int w=0;w<nphi;w++)shD[w]=shU[w]=0; shD[0]=float(kTwoPi); shU[nphi-1]=-float(kTwoPi); }
  void alloc(int m){ size_t s=m+OVF+SLOP+16; Yf.need(s);Ff.need(s);Kf.need(s);Nf.need(s);D.need(s);ID.need(s);start.need((nphi+2)*NY+8);L1.need(s/16+40);L2.need(s/256+40); }
  void pad(int m){ ovf=m;novf=0; int M=m+OVF; for(int e=m;e<M+SLOP;e++){Yf[e]=INFF;Ff[e]=0;Kf[e]=0;Nf[e]=0;D[e]=INF;ID[e]=-1;} nL1=(M+15)/16; rebuild_at=m>=96&&mode?int(m*F5_REB):0; alive=m; }
  void clear_counts(){ memset(start.p,0,sizeof(int)*((nphi+2)*NY+4)); }
  // turn counts (stored at c+2) into starts; after filling with s[c+1]++ the table is s[c]=begin of c
  void prefix(){ int*s=start; int a=0; for(int c=NY;c<(nphi+1)*NY+2;c++){ a+=s[c]; s[c]=a; } }
  void ghosts(){ int*s=start; memcpy(s,s+nphi*NY,sizeof(int)*NY); memcpy(s+(nphi+1)*NY,s+NY,sizeof(int)*NY); }
  void build_first(double tile_R){ geometry(n,tile_R); alloc(n); int*s=start;
    if(!mode){ for(int i=0;i<n;i++){ Yf[i]=float(kY[i]);Ff[i]=float(kF[i]);Kf[i]=float(kK[i]);ID[i]=i;kC[i]=0;pos[i]=i; } }
    else { clear_counts(); for(int i=0;i<n;i++){ int c=cell(row(kF[i]),kY[i]); kC[i]=c; s[c+2]++; } prefix();
      for(int i=0;i<n;i++){ int e=s[kC[i]+1]++; Yf[e]=float(kY[i]);Ff[e]=float(kF[i]);Kf[e]=float(kK[i]);ID[e]=i;pos[i]=e; } ghosts(); }
    pad(n); }
  void rebuild(){ ST5(rebuild++); int m=0,end=ovf+novf; Yt.need(end+8);Ft.need(end+8);Kt.need(end+8);Nt.need(end+8);Dt.need(end+8);It.need(end+8);
    for(int e=0;e<end;e++){ Yt[m]=Yf[e];Ft[m]=Ff[e];Kt[m]=Kf[e];Nt[m]=Nf[e];Dt[m]=D[e];It[m]=ID[e];m+=ID[e]>=0; }
    geometry(m,R_); alloc(m); int*s=start;
    if(!mode){ for(int e=0;e<m;e++){ Yf[e]=Yt[e];Ff[e]=Ft[e];Kf[e]=Kt[e];Nf[e]=Nt[e];D[e]=Dt[e];ID[e]=It[e];pos[It[e]]=e;kC[It[e]]=0; } }
    else { clear_counts(); for(int i=0;i<m;i++){ int j=It[i]; int c=cell(row(kF[j]),kY[j]); kC[j]=c; s[c+2]++; } prefix();
      for(int i=0;i<m;i++){ int j=It[i],e=s[kC[j]+1]++; Yf[e]=Yt[i];Ff[e]=Ft[i];Kf[e]=Kt[i];Nf[e]=Nt[i];D[e]=Dt[i];ID[e]=j;pos[j]=e; } ghosts(); }
    pad(m); build_min(); }

  // ---- candidate selection on the FP32 mirror ------------------------------------------------------
  struct Near{ double d; int id; };             // id=BEAM: nothing within R
  double dist(int j,double y,double f)const{ double df=std::fabs(kF[j]-f),dy=kY[j]-y; df=std::min(df,kTwoPi-df); return df*df+dy*dy; }
  template<bool ANN,bool FULL> __attribute__((always_inline)) inline __m256 vec(int i,__m256 vy,__m256 vf,__m256 vk,__m256&up)const{
    __m256 df=_mm256_sub_ps(_mm256_loadu_ps(Ff+i),vf),dy=_mm256_sub_ps(_mm256_loadu_ps(Yf+i),vy);
    if(FULL){ df=_mm256_andnot_ps(_mm256_set1_ps(-0.0f),df); df=_mm256_min_ps(df,_mm256_sub_ps(_mm256_set1_ps(float(kTwoPi)),df)); }
    __m256 d=_mm256_fmadd_ps(df,df,_mm256_mul_ps(dy,dy)),kk=_mm256_loadu_ps(Kf+i);
    if(ANN) up=_mm256_or_ps(up,_mm256_and_ps(_mm256_cmp_ps(d,_mm256_loadu_ps(Nf+i),_CMP_LT_OQ),_mm256_cmp_ps(kk,vk,_CMP_LE_OQ)));
    return _mm256_or_ps(d,_mm256_cmp_ps(kk,vk,_CMP_LT_OQ)); }             // harder jets -> NaN: ignored by min and by <=
  static float hminf(__m256 b){ __m128 q=_mm_min_ps(_mm256_castps256_ps128(b),_mm256_extractf128_ps(b,1)); q=_mm_min_ps(q,_mm_movehl_ps(q,q)); return _mm_cvtss_f32(_mm_min_ss(q,_mm_movehdup_ps(q))); }
  static __m256i iota(int i){ return _mm256_add_epi32(_mm256_set1_epi32(i),_mm256_setr_epi32(0,1,2,3,4,5,6,7)); }
  static __m256 selfmask(int i,int self){ return _mm256_castsi256_ps(_mm256_cmpeq_epi32(iota(i),_mm256_set1_epi32(self))); }

  // W vectors from each of the three runs around cell c (row w), straight-line code
  template<int W,bool ANN,bool SELF> __attribute__((always_inline)) inline Near nearestW(int c,int w,double y,double f,double k,int self,int newid){
    const int*s=start+c; const int g=G,b0=s[-g],b1=s[-NY-g],b2=s[NY-g]; const int len=std::max(std::max(s[g+1]-b0,s[g+1-NY]-b1),s[g+1+NY]-b2);
    if(__builtin_expect((len>8*W)|(novf>0),0)) return nearestL<ANN,SELF>(c,w,y,f,k,self,newid);
    ST5(scans++); const float ff=float(f); const __m256 vy=_mm256_set1_ps(float(y)),vk=_mm256_set1_ps(float(k)),f0=_mm256_set1_ps(ff),f1=_mm256_set1_ps(ff+shD[w]),f2=_mm256_set1_ps(ff+shU[w]);
    __m256 up=_mm256_setzero_ps(),d[3*W]; for(int q=0;q<W;q++){ d[q]=vec<ANN,false>(b0+8*q,vy,f0,vk,up); d[W+q]=vec<ANN,false>(b1+8*q,vy,f1,vk,up); d[2*W+q]=vec<ANN,false>(b2+8*q,vy,f2,vk,up);
      if(SELF){ d[q]=_mm256_or_ps(d[q],selfmask(b0+8*q,self)); d[W+q]=_mm256_or_ps(d[W+q],selfmask(b1+8*q,self)); d[2*W+q]=_mm256_or_ps(d[2*W+q],selfmask(b2+8*q,self)); } } // over-reading can reach the jet itself in any run
    __m256 best=_mm256_set1_ps(R2f); for(int q=0;q<3*W;q++) best=_mm256_min_ps(d[q],best);
    const __m256 thr=_mm256_set1_ps(hminf(best)*ETA+ferr); uint64_t m=0; for(int q=0;q<3*W;q++) m|=uint64_t(unsigned(_mm256_movemask_ps(_mm256_cmp_ps(d[q],thr,_CMP_LE_OQ))))<<(8*q);
    if(__builtin_expect((ANN&&!_mm256_testz_ps(up,up))||(m&(m-1)),0)) return resolve<ANN,W>(m,b0,b1,b2,ANN&&!_mm256_testz_ps(up,up),c,y,f,k,self,newid);
    // zero or one candidate, branch-free: no candidate -> sentinel jet, infinitely far away
    const int bs[8]={b0,b1,b2,b0,b0,b0,b0,b0}; const int t=int(_tzcnt_u64(m)); const int x=bs[unsigned(t)/(8*W)&7]+t%(8*W); int j=ID[x]; j=m?j:sentinel;
    const double dd=dist(j,y,f); const bool ok=dd<R2; if(__builtin_expect(!(kK[j]>=k),0)) return exact<false>(c,y,f,k,self,newid); return { ok?dd:R2, ok?j:BEAM }; }
  template<bool ANN,int W> __attribute__((noinline)) Near resolve(uint64_t m,int b0,int b1,int b2,bool up,int c,double y,double f,double k,int self,int newid){ if(ANN&&up) return exact<ANN>(c,y,f,k,self,newid); ST5(ambig++); const int bs[3]={b0,b1,b2}; Near r{R2,BEAM};
    while(m){ int t=__builtin_ctzll(m); m&=m-1; int j=ID[bs[t/(8*W)]+t%(8*W)]; if(!(kK[j]>=k)) return exact<false>(c,y,f,k,self,newid); double d=dist(j,y,f); if(d<r.d)r={d,j}; } return r; }
  int runs(int c,int w,int*b,int*e,float*sh)const{ if(!mode){ b[0]=0;e[0]=ovf;sh[0]=0;return 1; } const int*s=start+c; for(int q=0;q<3;q++){ const int o=q==0?0:q==1?-NY:NY; b[q]=s[o-G];e[q]=s[o+G+1]; } sh[0]=0;sh[1]=shD[w];sh[2]=shU[w]; return 3; }
  // general version: any run lengths, overflow area, dense mode
  template<bool ANN,bool SELF> __attribute__((noinline)) Near nearestL(int c,int w,double y,double f,double k,int self,int newid){ ST5(loops++);
    const __m256 vy=_mm256_set1_ps(float(y)),vk=_mm256_set1_ps(float(k)); __m256 best=_mm256_set1_ps(R2f),up=_mm256_setzero_ps(); int nv=0; int b[3],e[3]; float sh[3]; const int nr=runs(c,w,b,e,sh);
    auto put=[&](int i,__m256 d)__attribute__((always_inline)){ if(SELF) d=_mm256_or_ps(d,selfmask(i,self)); _mm256_store_ps(wbuf+8*nv,d); wbase[nv++]=i; best=_mm256_min_ps(d,best); };
    if(!mode){ const __m256 v=_mm256_set1_ps(float(f)); for(int i=0;i<e[0];i+=8) put(i,vec<ANN,true>(i,vy,v,vk,up)); }
    else for(int q=0;q<3;q++){ const __m256 v=_mm256_set1_ps(float(f)+sh[q]); for(int i=b[q];i<e[q];i+=8) put(i,vec<ANN,false>(i,vy,v,vk,up)); }
    if(novf){ const __m256 v=_mm256_set1_ps(float(f)); for(int i=ovf;i<ovf+novf;i+=8) put(i,vec<ANN,true>(i,vy,v,vk,up)); }
    if(ANN&&__builtin_expect(!_mm256_testz_ps(up,up),0)) return exact<ANN>(c,y,f,k,self,newid);
    const __m256 thr=_mm256_set1_ps(hminf(best)*ETA+ferr); Near r{R2,BEAM};
    for(int v=0;v<nv;v++){ int m=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(wbuf+8*v),thr,_CMP_LE_OQ)); while(m){ int j=ID[wbase[v]+__builtin_ctz(m)]; m&=m-1; if(!(kK[j]>=k)) return exact<false>(c,y,f,k,self,newid); double d=dist(j,y,f); if(d<r.d)r={d,j}; } }
    return r; }
  // plain FP64 version of the same search (rare); also performs announcements to harder jets
  template<bool ANN> __attribute__((noinline)) Near exact(int c,double y,double f,double k,int self,int newid){ ST5(exact++); Near r{R2,BEAM};
    auto one=[&](int x){ int j=ID[x]; if(x==self||j<0)return; double d=dist(j,y,f); if(kK[j]>=k&&d<r.d)r={d,j}; if(ANN&&kK[j]<=k&&d<kN[j]){ ST5(updates++); kN[j]=d;kNN[j]=newid;Nf[x]=infl(d);setD(x,kK[j]*d);redo=true; } };
    int b[3],e[3]; float sh[3]; int nr=runs(c,0,b,e,sh); for(int q=0;q<nr;q++)for(int x=b[q];x<e[q];x++)one(x); for(int x=ovf;x<ovf+novf;x++)one(x); return r; }
  template<int MODE,bool ANN,bool SELF> __attribute__((always_inline)) inline Near nearest(int c,int w,double y,double f,double k,int self,int newid){ if(MODE==1) return nearestW<1,ANN,SELF>(c,w,y,f,k,self,newid); if(MODE==2) return nearestW<2,ANN,SELF>(c,w,y,f,k,self,newid); return nearestL<ANN,SELF>(c,w,y,f,k,self,newid); }

  // ---- certified shortlist -------------------------------------------------------------------------
  // Distance from (y,f) up to which the tiles around cell c hold every jet, given the allowed misplacement.
  double cover(int c,double y,double f)const{ if(!mode)return INF; const int w=c/NY-1,co=c%NY-G; const double fl=w*h; double m=std::min(f-(fl-h+sigf),fl+2*h-sigf-f);
    if(co-G>0)m=std::min(m,y-(ymin+(co-G)*wy+sigy)); if(co+G<ny-1)m=std::min(m,ymin+(co+G+1)*wy-sigy-y); return m-1e-9; }
  // In a dense core the seed eats a hole around itself. Estimate the
  // next occupied annulus from actual distances, not the area of a disc.
  // This only tunes the shortlist radius. The full certificate still applies.
  __attribute__((noinline)) double annulus(int nv, double cov) const {
    __m256 best=_mm256_set1_ps(R2f);
    for(int i=0;i<nv;i++) best=_mm256_min_ps(_mm256_load_ps(wbuf+8*i),best);
    float lo=hminf(best), hi=float(cov*cov), step=R2f*(F5_LIST_AIM/8.0f)/nv;
    for(int iter=0;iter<16;iter++){
      float mid=std::min(hi,lo+step);
      __m256i cnt=_mm256_setzero_si256();
      const __m256 r=_mm256_set1_ps(mid);
      for(int i=0;i<nv;i++){
        const __m256 d=_mm256_load_ps(wbuf+8*i);
        cnt=_mm256_sub_epi32(cnt,_mm256_castps_si256(_mm256_cmp_ps(d,r,_CMP_LE_OQ)));
      }
      __m128i q=_mm_add_epi32(_mm256_castsi256_si128(cnt),_mm256_extracti128_si256(cnt,1));
      q=_mm_hadd_epi32(q,q);
      int nclose=_mm_cvtsi128_si32(_mm_hadd_epi32(q,q));
      if(nclose>LCAP){ hi=mid; step*=0.5f; }
      else {
        lo=mid;
        if(nclose>=LCAP/2 || mid>=hi) break;
        step=std::min(2*step,(hi-lo)*0.5f);
      }
    }
    return std::min(cov,std::sqrt(double(lo)));
  }
  __attribute__((noinline)) void make_list(int c,int w,double y,double f,double k,int skip){ ln=0; const double cov=cover(c,y,f); double gap=cov-Rm; if(!(gap>0))return;
    int b[4],e[4]; float sh[4]; int nr=runs(c,w,b,e,sh); if(novf){ b[nr]=ovf;e[nr]=ovf+novf;sh[nr]=0;nr++; }
    const __m256 vy=_mm256_set1_ps(float(y)),vk=_mm256_set1_ps(float(k)),sg=_mm256_set1_ps(-0.0f),tp=_mm256_set1_ps(float(kTwoPi)),vf=_mm256_set1_ps(float(f)); __m256 g=_mm256_set1_ps(INFF); __m256 tv[6]; __m256i nt[6]; for(int q=0;q<6;q++){ tv[q]=_mm256_set1_ps(R2f/float(32>>q)); nt[q]=_mm256_setzero_si256(); } int nv=0; // how many jets lie within R^2/32, /16, ... /1
    for(int q=0;q<nr;q++) for(int i=b[q];i<e[q];i+=8){ __m256 df=_mm256_andnot_ps(sg,_mm256_sub_ps(_mm256_loadu_ps(Ff+i),vf)),dy=_mm256_sub_ps(_mm256_loadu_ps(Yf+i),vy); df=_mm256_min_ps(df,_mm256_sub_ps(tp,df));
      __m256 d=_mm256_fmadd_ps(df,df,_mm256_mul_ps(dy,dy)); const int left=e[q]-i; if(left<8) d=_mm256_blendv_ps(_mm256_set1_ps(INFF),d,_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(left),iota(0)))); // lanes of the next cell may repeat in another run
      const __m256 hard=_mm256_cmp_ps(_mm256_loadu_ps(Kf+i),vk,_CMP_LE_OQ);
      if(!_mm256_testz_ps(hard,hard)) g=_mm256_min_ps(g,_mm256_blendv_ps(_mm256_set1_ps(INFF),_mm256_sub_ps(_mm256_sqrt_ps(d),_mm256_sqrt_ps(_mm256_loadu_ps(Nf+i))),hard));
      for(int q=0;q<6;q++) nt[q]=_mm256_sub_epi32(nt[q],_mm256_castps_si256(_mm256_cmp_ps(d,tv[q],_CMP_LE_OQ))); _mm256_store_ps(wbuf+8*nv,d); wbase[nv++]=i; }
    gap=std::min(gap,double(hminf(g))*(1-1e-6)-1e-6-2*feps); if(!(gap>0))return;
    auto total=[](__m256i n){ __m128i q=_mm_add_epi32(_mm256_castsi256_si128(n),_mm256_extracti128_si256(n,1)); q=_mm_hadd_epi32(q,q); return _mm_cvtsi128_si32(_mm_hadd_epi32(q,q)); };
    double rho=std::min(cov,1.5*R_); int above=total(nt[5]); // aim for F5_LIST_AIM jets, interpolating between the counts
    for(int q=5;q>=0&&above>F5_LIST_AIM;q--){ const int in=q?total(nt[q-1]):0; const double hi=1.0/(32>>q),lo=q?hi/2:0; rho=R_*std::sqrt(lo+(hi-lo)*std::max(F5_LIST_AIM-in,0)/(above-in+1e-9)); above=in; }
    if(nv>=128) rho=annulus(nv,cov);
    for(int tries=0;;tries++){ if(tries==6)return; const float r2=float(rho*rho); const __m256 vr=_mm256_set1_ps(r2); int m=0; bool full=false;
      for(int v=0;v<nv&&!full;v++){ int a=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(wbuf+8*v),vr,_CMP_LE_OQ)); while(a){ const int x=wbase[v]+__builtin_ctz(a); a&=a-1; if(ID[x]<0||x==skip)continue; if(m==LCAP){full=true;break;} LI[m]=x; m++; } }
      if(full){ rho*=0.7; continue; } for(int i=0;i<m;i++){ LY[i]=Yf[LI[i]];LF[i]=Ff[LI[i]];LK[i]=Kf[LI[i]]; } for(int i=m;i<((m+7)&~7);i++){ LY[i]=INFF;LF[i]=0;LK[i]=0; }
      ln=(m+7)&~7; break; }
    ly=y;lf=f;lk=k;lgap=gap;lrho=rho*(1-1e-6)-2*feps; }
  // Nearest jet from the shortlist; false if it cannot be certified. The chosen entry leaves the list.
  __attribute__((always_inline)) inline bool from_list(double y,double f,double k,Near&r){ double a=std::fabs(f-lf); a=std::min(a,kTwoPi-a); const double b=y-ly, delta=std::sqrt(a*a+b*b)*(1+1e-12)+1e-12;
    if(!(k<=lk)|!(delta<lgap))return false; const __m256 vy=_mm256_set1_ps(float(y)),vf=_mm256_set1_ps(float(f)),vk=_mm256_set1_ps(float(k)),sg=_mm256_set1_ps(-0.0f),tp=_mm256_set1_ps(float(kTwoPi)); __m256 d[LCAP/8],best=_mm256_set1_ps(R2f); const int nv=ln>>3;
    for(int v=0;v<nv;v++){ __m256 df=_mm256_andnot_ps(sg,_mm256_sub_ps(_mm256_load_ps(LF+8*v),vf)),dy=_mm256_sub_ps(_mm256_load_ps(LY+8*v),vy); df=_mm256_min_ps(df,_mm256_sub_ps(tp,df));
      d[v]=_mm256_or_ps(_mm256_fmadd_ps(df,df,_mm256_mul_ps(dy,dy)),_mm256_cmp_ps(_mm256_load_ps(LK+8*v),vk,_CMP_LT_OQ)); best=_mm256_min_ps(d[v],best); }
    const __m256 thr=_mm256_set1_ps(hminf(best)*ETA+ferr); uint64_t m=0; for(int v=0;v<nv;v++) m|=uint64_t(unsigned(_mm256_movemask_ps(_mm256_cmp_ps(d[v],thr,_CMP_LE_OQ))))<<(8*v);
    r={R2,BEAM}; int at=-1; while(m){ const int t=__builtin_ctzll(m); m&=m-1; const int j=ID[LI[t]]; if(!(kK[j]>=k))return false; const double q=dist(j,y,f); if(q<r.d){ r={q,j}; at=t; } }
    const double lim=lrho-delta; if(!(lim>0&&r.d<lim*lim))return false; if(at>=0)LY[at]=INFF; return true; }

  // Initial FP32 lower bounds. d >= df*(1-eta)-ferr follows from the same error budget as in begin().
  __attribute__((always_inline)) void set_bound(int e,float m){ const int j=ID[e]; const bool none=!(m<R2f); double lb=double(m)*(1-1.0/1024)-ferr; lb=lb>0?lb:0; lb=none?R2:lb; kN[j]=lb;Nf[e]=infl(lb);kNN[j]=none?BEAM:UNRESOLVED;Sj[j]=-1;D[e]=kK[j]*lb; }
  void bounds(bool fine){ __m256 up;
    if(!mode){ for(int e=0;e<n;e++){ const __m256 vy=_mm256_set1_ps(Yf[e]),vf=_mm256_set1_ps(Ff[e]),vk=_mm256_set1_ps(Kf[e]); __m256 b=_mm256_set1_ps(R2f); for(int i=0;i<n;i+=8) b=_mm256_min_ps(_mm256_or_ps(vec<false,true>(i,vy,vf,vk,up),selfmask(i,e)),b); set_bound(e,hminf(b)); } return; }
    // In dense events inspect just the adjacent y columns for initial
    // bounds. Before any merges the tiles have no misplaced entries, so
    // omitted columns are at least wy away. Cap the estimate just below
    // that distance; unresolved jets still get a full search when popped.
    const int g=fine||mode==3?1:G;
    const double edge=std::min(wy,h);
    const float cap=g==G?R2f:std::min(R2f,float(edge*edge*0.999));
    for(int w=0;w<nphi;w++) for(int c=(w+1)*NY+G,ce=c+ny;c<ce;c++){ const int*s=start+c; const int e0=s[0],e1=s[1]; if(e0==e1)continue;
      const int b0=s[-g],b1=s[-NY-g],b2=s[NY-g],l0=s[g+1]-b0,l1=s[g+1-NY]-b1,l2=s[g+1+NY]-b2; const float sd=shD[w],su=shU[w];
      if(std::max(std::max(l0,l1),l2)<=8){ const __m256i i0=iota(b0),i1=iota(b1),i2=iota(b2);
        for(int e=e0;e<e1;e++){ const __m256 vy=_mm256_set1_ps(Yf[e]),vk=_mm256_set1_ps(Kf[e]); const float f=Ff[e]; const __m256i ve=_mm256_set1_epi32(e);
          __m256 d0=vec<false,false>(b0,vy,_mm256_set1_ps(f),vk,up),d1=vec<false,false>(b1,vy,_mm256_set1_ps(f+sd),vk,up),d2=vec<false,false>(b2,vy,_mm256_set1_ps(f+su),vk,up);
          d0=_mm256_or_ps(d0,_mm256_castsi256_ps(_mm256_cmpeq_epi32(i0,ve)));d1=_mm256_or_ps(d1,_mm256_castsi256_ps(_mm256_cmpeq_epi32(i1,ve)));d2=_mm256_or_ps(d2,_mm256_castsi256_ps(_mm256_cmpeq_epi32(i2,ve)));
          set_bound(e,hminf(_mm256_min_ps(d0,_mm256_min_ps(d1,_mm256_min_ps(d2,_mm256_set1_ps(cap)))))); } }
      else for(int e=e0;e<e1;e++){ const __m256 vy=_mm256_set1_ps(Yf[e]),vk=_mm256_set1_ps(Kf[e]); const float f=Ff[e]; __m256 b=_mm256_set1_ps(cap); const __m256 f0=_mm256_set1_ps(f),f1=_mm256_set1_ps(f+sd),f2=_mm256_set1_ps(f+su);
          for(int i=b0;i<b0+l0;i+=8) b=_mm256_min_ps(_mm256_or_ps(vec<false,false>(i,vy,f0,vk,up),selfmask(i,e)),b); for(int i=b1;i<b1+l1;i+=8) b=_mm256_min_ps(_mm256_or_ps(vec<false,false>(i,vy,f1,vk,up),selfmask(i,e)),b); for(int i=b2;i<b2+l2;i+=8) b=_mm256_min_ps(_mm256_or_ps(vec<false,false>(i,vy,f2,vk,up),selfmask(i,e)),b);
          set_bound(e,hminf(b)); } } }

  // ---- minimum tracking: 16-way hierarchy over d_i in entry order ---------------------------------
  // Scalar stores followed by wider vector loads cannot be store-forwarded: the load waits until the store has
  // retired, which serialises the whole out-of-order window. All updates are therefore full 32-byte writes.
  __attribute__((always_inline)) static void put(double*a,int i,double v){ alignas(32) static const long long M[4][4]={{-1,0,0,0},{0,-1,0,0},{0,0,-1,0},{0,0,0,-1}}; double*q=a+(i&~3);
    _mm256_store_pd(q,_mm256_blendv_pd(_mm256_load_pd(q),_mm256_set1_pd(v),_mm256_load_pd((const double*)M[i&3]))); }
  static double hmin4(__m256d a){ __m128d c=_mm_min_pd(_mm256_castpd256_pd128(a),_mm256_extractf128_pd(a,1)); return _mm_cvtsd_f64(_mm_min_sd(c,_mm_unpackhi_pd(c,c))); }
  static double min16(const double*d){ return hmin4(_mm256_min_pd(_mm256_min_pd(_mm256_load_pd(d),_mm256_load_pd(d+4)),_mm256_min_pd(_mm256_load_pd(d+8),_mm256_load_pd(d+12)))); }
  static double min16x(const double*d,int l){ const double*t=LANE+15-l; return hmin4(_mm256_min_pd(_mm256_min_pd(_mm256_max_pd(_mm256_load_pd(d),_mm256_loadu_pd(t)),_mm256_max_pd(_mm256_load_pd(d+4),_mm256_loadu_pd(t+4))),_mm256_min_pd(_mm256_max_pd(_mm256_load_pd(d+8),_mm256_loadu_pd(t+8)),_mm256_max_pd(_mm256_load_pd(d+12),_mm256_loadu_pd(t+12))))); }
  static int eq16(const double*d,double v){ __m256d x=_mm256_set1_pd(v); return _mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d),x,_CMP_EQ_OQ))|_mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d+4),x,_CMP_EQ_OQ))<<4|_mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d+8),x,_CMP_EQ_OQ))<<8|_mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d+12),x,_CMP_EQ_OQ))<<12; }
  void build_min(){ for(int b=0;b<nL1;b++)L1[b]=min16(D+16*b); int e=(nL1+15)&~15; for(int b=nL1;b<e;b++)L1[b]=INF; nL2=e/16; if(nL2>1){for(int b=0;b<nL2;b++)L2[b]=min16(L1+16*b); for(int b=nL2;b<((nL2+15)&~15);b++)L2[b]=INF;} }
  void setD(int e,double d){ put(D,e,d); int b=e>>4; put(L1,b,min16(D+16*b)); if(nL2>1)put(L2,b>>4,min16(L1+16*(b>>4))); }
  __attribute__((always_inline)) void lowerD(int e,double d){ put(D,e,d); const int b=e>>4; put(L1,b,std::min(d,L1[b])); if(nL2>1)put(L2,b>>4,std::min(d,L2[b>>4])); }           // e was empty
  __attribute__((always_inline)) void drop(int e){ const int b=e>>4; const double old=D[e]; if(old==L1[b]){ put(L1,b,min16x(D+16*b,e&15)); if(nL2>1)put(L2,b>>4,min16(L1+16*(b>>4))); } put(D,e,INF); }
  __attribute__((always_inline)) void argmin(int&e,double&v)const{ int c=0; double m; if(nL2>16){ m=L2[0]; for(int i=1;i<nL2;i++) if(L2[i]<m){m=L2[i];c=i;} } else if(nL2>1){ m=min16(L2); c=__builtin_ctz(eq16(L2,m)|0x10000)&15; } else m=min16(L1); int q=eq16(L1+16*c,m); int b=16*c+__builtin_ctz(q|0x10000); e=16*b+__builtin_ctz(eq16(D+16*b,m)|0x10000); v=m; }


  // Speculation: work out what jet id becomes if it merges with its current neighbour j. The result is almost
  // always used later, and the computation fills otherwise idle execution ports while the loop moves on.
  __attribute__((always_inline)) void prepare(int id,__m256d p,int j){ const __m256d q=_mm256_add_pd(p,_mm256_load_pd(P+4*j)); double y,f,k; kinematics(q,y,f,k);
    double*s=S+8*id; _mm256_store_pd(s,q); s[4]=y;s[5]=f;s[6]=k; Sj[id]=j; }
  // ---- main loop -----------------------------------------------------------------------------------
  void cluster(){
    // For narrow, high-multiplicity events the ordinary R-sized rows
    // contain most of the input. Use finer tiles only for lower bounds.
    // Outside the adjacent cells the separation is at least min(wy,h).
    // Rebuild at the physical radius before any exact search or merge.
    const double extent=ymax_-ymin;
    const bool fine=n>=2048 && extent<2*R_ && R_>=0.1 && R_<=1.5;
    build_first(fine ? std::max(0.01,4*extent/std::sqrt(double(n))) : R_);
    bounds(fine);
    if(fine) rebuild(); else build_min();
    nid=n;
    while(alive>0){ switch(mode){case 0:loop<0>();break;case 1:loop<1>();break;case 2:loop<2>();break;default:if(use_list)loop<3,true>();else loop<3>();} if(alive>0)rebuild(); } nmerge=nid-n; }
  void beam(int id,double d){ hist[hist_n++]={id,-1,d}; jet_id[njets++]=id; pos[id]=-1; alive--; }
  void leftovers(){ for(int e=0;e<ovf+novf;e++) if(ID[e]>=0){ beam(ID[e],D[e]*invR2); ID[e]=-1; } }        // d_i infinite or NaN
  template<int MODE,bool LIST=false> __attribute__((noinline)) void loop(){ int e; double de; argmin(e,de);
    while(alive>rebuild_at){ ST5(steps++); if(__builtin_expect(!(de<INF),0)){ leftovers(); return; }
      int id=ID[e],nn=kNN[id],c=kC[id]; drop(e); int rest; double rd; argmin(rest,rd);
      if(nn==UNRESOLVED||(nn>=0&&pos[nn]<0)){ // only a lower bound so far
        ST5(research++); const Near r=nearest<MODE,false,true>(c,MODE?rowof(c):0,kY[id],kF[id],kK[id],e,0); const double d=kK[id]*r.d; nn=r.id;
        if(!(d<rd)){ kN[id]=r.d;Nf[e]=infl(r.d);kNN[id]=nn; lowerD(e,d); if(nn>=0)prepare(id,_mm256_load_pd(P+4*id),nn); e=rest;de=rd; continue; } de=d; }
      // Invalidate both parents before the search. The seed lives in
      // registers and the vector loop needs no per-lane parent mask.
      ID[e]=-1; Yf[e]=INFF;
      __m256d p=_mm256_load_pd(P+4*id); double y=0,f=0,k=0; Near r{0,nn}; bool ready=nn>=0&&Sj[id]==nn; int len=0; if(LIST)ln=0;
      for(;;){ if(r.id<0){ beam(id,de*invR2); break; }
        ST5(merges++); const int j=r.id,x=pos[j]; hist[hist_n++]={id,j,de*invR2}; if(__builtin_expect(ready,1)){ const double*s=S+8*id; p=_mm256_load_pd(s); y=s[4];f=s[5];k=s[6]; ready=false; }
        else { p=_mm256_add_pd(p,_mm256_load_pd(P+4*j)); kinematics(p,y,f,k); } _mm256_store_pd(P+4*nid,p); const int cj=kC[j];
        pos[id]=pos[j]=-1; ID[x]=-1; Yf[x]=INFF; alive--; id=nid++;
        const double dx=D[x]; drop(x); if(__builtin_expect(dx<=rd,0)) argmin(rest,rd);
        // Placement in the tiles waits until a full search or the end of the chain needs it.
        const bool listed=LIST&&ln&&from_list(y,f,k,r); if(listed){ ST5(lbpop++); de=k*r.d; if(de<rd){ ST5(bnext++); continue; } }
        int w=0; if(MODE){ w=row(f); const int cn=cell(w,y); if(__builtin_expect(cn!=c,0)) c=place(cn,w,y,f,e,c,x,cj); }
        if(!listed){ r=nearest<MODE,true,false>(c,w,y,f,k,-1,id);
          if(__builtin_expect(redo,0)){ redo=false; argmin(rest,rd); }
          de=k*r.d; if(LIST)ln=0; if(de<rd){ ST5(bnext++); if(LIST&&++len>=F5_LIST_AFTER&&r.id>=0) make_list(c,w,y,f,k,pos[r.id]); continue; } }
        // chain ends: settle in the hole
        kY[id]=y;kF[id]=f;kK[id]=k;kN[id]=r.d;kNN[id]=r.id;kC[id]=c;pos[id]=e; Yf[e]=float(y);Ff[e]=float(f);Kf[e]=float(k);Nf[e]=infl(r.d);ID[e]=id; lowerD(e,de); if(r.id>=0)prepare(id,p,r.id); else Sj[id]=-1; break; }
      e=rest;de=rd; } }
  int rowof(int c)const{ return c/NY-1; }
  // The seed's position has left cell c. Keep it there if within the allowed misplacement; otherwise find a hole
  // in the right cell cn (parent's, or any), or use the overflow area. Updates the hole e, may change w.
  __attribute__((noinline)) int place(int cn,int&w,double y,double f,int&e,int c,int x,int cj){
    auto near=[&](int cc){ const int wo=cc/NY-1,co=cc%NY-G; const double lo=ymin+co*wy,fl=wo*h; const bool yk=(co==0||y>=lo-sigy)&&(co==ny-1||y<=lo+wy+sigy), fk=f>=fl-sigf&&f<=fl+h+sigf; return yk&&fk; };
    // A seed may cross several cells before the next rebuild. Once it
    // owns an overflow slot, reuse it for the entire chain.
    if(e>=ovf) return cn;
    if(near(c)){ ST5(misplaced++); w=c/NY-1; return c; }
    if(cj==cn&&x<ovf){ e=x; return cn; }
    for(int i=start[cn];i<start[cn+1];i++) if(ID[i]<0){ e=i; return cn; }
    ST5(overflow++); e=ovf+novf++; if(novf==OVF)rebuild_at=1<<30; return cn; }
  void finish(){ for(int j=0;j<njets;j++) label[jet_id[j]]=j; int id=n+nmerge; for(int s=hist_n-1;s>=0;s--) if(hist[s].b>=0){ id--; int l=label[id]; label[hist[s].a]=l; label[hist[s].b]=l; } }
};
typedef ClustererT<FastKinematics> Clusterer;
}
