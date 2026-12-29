#pragma once
// fastakt v3: anti-kT (E-scheme), FP64 results, single thread, AVX2+FMA.
//
// Algorithm
//  * "The harder jet owns the pair": d_i = kt2_i*min(R^2, dR^2 to nearest jet that is not harder than i).
//    min_i d_i equals FastJet's min over all d_ij,d_iB. A merged jet is (for R<pi/2) harder than its parents,
//    so it practically never has to be announced to other jets.
//  * Stale neighbours are repaired only when they reach the top (stored distance stays a lower bound).
// Hardware
//  * Neighbour searches run on an FP32 mirror (8 lanes) that only *selects candidates*, with an error margin
//    that provably contains the true nearest neighbour; the decision and the stored value are FP64.
//  * A neighbourhood is 3 straight runs of memory (3 phi rows, contiguous in y). A fixed number of vectors is
//    read from each run whatever its length: over-reading is harmless and there is nothing to mispredict.
//  * phi wrap-around is a per-run constant.
//  * The next minimum is computed without waiting for the new jet, so successive recombinations overlap.
//  * Jets are never moved: a merged jet drops into a parent's hole, if need be slightly outside its own cell;
//    search windows are widened by the largest such misplacement so far.
#include "../kinematics.hh"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <new>
#include <algorithm>
#include <limits>
#ifndef F3_OCC
#define F3_OCC 0.6
#endif
#ifndef F3_DENSE
#define F3_DENSE 40
#endif
#ifndef F3_W1
#define F3_W1 3.2
#endif
#ifndef F3_W2
#define F3_W2 8.0
#endif
#ifndef F3_REB
#define F3_REB 0.5
#endif
namespace fakt3 {
using namespace fakt;
constexpr double INF=std::numeric_limits<double>::infinity(); constexpr float INFF=std::numeric_limits<float>::infinity();
struct Merge{ int a,b; double dij; };            // b=-1: beam. ids: 0..n-1 particles, then merged jets in order
#ifdef FAKT_STATS
struct Stats{ long steps=0,merges=0,research=0,updates=0,rebuild=0,overflow=0,scans=0,loops=0,ambig=0,exact=0,misplaced=0,bnext=0;
  void print(double k,int)const{ printf("    steps %.3f merges %.3f research %.3f updates %.4f rebuild %.4f overflow %.4f scans %.3f loops %.3f ambig %.3f exact %.4f misplaced %.3f bnext %.3f\n",steps*k,merges*k,research*k,updates*k,rebuild*k,overflow*k,scans*k,loops*k,ambig*k,exact*k,misplaced*k,bnext*k); } };
#define ST3(x) (st.x)
#else
#define ST3(x) ((void)0)
#endif
template<class T> struct Buf{ T*p=nullptr; size_t cap=0; Buf(){} Buf(const Buf&)=delete; ~Buf(){free(p);}
  void need(size_t n){ if(n>cap){ free(p); cap=n+n/2+64; size_t b=(cap*sizeof(T)+63)&~size_t(63); p=(T*)aligned_alloc(64,b); if(!p)throw std::bad_alloc(); memset((void*)p,0,b);} }
  template<class I> T&operator[](I i){return p[i];} template<class I> const T&operator[](I i)const{return p[i];} operator T*(){return p;} operator const T*()const{return p;} };
alignas(64) static const double LANE[32]={-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF,-INF};

class Clusterer{
public:
  int n=0,njets=0,nmerge=0;
  Buf<Merge> hist; Buf<double> P; Buf<int> jet_id,label;
#ifdef FAKT_STATS
  Stats st;
#endif
  int nhist()const{return hist_n;}
  void run(const double*p4,int n_,double R){ begin(p4,n_,R); if(n<=0)return; build_first(); dispatch(); finish(); }
#ifndef FAKT_OPEN
private:
#endif
  static const int OVF=16, SLOP=48, MAXV=1024;
  double R_,R2,invR2,Rm,ymin,ymax_,invwy,invwf,slack; float ferr,R2f; int nphi,ny,ovf,novf,nL1,nL2,alive,rebuild_at,hist_n,nid,mode; bool redo; int sentinel;
  Buf<double> kY,kF,kK,kN;                       // by jet id: rapidity, azimuth, 1/pt^2, stored NN distance^2
  Buf<int> kNN,kC,pos;                           // by jet id: nearest neighbour id, cell, entry (-1 when gone)
  Buf<float> Yf,Ff,Kf,Nf; Buf<double> D,L1,L2; Buf<int> ID;   // by entry (memory order: phi row, y cell)
  Buf<float> Yt,Ft,Kt,Nt; Buf<double> Dt; Buf<int> It,start,cellof; float*wbuf=nullptr; Buf<float> wb; int wbase[MAXV];
  static constexpr float ETA=1.0f+1.0f/1024;
  float infl(double d)const{ return float(d)*ETA+ferr; }

  void begin(const double*p4,int n_,double R){ n=n_; njets=nmerge=hist_n=0; redo=false; if(n<=0)return; R_=R;R2=R*R;invR2=1/R2;Rm=R*(1+1e-9);
    size_t m=2*size_t(n)+8; P.need(4*m); hist.need(m); pos.need(m); jet_id.need(n+4); label.need(m); kY.need(m);kF.need(m);kK.need(m);kN.need(m);kNN.need(m);kC.need(m); wb.need(8*MAXV+8); wbuf=wb; sentinel=2*n+6; kY[sentinel]=1e100;kF[sentinel]=0;kK[sentinel]=INF;
    const __m256d tiny=_mm256_set1_pd(1e-300),one=_mm256_set1_pd(1),huge=_mm256_set1_pd(1e300); __m256d lo=_mm256_set1_pd(INF),hi=_mm256_set1_pd(-INF);
    alignas(32) double tail[16];
    for(int i=0;i<n;i+=4){ const double*s=p4+4*i; if(i+4>n){ for(int j=0;j<4;j++)for(int t=0;t<4;t++)tail[4*j+t]=p4[4*std::min(i+j,n-1)+t]; s=tail; }
      __m256d a=_mm256_loadu_pd(s),b=_mm256_loadu_pd(s+4),c=_mm256_loadu_pd(s+8),d=_mm256_loadu_pd(s+12); _mm256_store_pd(P+4*i,a);_mm256_store_pd(P+4*i+4,b);_mm256_store_pd(P+4*i+8,c);_mm256_store_pd(P+4*i+12,d);
      __m256d t0=_mm256_unpacklo_pd(a,b),t1=_mm256_unpackhi_pd(a,b),t2=_mm256_unpacklo_pd(c,d),t3=_mm256_unpackhi_pd(c,d);
      __m256d x=_mm256_permute2f128_pd(t0,t2,0x20),y=_mm256_permute2f128_pd(t1,t3,0x20),z=_mm256_permute2f128_pd(t0,t2,0x31),e=_mm256_permute2f128_pd(t1,t3,0x31);
      __m256d k=_mm256_fmadd_pd(x,x,_mm256_mul_pd(y,y)),r,f; rap_phi4(x,y,z,e,k,r,f); lo=_mm256_min_pd(lo,r); hi=_mm256_max_pd(hi,r);
      _mm256_store_pd(kY+i,r);_mm256_store_pd(kF+i,f); _mm256_store_pd(kK+i,_mm256_blendv_pd(huge,_mm256_div_pd(one,k),_mm256_cmp_pd(k,tiny,_CMP_GT_OQ))); }
    alignas(32) double l[4],h[4]; _mm256_store_pd(l,lo);_mm256_store_pd(h,hi); ymin=std::min(std::min(l[0],l[1]),std::min(l[2],l[3])); ymax_=std::max(std::max(h[0],h[1]),std::max(h[2],h[3]));
    // FP32 error budget: |sqrt(df)-sqrt(d)|<=eps ; candidates df<=best*(1+eta)+4eps^2(1+1/eta)
    double ymx=std::max(std::fabs(ymin),std::fabs(ymax_)), eps=1.5*0x1p-24*(std::max(2*ymx,20.0)+4); ferr=float(4*eps*eps*1030*1.01); R2f=infl(R2);
    if(ymin<-8)ymin=-8; if(ymax_>8)ymax_=8; if(!(ymax_>ymin)){ymin=-1;ymax_=1;} }

  int ycell(double y)const{ double c=(y-ymin)*invwy; c=c>0?c:0; double t=ny-1; return int(c<t?c:t); }
  int row(double f)const{ int r=int(f*invwf); return r<nphi?r:nphi-1; }
  void geometry(int m){ nphi=int(kTwoPi/Rm); if(nphi>126)nphi=126; if(nphi<4||m<=F3_DENSE)nphi=1; const bool dense=m<=F3_DENSE; invwf=nphi/kTwoPi; slack=0;
    double ext=ymax_-ymin; if(!(ext>1e-3))ext=1e-3; int want=dense?1:int(double(m)/(F3_OCC*nphi))+1; if(want>512)want=512; ny=want; invwy=ny/ext;
    double mu=m*(2*R_+1/invwy)/ext/nphi;          // expected run length
    mode = nphi==1?0: mu<F3_W1?1: mu<F3_W2?2: 3; }
  void alloc(int m){ size_t s=m+OVF+SLOP+16; Yf.need(s);Ff.need(s);Kf.need(s);Nf.need(s);D.need(s);ID.need(s);start.need(nphi*ny+8);L1.need(s/16+40);L2.need(s/256+20); }
  void pad(int m){ ovf=m;novf=0; int M=m+OVF; for(int e=m;e<M+SLOP;e++){Yf[e]=INFF;Ff[e]=0;Kf[e]=0;Nf[e]=0;D[e]=INF;ID[e]=-1;} nL1=(M+15)/16; rebuild_at=m>=96&&nphi>1?int(m*F3_REB):0; }
  void count(int m){ int nc=nphi*ny; int*s=start; for(int c=2;c<=nc+1;c++) s[c]+=s[c-1]; (void)m; }
  void build_first(){ geometry(n); alloc(n); int*s=start;
    if(mode==0&&ny==1){ s[0]=0;s[1]=n; for(int i=0;i<n;i++){ Yf[i]=float(kY[i]);Ff[i]=float(kF[i]);Kf[i]=float(kK[i]);ID[i]=i;kC[i]=0;pos[i]=i; } }
    else { memset(s,0,sizeof(int)*(nphi*ny+3)); for(int i=0;i<n;i++){ int c=row(kF[i])*ny+ycell(kY[i]); kC[i]=c; s[c+2]++; } count(n);
      for(int i=0;i<n;i++){ int e=s[kC[i]+1]++; Yf[e]=float(kY[i]);Ff[e]=float(kF[i]);Kf[e]=float(kK[i]);ID[e]=i;pos[i]=e; } }
    alive=n; pad(n); }
  void rebuild(){ ST3(rebuild++); int m=0,end=ovf+novf; Yt.need(end+8);Ft.need(end+8);Kt.need(end+8);Nt.need(end+8);Dt.need(end+8);It.need(end+8);
    for(int e=0;e<end;e++){ Yt[m]=Yf[e];Ft[m]=Ff[e];Kt[m]=Kf[e];Nt[m]=Nf[e];Dt[m]=D[e];It[m]=ID[e];m+=ID[e]>=0; }
    geometry(m); alloc(m); int*s=start; memset(s,0,sizeof(int)*(nphi*ny+3)); 
    for(int i=0;i<m;i++){ int j=It[i]; int c=row(kF[j])*ny+ycell(kY[j]); kC[j]=c; s[c+2]++; } count(m);
    for(int i=0;i<m;i++){ int j=It[i],e=s[kC[j]+1]++; Yf[e]=Yt[i];Ff[e]=Ft[i];Kf[e]=Kt[i];Nf[e]=Nt[i];D[e]=Dt[i];ID[e]=j;pos[j]=e; }
    alive=m; pad(m); build_min(); }

  // ---- candidate selection on the FP32 mirror ------------------------------------------------------
  struct Near{ double d; int id; };             // id<0: nothing within R
  double dist(int j,double y,double f)const{ double df=std::fabs(kF[j]-f),dy=kY[j]-y; df=std::min(df,kTwoPi-df); return df*df+dy*dy; }
  template<bool ANN,bool FULL> __attribute__((always_inline)) inline __m256 vec(int i,__m256 vy,__m256 vf,__m256 vk,__m256&up)const{
    __m256 df=_mm256_sub_ps(_mm256_loadu_ps(Ff+i),vf),dy=_mm256_sub_ps(_mm256_loadu_ps(Yf+i),vy);
    if(FULL){ df=_mm256_andnot_ps(_mm256_set1_ps(-0.0f),df); df=_mm256_min_ps(df,_mm256_sub_ps(_mm256_set1_ps(float(kTwoPi)),df)); }
    __m256 d=_mm256_fmadd_ps(df,df,_mm256_mul_ps(dy,dy)),kk=_mm256_loadu_ps(Kf+i);
    if(ANN) up=_mm256_or_ps(up,_mm256_and_ps(_mm256_cmp_ps(d,_mm256_loadu_ps(Nf+i),_CMP_LT_OQ),_mm256_cmp_ps(kk,vk,_CMP_LE_OQ)));
    return _mm256_or_ps(d,_mm256_cmp_ps(kk,vk,_CMP_LT_OQ)); }             // harder jets -> NaN: ignored by min and by <=
  static float hminf(__m256 b){ __m128 h=_mm_min_ps(_mm256_castps256_ps128(b),_mm256_extractf128_ps(b,1)); h=_mm_min_ps(h,_mm_movehl_ps(h,h)); return _mm_cvtss_f32(_mm_min_ss(h,_mm_movehdup_ps(h))); }
  static __m256 selfmask(int i,int self){ return _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_add_epi32(_mm256_set1_epi32(i),_mm256_setr_epi32(0,1,2,3,4,5,6,7)),_mm256_set1_epi32(self))); }

  // MODE 1/2: W=1/2 vectors from each of three runs, straight-line code
  template<int W,bool ANN,bool SELF> __attribute__((always_inline)) inline Near nearestW(double y,double f,double k,int self,int newid){
    const double w0=Rm+slack; const int*s=start; const int lo=ycell(y-w0),hi=ycell(y+w0)+1,w=row(f); const int a=(w?w:nphi)-1,c=w+1<nphi?w+1:0;
    const int b0=s[w*ny+lo],b1=s[a*ny+lo],b2=s[c*ny+lo]; const int len=std::max(std::max(s[w*ny+hi]-b0,s[a*ny+hi]-b1),s[c*ny+hi]-b2);
    if(__builtin_expect((len>8*W)|(novf>0),0)) return nearestL<ANN,SELF>(y,f,k,self,newid);
    ST3(scans++); static constexpr double SH[2]={0,kTwoPi};
    const __m256 vy=_mm256_set1_ps(float(y)),vk=_mm256_set1_ps(float(k)); const __m256 f0=_mm256_set1_ps(float(f)),f1=_mm256_set1_ps(float(f+SH[w==0])),f2=_mm256_set1_ps(float(f-SH[w+1==nphi]));
    __m256 up=_mm256_setzero_ps(),d[3*W]; for(int q=0;q<W;q++){ d[q]=vec<ANN,false>(b0+8*q,vy,f0,vk,up); d[W+q]=vec<ANN,false>(b1+8*q,vy,f1,vk,up); d[2*W+q]=vec<ANN,false>(b2+8*q,vy,f2,vk,up);
      if(SELF){ d[q]=_mm256_or_ps(d[q],selfmask(b0+8*q,self)); d[W+q]=_mm256_or_ps(d[W+q],selfmask(b1+8*q,self)); d[2*W+q]=_mm256_or_ps(d[2*W+q],selfmask(b2+8*q,self)); } } // over-reading can reach the jet itself in any run
    __m256 best=_mm256_set1_ps(R2f); for(int q=0;q<3*W;q++) best=_mm256_min_ps(d[q],best);
    const __m256 thr=_mm256_set1_ps(hminf(best)*ETA+ferr); uint64_t m=0; for(int q=0;q<3*W;q++) m|=uint64_t(unsigned(_mm256_movemask_ps(_mm256_cmp_ps(d[q],thr,_CMP_LE_OQ))))<<(8*q);
    if(__builtin_expect((ANN&&!_mm256_testz_ps(up,up))||(m&(m-1)),0)) return resolve<ANN,W>(m,b0,b1,b2,!_mm256_testz_ps(up,up),y,f,k,self,newid);
    // zero or one candidate, branch-free: no candidate -> sentinel jet, infinitely far away
    const int bs[8]={b0,b1,b2,b0,b0,b0,b0,b0}; const int t=int(_tzcnt_u64(m)); const int x=bs[unsigned(t)/(8*W)&7]+t%(8*W); int j=ID[x]; j=m?j:sentinel; 
    const double dd=dist(j,y,f); const bool ok=dd<R2; if(__builtin_expect(!(kK[j]>=k),0)) return exact<false>(y,f,k,self,newid); return { ok?dd:R2, ok?j:-1 }; }
  template<bool ANN,int W> __attribute__((noinline)) Near resolve(uint64_t m,int b0,int b1,int b2,bool up,double y,double f,double k,int self,int newid){ if(ANN&&up) return exact<ANN>(y,f,k,self,newid); ST3(ambig++); const int bs[3]={b0,b1,b2}; Near r{R2,-1};
    while(m){ int t=__builtin_ctzll(m); m&=m-1; int j=ID[bs[t/(8*W)]+t%(8*W)]; if(!(kK[j]>=k)) return exact<false>(y,f,k,self,newid); double d=dist(j,y,f); if(d<r.d)r={d,j}; } return r; }

  // general version: any run lengths, overflow area, dense mode
  template<bool ANN,bool SELF> __attribute__((noinline)) Near nearestL(double y,double f,double k,int self,int newid){ ST3(loops++);
    const __m256 vy=_mm256_set1_ps(float(y)),vk=_mm256_set1_ps(float(k)); __m256 best=_mm256_set1_ps(R2f),up=_mm256_setzero_ps(); int nv=0; const int*s=start; const double w0=Rm+slack; const int lo=ycell(y-w0),hi=ycell(y+w0)+1;
    auto put=[&](int i,__m256 d)__attribute__((always_inline)){ if(SELF) d=_mm256_or_ps(d,selfmask(i,self)); _mm256_store_ps(wbuf+8*nv,d); wbase[nv++]=i; best=_mm256_min_ps(d,best); };
    if(nphi==1){ if(s[hi]-s[lo]>8*(MAXV-8)) return exact<ANN>(y,f,k,self,newid); const __m256 v=_mm256_set1_ps(float(f)); for(int i=s[lo];i<s[hi];i+=8) put(i,vec<ANN,true>(i,vy,v,vk,up)); }
    else { const int w=row(f),a=(w?w:nphi)-1,c=w+1<nphi?w+1:0; const int rb[3]={s[w*ny+lo],s[a*ny+lo],s[c*ny+lo]},re[3]={s[w*ny+hi],s[a*ny+hi],s[c*ny+hi]}; const double rf[3]={f,w?f:f+kTwoPi,w+1<nphi?f:f-kTwoPi};
      if(re[0]-rb[0]+re[1]-rb[1]+re[2]-rb[2]>8*(MAXV-8)) return exact<ANN>(y,f,k,self,newid);
      for(int q=0;q<3;q++){ const __m256 v=_mm256_set1_ps(float(rf[q])); for(int i=rb[q];i<re[q];i+=8) put(i,vec<ANN,false>(i,vy,v,vk,up)); } }
    if(novf){ const __m256 v=_mm256_set1_ps(float(f)); for(int i=ovf;i<ovf+novf;i+=8) put(i,vec<ANN,true>(i,vy,v,vk,up)); }
    if(ANN&&__builtin_expect(!_mm256_testz_ps(up,up),0)) return exact<ANN>(y,f,k,self,newid);
    const __m256 thr=_mm256_set1_ps(hminf(best)*ETA+ferr); Near r{R2,-1};
    for(int v=0;v<nv;v++){ int m=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(wbuf+8*v),thr,_CMP_LE_OQ)); while(m){ int j=ID[wbase[v]+__builtin_ctz(m)]; m&=m-1; if(!(kK[j]>=k)) return exact<false>(y,f,k,self,newid); double d=dist(j,y,f); if(d<r.d)r={d,j}; } }
    return r; }
  // plain FP64 version of the same search (rare); also performs announcements
  template<bool ANN> __attribute__((noinline)) Near exact(double y,double f,double k,int self,int newid){ ST3(exact++); Near r{R2,-1}; const double w0=Rm+slack; int lo=ycell(y-w0),hi=ycell(y+w0)+1,w=row(f);
    auto one=[&](int x){ int j=ID[x]; if(x==self||j<0)return; double d=dist(j,y,f); if(kK[j]>=k&&d<r.d)r={d,j}; if(ANN&&kK[j]<=k&&d<kN[j]){ ST3(updates++); kN[j]=d;kNN[j]=newid;Nf[x]=infl(d);setD(x,kK[j]*d);redo=true; } };
    for(int q=nphi==1?0:-1;q<=(nphi==1?0:1);q++){ int a=(w+q+nphi)%nphi; for(int x=start[a*ny+lo];x<start[a*ny+hi];x++)one(x); } for(int x=ovf;x<ovf+novf;x++)one(x); return r; }
  template<int MODE,bool ANN,bool SELF> __attribute__((always_inline)) inline Near nearest(double y,double f,double k,int self,int newid){ if(MODE==1) return nearestW<1,ANN,SELF>(y,f,k,self,newid); if(MODE==2) return nearestW<2,ANN,SELF>(y,f,k,self,newid); return nearestL<ANN,SELF>(y,f,k,self,newid); }

  template<int MODE> void init_nn(){ for(int e=0;e<n;e++){ const int j=ID[e]; Near r=nearest<MODE,false,true>(kY[j],kF[j],kK[j],e,0); kN[j]=r.d;Nf[e]=infl(r.d);kNN[j]=r.id;D[e]=kK[j]*r.d; } }

  // ---- minimum tracking: 16-way hierarchy over d_i in entry order ---------------------------------
  static double hmin4(__m256d a){ __m128d c=_mm_min_pd(_mm256_castpd256_pd128(a),_mm256_extractf128_pd(a,1)); return _mm_cvtsd_f64(_mm_min_sd(c,_mm_unpackhi_pd(c,c))); }
  static double min16(const double*d){ return hmin4(_mm256_min_pd(_mm256_min_pd(_mm256_load_pd(d),_mm256_load_pd(d+4)),_mm256_min_pd(_mm256_load_pd(d+8),_mm256_load_pd(d+12)))); }
  static double min16x(const double*d,int l){ const double*t=LANE+15-l; return hmin4(_mm256_min_pd(_mm256_min_pd(_mm256_max_pd(_mm256_load_pd(d),_mm256_loadu_pd(t)),_mm256_max_pd(_mm256_load_pd(d+4),_mm256_loadu_pd(t+4))),_mm256_min_pd(_mm256_max_pd(_mm256_load_pd(d+8),_mm256_loadu_pd(t+8)),_mm256_max_pd(_mm256_load_pd(d+12),_mm256_loadu_pd(t+12))))); }
  static int eq16(const double*d,double v){ __m256d x=_mm256_set1_pd(v); return _mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d),x,_CMP_EQ_OQ))|_mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d+4),x,_CMP_EQ_OQ))<<4|_mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d+8),x,_CMP_EQ_OQ))<<8|_mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d+12),x,_CMP_EQ_OQ))<<12; }
  void build_min(){ for(int b=0;b<nL1;b++)L1[b]=min16(D+16*b); int e=(nL1+15)&~15; for(int b=nL1;b<e;b++)L1[b]=INF; nL2=e/16; if(nL2>1)for(int b=0;b<nL2;b++)L2[b]=min16(L1+16*b); }
  void setD(int e,double d){ D[e]=d; int b=e>>4; L1[b]=min16(D+16*b); if(nL2>1)L2[b>>4]=min16(L1+16*(b>>4)); }
  void lowerD(int e,double d){ D[e]=d; int b=e>>4; if(d<L1[b]){L1[b]=d; if(nL2>1&&d<L2[b>>4])L2[b>>4]=d;} }           // e was empty
  __attribute__((always_inline)) void drop(int e){ const int b=e>>4; const double old=D[e]; if(old==L1[b]){ const double m=min16x(D+16*b,e&15); L1[b]=m; if(nL2>1)L2[b>>4]=min16(L1+16*(b>>4)); } D[e]=INF; }
  __attribute__((always_inline)) void argmin(int&e,double&v)const{ int c=0; double m; if(nL2>1){ m=L2[0]; for(int i=1;i<nL2;i++){ bool l=L2[i]<m; m=l?L2[i]:m; c=l?i:c; } } else m=min16(L1); int q=eq16(L1+16*c,m); int b=16*c+__builtin_ctz(q|0x10000); e=16*b+__builtin_ctz(eq16(D+16*b,m)|0x10000); v=m; }

  // ---- main loop -----------------------------------------------------------------------------------
  void dispatch(){ switch(mode){case 0:init_nn<0>();break;case 1:init_nn<1>();break;case 2:init_nn<2>();break;default:init_nn<3>();} build_min(); nid=n;
    while(alive>0){ switch(mode){case 0:loop<0>();break;case 1:loop<1>();break;case 2:loop<2>();break;default:loop<3>();} if(alive>0)rebuild(); } nmerge=nid-n; }
  template<int MODE> __attribute__((noinline)) void loop(){ int e; double de; argmin(e,de);
    while(alive>rebuild_at){ ST3(steps++); 
      if(__builtin_expect(!(de<INF),0)) { e=0; while(ID[e]<0)e++; hist[hist_n++]={ID[e],-1,INF}; jet_id[njets++]=ID[e]; pos[ID[e]]=-1; ID[e]=-1;Yf[e]=INFF; alive--; continue; }
      const int ia=ID[e],nn=kNN[ia];
      if(nn<0){ hist[hist_n++]={ia,-1,de*invR2}; jet_id[njets++]=ia; pos[ia]=-1; Yf[e]=INFF; ID[e]=-1; drop(e); alive--; argmin(e,de); continue; }
      const int f=pos[nn]; if(__builtin_expect(f<0,0)){ ST3(research++); Near r=nearest<MODE,false,true>(kY[ia],kF[ia],kK[ia],e,0); kN[ia]=r.d;Nf[e]=infl(r.d);kNN[ia]=r.id; setD(e,kK[ia]*r.d); argmin(e,de); continue; }
      ST3(merges++); hist[hist_n++]={ia,nn,de*invR2}; const __m256d p=_mm256_add_pd(_mm256_load_pd(P+4*ia),_mm256_load_pd(P+4*nn)); _mm256_store_pd(P+4*nid,p);
      const int c1=kC[ia],c2=kC[nn]; pos[ia]=pos[nn]=-1; Yf[e]=Yf[f]=INFF; ID[e]=ID[f]=-1; drop(e);drop(f); alive--;
      int rest; double rd; argmin(rest,rd);                     // does not depend on the new jet
      const __m128d q=_mm256_castpd256_pd128(p); const double kt2=_mm_cvtsd_f64(_mm_dp_pd(q,q,0x31)); double y,ph,k; rap_phi1(p,kt2,y,ph,k); kY[nid]=y;kF[nid]=ph;kK[nid]=k;
      const Near r=nearest<MODE,true,false>(y,ph,k,-1,nid);
      int at,cc; if(nphi==1&&ny==1){at=e;cc=0;} else { const int c=row(ph)*ny+ycell(y); if(__builtin_expect((c==c1)|(c==c2),1)){ at=c==c1?e:f; cc=c; } else at=place(c,y,e,f,c1,c2,cc); }
      const double d=k*r.d; kN[nid]=r.d;kNN[nid]=r.id;kC[nid]=cc;pos[nid]=at; Yf[at]=float(y);Ff[at]=float(ph);Kf[at]=float(k);Nf[at]=infl(r.d);ID[at]=nid; lowerD(at,d); nid++;
      if(__builtin_expect(redo,0)){ redo=false; argmin(rest,rd); }
      if(d<rd){ ST3(bnext++); e=at;de=d; } else { e=rest;de=rd; } } }
  // new jet whose cell c is not a parent's cell: use a parent's hole in the same row if close, else a hole in c, else overflow
  __attribute__((noinline)) int place(int c,double y,int e,int f,int c1,int c2,int&cc){ const double w=1/invwy; double best=INF; int at=-1;
    for(int t=0;t<2;t++){ int h=t?c2:c1,x=t?f:e; if(h/ny!=c/ny||x>=ovf)continue; double lo=ymin+(h%ny)*w,m=std::max(std::max(lo-y,y-(lo+w)),0.0)+1e-9; if(m<best){best=m;at=x;cc=h;} }
    if(best<=std::max(slack,0.12*R_)){ ST3(misplaced++); slack=std::max(slack,best); return at; }
    cc=c; for(int i=start[c];i<start[c+1];i++) if(ID[i]<0) return i; ST3(overflow++); at=ovf+novf++; if(novf==OVF)rebuild_at=1<<30; return at; }
  void finish(){ for(int j=0;j<njets;j++) label[jet_id[j]]=j; int id=n+nmerge; for(int s=hist_n-1;s>=0;s--) if(hist[s].b>=0){ id--; int l=label[id]; label[hist[s].a]=l; label[hist[s].b]=l; } }
};
}
