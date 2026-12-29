#pragma once
// fastakt v2: anti-kT (E-scheme), FP64 results, single thread, AVX2+FMA.
//
// Algorithm
//  * "The harder jet owns the pair": d_i = kt2_i*min(R^2, dR^2 to nearest jet that is not harder than i).
//    min_i d_i equals FastJet's min over all d_ij,d_iB. A merged jet is (for R<pi/2) harder than its parents,
//    so it practically never has to be announced to other jets.
//  * Stale neighbours are repaired only when they reach the top (stored distance stays a lower bound).
// Hardware
//  * Neighbour searches run on an FP32 mirror (8 lanes) that only *selects candidates*, with an error margin
//    that provably contains the true nearest neighbour; the decision and the stored value are FP64.
//  * phi wrap-around is a per-row constant; no abs/min in the kernel.
//  * The next minimum is computed without waiting for the new jet, which is then compared to it in a
//    predictable branch: successive recombinations overlap in the out-of-order window.
#include "../kinematics.hh"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <new>
#include <algorithm>
#include <limits>
namespace fakt2 {
using namespace fakt;
constexpr double INF=std::numeric_limits<double>::infinity(); constexpr float INFF=std::numeric_limits<float>::infinity();
struct Merge{ int a,b; double dij; };            // b=-1: beam. ids: 0..n-1 particles, then merged jets in order
#ifdef FAKT_STATS
struct Stats{ long steps=0,merges=0,research=0,updates=0,rebuild=0,overflow=0,scanvec=0,searchvec=0,ambig=0,samehole=0,cellhole=0,bnext=0; void print(double k,int N)const{ printf(" steps %.3f",steps*k); printf(" merges %.3f",merges*k); printf(" research %.3f",research*k); printf(" updates %.3f",updates*k); printf(" rebuild %.3f",rebuild*k); printf(" overflow %.3f",overflow*k); printf(" scanvec %.3f",scanvec*k); printf(" searchvec %.3f",searchvec*k); printf(" ambig %.3f",ambig*k); printf(" samehole %.3f",samehole*k); printf(" cellhole %.3f",cellhole*k); printf(" bnext %.3f",bnext*k); puts(""); (void)N; } };
#define ST2(x) (st.x)
#else
#define ST2(x) ((void)0)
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
  void run(const double*p4,int n_,double R){ n=n_; njets=nmerge=hist_n=0; if(n<=0)return; R_=R;R2=R*R;invR2=1/R2;Rm=R*(1+1e-9); load(p4); build_first(); init_nn(); loop(); finish(); }
#ifndef FAKT_OPEN
private:
#endif
  static const int OVF=16, SLOP=40;
  double R_,R2,invR2,Rm,ymin,ymax_,invwy,invwf; float ferr,R2f; int nphi,ny,ovf,novf,nL1,nL2,alive,rebuild_at,hist_n; bool wrapfull;
  Buf<double> kY,kF,kK, Y,F,K,ND,D, Y2,F2,K2,ND2,D2, L1,L2; Buf<float> Yf,Ff,Kf,Nf; Buf<int> ID,NN,CE,ID2,NN2,cellof,pos,start;
  static constexpr float ETA=1.0f+1.0f/1024;
  float infl(double d)const{ return float(d)*ETA+ferr; }

  void load(const double*p4){
    size_t m=2*size_t(n)+8; P.need(4*m); hist.need(m); pos.need(m); jet_id.need(n+4); label.need(m); kY.need(n+8);kF.need(n+8);kK.need(n+8);
    memcpy(P.p,p4,sizeof(double)*4*n); for(int i=n;i<n+4;i++){P[4*i]=1;P[4*i+1]=1;P[4*i+2]=0;P[4*i+3]=2;}
    const __m256d tiny=_mm256_set1_pd(1e-300),one=_mm256_set1_pd(1),huge=_mm256_set1_pd(1e300); __m256d lo=_mm256_set1_pd(INF),hi=_mm256_set1_pd(-INF);
    for(int i=0;i<n;i+=4){ __m256d a=_mm256_load_pd(P+4*i),b=_mm256_load_pd(P+4*i+4),c=_mm256_load_pd(P+4*i+8),d=_mm256_load_pd(P+4*i+12);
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
  void geometry(int m){ nphi=int(kTwoPi/Rm); if(nphi>126)nphi=126; if(nphi<4||m<=DENSE)nphi=1; wrapfull=nphi==1; invwf=nphi/kTwoPi;
    double ext=ymax_-ymin; if(!(ext>1e-3))ext=1e-3; int want=wrapfull&&m<=DENSE?1:int(double(m)/(1.5*nphi))+1; if(want>512)want=512; ny=want; invwy=ny/ext; }
  static const int DENSE=40;
  void build_first(){ geometry(n); alloc(n); int nc=nphi*ny; int*s=start; memset(s,0,sizeof(int)*(nc+3)); cellof.need(n+8);
    for(int i=0;i<n;i++){ int c=row(kF[i])*ny+ycell(kY[i]); cellof[i]=c; s[c+2]++; } for(int c=2;c<=nc+1;c++) s[c]+=s[c-1];
    for(int i=0;i<n;i++){ int c=cellof[i],e=s[c+1]++; Y[e]=kY[i];F[e]=kF[i];K[e]=kK[i];Yf[e]=float(kY[i]);Ff[e]=float(kF[i]);Kf[e]=float(kK[i]);ID[e]=i;CE[e]=c;pos[i]=e; }
    alive=n; pad(n); }
  void alloc(int m){ size_t s=m+OVF+SLOP+16; Y.need(s);F.need(s);K.need(s);ND.need(s);D.need(s);Yf.need(s);Ff.need(s);Kf.need(s);Nf.need(s);ID.need(s);NN.need(s);CE.need(s);start.need(nphi*ny+8);L1.need(s/16+40);L2.need(s/256+20); }
  void pad(int m){ ovf=m;novf=0; int M=m+OVF; for(int e=m;e<M+SLOP;e++){Yf[e]=INFF;Ff[e]=0;Kf[e]=0;Nf[e]=0;D[e]=INF;ID[e]=-1;} nL1=(M+15)/16; rebuild_at=m>=96&&!wrapfull?m/2:0; }

  // ---- candidate selection on the FP32 mirror ------------------------------------------------------
  struct Near{ double d; int e; };              // e<0: nothing within R
  template<bool ANN,bool SELF> __attribute__((always_inline)) inline Near nearest(double y,double f,double k,int self,int nid){
    const float yf=float(y),kf=float(k); const __m256 vy=_mm256_set1_ps(yf),vk=_mm256_set1_ps(kf); __m256 best=_mm256_set1_ps(R2f),inf=_mm256_set1_ps(INFF); __m256 up=_mm256_setzero_ps();
    alignas(32) float buf[MAXV*8]; int base[MAXV]; int nv=0; 
    int rb[4],rn[4]; float rf[4]; int nr;
    const int*s=start; const int lo=ycell(y-Rm),hi=ycell(y+Rm)+1;
    if(wrapfull){ rb[0]=s[lo]; rn[0]=s[hi]-s[lo]; rf[0]=float(f); nr=1; }
    else { int w=row(f),a=w?w-1:nphi-1,c=w+1<nphi?w+1:0; rb[0]=s[w*ny+lo];rn[0]=s[w*ny+hi]-rb[0]; rb[1]=s[a*ny+lo];rn[1]=s[a*ny+hi]-rb[1]; rb[2]=s[c*ny+lo];rn[2]=s[c*ny+hi]-rb[2];
      rf[0]=float(f); rf[1]=float(w?f:f+kTwoPi); rf[2]=float(w+1<nphi?f:f-kTwoPi); nr=3; }
    #define FAKT_VEC(i,vf,FULL) { __m256 df=_mm256_sub_ps(_mm256_loadu_ps(Ff+(i)),vf),dy=_mm256_sub_ps(_mm256_loadu_ps(Yf+(i)),vy); \
        if(FULL){ df=_mm256_andnot_ps(_mm256_set1_ps(-0.0f),df); df=_mm256_min_ps(df,_mm256_sub_ps(_mm256_set1_ps(float(kTwoPi)),df)); } \
        __m256 d=_mm256_fmadd_ps(df,df,_mm256_mul_ps(dy,dy)),kk=_mm256_loadu_ps(Kf+(i)); \
        if(ANN) up=_mm256_or_ps(up,_mm256_and_ps(_mm256_cmp_ps(d,_mm256_loadu_ps(Nf+(i)),_CMP_LT_OQ),_mm256_cmp_ps(kk,vk,_CMP_LE_OQ))); \
        d=_mm256_blendv_ps(inf,d,_mm256_cmp_ps(kk,vk,_CMP_GE_OQ)); \
        if(SELF) d=_mm256_blendv_ps(d,inf,_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_add_epi32(_mm256_set1_epi32(i),_mm256_setr_epi32(0,1,2,3,4,5,6,7)),_mm256_set1_epi32(self)))); \
        _mm256_store_ps(buf+8*nv,d); base[nv++]=(i); best=_mm256_min_ps(best,d); ST2(scanvec++); }
    if(!wrapfull){ // first vector of each run unconditionally (over-reading is harmless), rest in rarely/regularly taken loops
      __m256 v0=_mm256_set1_ps(rf[0]),v1=_mm256_set1_ps(rf[1]),v2=_mm256_set1_ps(rf[2]);
      FAKT_VEC(rb[0],v0,false) FAKT_VEC(rb[1],v1,false) FAKT_VEC(rb[2],v2,false)
      if(__builtin_expect(novf>0,0)){ __m256 v=_mm256_set1_ps(rf[0]); for(int i=ovf;i<ovf+novf;i+=8) FAKT_VEC(i,v,true) }
      if((rn[0]>8)|(rn[1]>8)|(rn[2]>8)){
        for(int q=0;q<3;q++){ __m256 v=_mm256_set1_ps(rf[q]); for(int i=8;i<rn[q];i+=8){ if(__builtin_expect(nv>=MAXV,0)) return exact<ANN>(y,f,k,self,nid); FAKT_VEC(rb[q]+i,v,false) } } }
    } else { __m256 v=_mm256_set1_ps(rf[0]); for(int i=0;i<rn[0];i+=8){ if(__builtin_expect(nv>=MAXV-3,0)) return exact<ANN>(y,f,k,self,nid); FAKT_VEC(rb[0]+i,v,true) }
      if(novf) for(int i=ovf;i<ovf+novf;i+=8) FAKT_VEC(i,v,true) }
    #undef FAKT_VEC
    if(ANN&&__builtin_expect(!_mm256_testz_ps(up,up),0)) return exact<ANN>(y,f,k,self,nid);
    __m128 h=_mm_min_ps(_mm256_castps256_ps128(best),_mm256_extractf128_ps(best,1)); h=_mm_min_ps(h,_mm_movehl_ps(h,h)); h=_mm_min_ss(h,_mm_movehdup_ps(h));
    const __m256 thr=_mm256_set1_ps(_mm_cvtss_f32(h)*ETA+ferr); int cnt=0,ix=-1;
    if(nv<=4){ // up to 32 lanes: one mask word, no branches
      unsigned m=0; if(!wrapfull&&nv==3) m=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(buf),thr,_CMP_LE_OQ))|_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(buf+8),thr,_CMP_LE_OQ))<<8|_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(buf+16),thr,_CMP_LE_OQ))<<16;
      else for(int v=0;v<nv;v++) m|=unsigned(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(buf+8*v),thr,_CMP_LE_OQ)))<<(8*v);
      cnt=__builtin_popcount(m); if(cnt==0) return {R2,-1}; int t=__builtin_ctz(m); ix=base[t>>3]+(t&7);
    } else for(int v=0;v<nv;v++){ int m=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(buf+8*v),thr,_CMP_LE_OQ)); if(m){ cnt+=__builtin_popcount(m); ix=base[v]+__builtin_ctz(m);} }
    if(cnt==0) return {R2,-1};
    if(__builtin_expect(cnt==1&&K[ix]>=k,1)){ double d=dist(ix,y,f); return d<R2?Near{d,ix}:Near{R2,-1}; }
    ST2(ambig++); Near r{R2,-1};
    for(int v=0;v<nv;v++){ int m=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(buf+8*v),thr,_CMP_LE_OQ)); while(m){ int x=base[v]+__builtin_ctz(m); m&=m-1; if(!(K[x]>=k)) return exact<false>(y,f,k,self,nid); double d=dist(x,y,f); if(d<r.d)r={d,x}; } }
    return r; }
  static const int MAXV=512;
  double dist(int e,double y,double f)const{ double df=std::fabs(F[e]-f),dy=Y[e]-y; df=std::min(df,kTwoPi-df); return df*df+dy*dy; }
  // plain FP64 version of the same search over all entries within reach (rare)
  template<bool ANN> __attribute__((noinline)) Near exact(double y,double f,double k,int self,int nid){ Near r{R2,-1}; int lo=ycell(y-Rm),hi=ycell(y+Rm)+1; int w=row(f);
    auto one=[&](int x){ if(x==self||!(Yf[x]<INFF))return; double d=dist(x,y,f); if(K[x]>=k&&d<r.d)r={d,x}; if(ANN&&K[x]<=k&&d<ND[x]){ ST2(updates++); ND[x]=d;NN[x]=nid;Nf[x]=infl(d);setD(x,K[x]*d); redo=true; } };
    for(int q=wrapfull?0:-1;q<=(wrapfull?0:1);q++){ int a=(w+q+nphi)%nphi; for(int x=start[a*ny+lo];x<start[a*ny+hi];x++)one(x); } for(int x=ovf;x<ovf+novf;x++)one(x); return r; }

  void init_nn(){ for(int e=0;e<n;e++){ Near r=nearest<false,true>(Y[e],F[e],K[e],e,0); ND[e]=r.d;Nf[e]=infl(r.d);NN[e]=r.e>=0?ID[r.e]:-1;D[e]=K[e]*r.d; } }

  // ---- minimum tracking: 16-way hierarchy over d_i in entry order ---------------------------------
  static double hmin4(__m256d a){ __m128d c=_mm_min_pd(_mm256_castpd256_pd128(a),_mm256_extractf128_pd(a,1)); return _mm_cvtsd_f64(_mm_min_sd(c,_mm_unpackhi_pd(c,c))); }
  static double min16(const double*d){ return hmin4(_mm256_min_pd(_mm256_min_pd(_mm256_load_pd(d),_mm256_load_pd(d+4)),_mm256_min_pd(_mm256_load_pd(d+8),_mm256_load_pd(d+12)))); }
  // min of the 16 entries with lane l ignored (no store->load round trip)
  static double min16x(const double*d,int l){ const double*t=LANE+15-l; return hmin4(_mm256_min_pd(_mm256_min_pd(_mm256_max_pd(_mm256_load_pd(d),_mm256_loadu_pd(t)),_mm256_max_pd(_mm256_load_pd(d+4),_mm256_loadu_pd(t+4))),_mm256_min_pd(_mm256_max_pd(_mm256_load_pd(d+8),_mm256_loadu_pd(t+8)),_mm256_max_pd(_mm256_load_pd(d+12),_mm256_loadu_pd(t+12))))); }
  static int eq16(const double*d,double v){ __m256d x=_mm256_set1_pd(v); return _mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d),x,_CMP_EQ_OQ))|_mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d+4),x,_CMP_EQ_OQ))<<4|_mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d+8),x,_CMP_EQ_OQ))<<8|_mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d+12),x,_CMP_EQ_OQ))<<12; }
  void build_min(){ for(int b=0;b<nL1;b++)L1[b]=min16(D+16*b); int e=(nL1+15)&~15; for(int b=nL1;b<e;b++)L1[b]=INF; nL2=e/16; if(nL2>1)for(int b=0;b<nL2;b++)L2[b]=min16(L1+16*b); }
  void setD(int e,double d){ D[e]=d; int b=e>>4; L1[b]=min16(D+16*b); if(nL2>1)L2[b>>4]=min16(L1+16*(b>>4)); }    // general, slow
  void lowerD(int e,double d){ D[e]=d; int b=e>>4; if(d<L1[b]){L1[b]=d; if(nL2>1&&d<L2[b>>4])L2[b>>4]=d;} }           // e was empty
  void drop(int e){ int b=e>>4; double m=min16x(D+16*b,e&15); D[e]=INF; L1[b]=m; if(nL2>1)L2[b>>4]=min16(L1+16*(b>>4)); }
  void argmin(int&e,double&v)const{ int c=0; double m; if(nL2>1){ m=L2[0]; for(int i=1;i<nL2;i++){ bool l=L2[i]<m; m=l?L2[i]:m; c=l?i:c; } } else m=min16(L1); int q=eq16(L1+16*c,m); int b=16*c+__builtin_ctz(q|0x10000); e=16*b+__builtin_ctz(eq16(D+16*b,m)|0x10000); v=m; }

  void loop(){ build_min(); int nid=n; int e; double de; argmin(e,de);
    while(alive>0){ ST2(steps++); const int ia=ID[e],nn=NN[e];
      if(!(de<INF)) { e=0; while(ID[e]<0)e++; hist[hist_n++]={ID[e],-1,INF}; jet_id[njets++]=ID[e]; ID[e]=-1;Yf[e]=INFF; alive--; continue; }
      if(nn<0){ hist[hist_n++]={ia,-1,de*invR2}; jet_id[njets++]=ia; pos[ia]=-1; Yf[e]=INFF; ID[e]=-1; drop(e); alive--; argmin(e,de); }
      else { const int f=pos[nn]; if(__builtin_expect(f<0,0)){ ST2(research++); Near r=nearest<false,true>(Y[e],F[e],K[e],e,0); ND[e]=r.d;Nf[e]=infl(r.d);NN[e]=r.e>=0?ID[r.e]:-1; setD(e,K[e]*r.d); argmin(e,de); continue; }
        ST2(merges++); hist[hist_n++]={ia,nn,de*invR2}; const __m256d p=_mm256_add_pd(_mm256_load_pd(P+4*ia),_mm256_load_pd(P+4*nn)); _mm256_store_pd(P+4*nid,p);
        const int c1=CE[e],c2=CE[f],e1=e; pos[ia]=pos[nn]=-1; Yf[e]=Yf[f]=INFF; ID[e]=ID[f]=-1; drop(e);drop(f); alive--;
        int rest; double rd; argmin(rest,rd);                     // does not depend on the new jet
        const __m128d q=_mm256_castpd256_pd128(p); const double kt2=_mm_cvtsd_f64(_mm_dp_pd(q,q,0x31)); double y,ph,k; rap_phi1(p,kt2,y,ph,k);
        const Near r=nearest<true,false>(y,ph,k,-1,nid); const int nb=r.e>=0?ID[r.e]:-1;
        const int c=row(ph)*ny+ycell(y); int at;
        if(__builtin_expect(c==c2||c==c1,1)) { at=c==c1?e1:f; ST2(samehole++);} else at=hole(c);
        const double d=k*r.d; Y[at]=y;F[at]=ph;K[at]=k;ND[at]=r.d;Yf[at]=float(y);Ff[at]=float(ph);Kf[at]=float(k);Nf[at]=infl(r.d);ID[at]=nid;NN[at]=nb;CE[at]=c;pos[nid]=at; lowerD(at,d); nid++;
        if(__builtin_expect(redo,0)){ redo=false; argmin(rest,rd); }
        if(d<rd){ ST2(bnext++); e=at;de=d; } else { e=rest;de=rd; } }
      if(alive<=rebuild_at&&alive>0){ rebuild(); argmin(e,de); } }
    nmerge=nid-n; }
  bool redo=false;
  __attribute__((noinline)) int hole(int c){ for(int i=start[c];i<start[c+1];i++) if(ID[i]<0){ST2(cellhole++);return i;} ST2(overflow++); int at=ovf+novf++; if(novf==OVF)rebuild_at=1<<30; return at; }
  void rebuild(){ ST2(rebuild++); int m=0,end=ovf+novf; Y2.need(end+8);F2.need(end+8);K2.need(end+8);ND2.need(end+8);D2.need(end+8);ID2.need(end+8);NN2.need(end+8);
    for(int e=0;e<end;e++){ Y2[m]=Y[e];F2[m]=F[e];K2[m]=K[e];ND2[m]=ND[e];D2[m]=D[e];ID2[m]=ID[e];NN2[m]=NN[e];m+=ID[e]>=0; }
    geometry(m); alloc(m); int nc=nphi*ny; int*s=start; memset(s,0,sizeof(int)*(nc+3)); cellof.need(m+8);
    for(int i=0;i<m;i++){ int c=row(F2[i])*ny+ycell(Y2[i]); cellof[i]=c; s[c+2]++; } for(int c=2;c<=nc+1;c++) s[c]+=s[c-1];
    for(int i=0;i<m;i++){ int c=cellof[i],e=s[c+1]++; Y[e]=Y2[i];F[e]=F2[i];K[e]=K2[i];ND[e]=ND2[i];D[e]=D2[i];Yf[e]=float(Y2[i]);Ff[e]=float(F2[i]);Kf[e]=float(K2[i]);Nf[e]=infl(ND2[i]);ID[e]=ID2[i];NN[e]=NN2[i];CE[e]=c;pos[ID2[i]]=e; }
    alive=m; pad(m); build_min(); }
  void finish(){ for(int j=0;j<njets;j++) label[jet_id[j]]=j; int id=n+nmerge; for(int s=hist_n-1;s>=0;s--) if(hist[s].b>=0){ id--; int l=label[id]; label[hist[s].a]=l; label[hist[s].b]=l; } }
};
}
