#pragma once
// fastakt: anti-kT (E-scheme) clustering, FP64, single thread, AVX2.
//
//  * directed distances d_i = kt2_i*min(R^2, dR^2 to nearest SOFTER jet); the harder of a pair owns it,
//    so a new jet only has to be announced to jets that are harder than itself.
//  * lazy nearest-neighbour repair: when an NN vanishes the stored distance stays a valid lower bound.
//  * rows in phi, contiguous in y: a neighbourhood is <=3 straight runs of memory in SoA form.
//  * holes stay in place (y=inf), the merged jet drops into a parent's hole: no data movement.
//  * two/three-level minimum over d_i stored in entry order.
#include "../kinematics.hh"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <new>
#include <vector>
#include <limits>
namespace fakt {
constexpr double INF=std::numeric_limits<double>::infinity();
struct Merge{ int a,b; double dij; };            // b=-1: beam. ids: 0..n-1 particles, then merged jets in order
#ifdef FAKT_STATS
struct Stats{ long steps=0,merges=0,research=0,updates=0,rebuild=0,overflow=0,scanvec=0,searchvec=0,ranges=0,samehole=0,cellhole=0,neverpop=0; void print(double k,int N)const{ printf(" steps %.3f",steps*k); printf(" merges %.3f",merges*k); printf(" research %.3f",research*k); printf(" updates %.3f",updates*k); printf(" rebuild %.3f",rebuild*k); printf(" overflow %.3f",overflow*k); printf(" scanvec %.3f",scanvec*k); printf(" searchvec %.3f",searchvec*k); printf(" ranges %.3f",ranges*k); printf(" samehole %.3f",samehole*k); printf(" cellhole %.3f",cellhole*k); printf(" neverpop %.3f",neverpop*k); puts(""); (void)N; } };
#define ST(x) (st.x)
#else
#define ST(x) ((void)0)
#endif
template<class T> struct Buf{ T*p=nullptr; size_t cap=0; ~Buf(){free(p);} 
  void need(size_t n){ if(n>cap){ free(p); cap=n+n/2+64; size_t b=(cap*sizeof(T)+63)&~size_t(63); p=(T*)aligned_alloc(64,b); if(!p)throw std::bad_alloc(); memset((void*)p,0,b);} }
  template<class I> T&operator[](I i){return p[i];} template<class I> const T&operator[](I i)const{return p[i];} operator T*(){return p;} operator const T*()const{return p;} };

class Clusterer{
public:
  // results of the last run
  int n=0,njets=0,nmerge=0;
  Buf<Merge> hist; Buf<double> P;                // P[4*id]: momentum of every (initial or merged) jet
  Buf<int> jet_id, label;                        // jet_id[j]: id of final jet j; label[i]: j that particle i ended in
#ifdef FAKT_STATS
  Stats st;
#endif
  void run(const double*p4,int n_,double R){ n=n_; njets=nmerge=0; if(n<=0)return; R_=R; R2=R*R; invR2=1/R2; load(p4); build_first(); init_nn(); loop(); finish(); }
private:
  double R_,R2,invR2, ymin,invwy,invwf; int nphi,ny,M,ovf,novf; static const int OVF=16;
  Buf<double> kY,kF,kK;                          // per input particle
  Buf<double> Y,F,K,ND,D; Buf<int> ID,NN,CE;     // per entry
  Buf<double> Y2,F2,K2,ND2,D2; Buf<int> ID2,NN2; Buf<int> cellof;
  Buf<int> pos;                                  // id -> entry, -1 if gone
  Buf<int> start; Buf<double> L1,L2; int nL1,nL2; int alive,rebuild_at;
  Buf<unsigned char> dirty; int dl[4096]; int ndl=0;

  static double scale(double kt2){ return kt2>1e-300?1.0/kt2:1e300; }
  void load(const double*p4){
    size_t m=2*size_t(n)+8; P.need(4*m); hist.need(m); pos.need(m); jet_id.need(n+4); label.need(m); kY.need(n+8);kF.need(n+8);kK.need(n+8);
    memcpy(P.p,p4,sizeof(double)*4*n); for(int i=n;i<n+4;i++){P[4*i]=1;P[4*i+1]=1;P[4*i+2]=0;P[4*i+3]=2;}
    const __m256d tiny=_mm256_set1_pd(1e-300),one=_mm256_set1_pd(1),huge=_mm256_set1_pd(1e300);
    for(int i=0;i<n;i+=4){ __m256d a=_mm256_load_pd(P+4*i),b=_mm256_load_pd(P+4*i+4),c=_mm256_load_pd(P+4*i+8),d=_mm256_load_pd(P+4*i+12);
      __m256d t0=_mm256_unpacklo_pd(a,b),t1=_mm256_unpackhi_pd(a,b),t2=_mm256_unpacklo_pd(c,d),t3=_mm256_unpackhi_pd(c,d);
      __m256d x=_mm256_permute2f128_pd(t0,t2,0x20),y=_mm256_permute2f128_pd(t1,t3,0x20),z=_mm256_permute2f128_pd(t0,t2,0x31),e=_mm256_permute2f128_pd(t1,t3,0x31);
      __m256d k=_mm256_fmadd_pd(x,x,_mm256_mul_pd(y,y)),r,f; rap_phi4(x,y,z,e,k,r,f);
      _mm256_store_pd(kY+i,r);_mm256_store_pd(kF+i,f); _mm256_store_pd(kK+i,_mm256_blendv_pd(huge,_mm256_div_pd(one,k),_mm256_cmp_pd(k,tiny,_CMP_GT_OQ))); } }

  int ycell(double y)const{ double c=(y-ymin)*invwy; return c>0?(c<ny-1?int(c):ny-1):0; }      // monotonic in y
  int row(double f)const{ int r=int(f*invwf); return r<nphi?r:nphi-1; }
  void geometry(int m){
    nphi=int(kTwoPi/(R_*(1+1e-9))); if(nphi>120)nphi=120; if(nphi<3)nphi=1; invwf=nphi/kTwoPi;
    double ext=ymax_-ymin; if(!(ext>1e-3))ext=1e-3; int want=int(double(m)/(OCC*nphi))+1; if(want>512)want=512; ny=want; invwy=ny/ext; }
  double ymax_;
  static constexpr double OCC=1.5;
  void build_first(){ // robust y range: clamp tails
    double lo=INF,hi=-INF; for(int i=0;i<n;i++){ lo=std::min(lo,kY[i]);hi=std::max(hi,kY[i]); } if(lo<-8)lo=-8; if(hi>8)hi=8; if(!(hi>lo)){lo=-1;hi=1;} ymin=lo;ymax_=hi;
    geometry(n); alloc(n); int nc=nphi*ny; memset(start.p,0,sizeof(int)*(nc+2));
    cellof.need(n+8); for(int i=0;i<n;i++){ int c=row(kF[i])*ny+ycell(kY[i]); cellof[i]=c; start[c+2]++; }
    for(int c=2;c<=nc+1;c++) start[c]+=start[c-1];
    for(int i=0;i<n;i++){ int c=cellof[i],e=start[c+1]++; Y[e]=kY[i];F[e]=kF[i];K[e]=kK[i];ID[e]=i;CE[e]=c;pos[i]=e; }
    alive=n; pad(n); }
  void alloc(int m){ size_t s=m+OVF+64; Y.need(s);F.need(s);K.need(s);ND.need(s);D.need(s);ID.need(s);NN.need(s);CE.need(s); start.need(nphi*ny+4); L1.need(s/16+20); L2.need(s/256+20); dirty.need(s/16+20); }
  void pad(int m){ ovf=m; novf=0; M=m+OVF; int e2=(M+31)&~15; for(int e=m;e<e2;e++){Y[e]=INF;F[e]=0;K[e]=INF;ND[e]=0;D[e]=INF;ID[e]=-1;NN[e]=-1;CE[e]=-1;} nL1=(M+15)/16; rebuild_at = m>=48? m/2:0; }

  static __m256d dist4(const double*y,const double*f,__m256d vy,__m256d vf){
    __m256d dy=_mm256_sub_pd(_mm256_loadu_pd(y),vy), df=_mm256_andnot_pd(_mm256_set1_pd(-0.0),_mm256_sub_pd(_mm256_loadu_pd(f),vf));
    df=_mm256_min_pd(df,_mm256_sub_pd(_mm256_set1_pd(kTwoPi),df)); return _mm256_fmadd_pd(df,df,_mm256_mul_pd(dy,dy)); }
  struct Runs{ int b[4],e[4],n; };
  void runs(double y,double f,Runs&r)const{ const double Rm=R_*(1+1e-9); int lo=ycell(y-Rm),hi=ycell(y+Rm)+1; r.n=0;
    if(nphi==1){ r.b[0]=start[lo];r.e[0]=start[hi];r.n=1; }
    else { int w=row(f); int a=w?w-1:nphi-1,c=w+1<nphi?w+1:0; const int*s=start.p; r.b[0]=s[w*ny+lo];r.e[0]=s[w*ny+hi];r.b[1]=s[a*ny+lo];r.e[1]=s[a*ny+hi];r.b[2]=s[c*ny+lo];r.e[2]=s[c*ny+hi];r.n=3; }
    if(novf){ r.b[r.n]=ovf;r.e[r.n]=ovf+novf;r.n++; } }
  // nearest softer neighbour of entry e (read-only search)
  void search(int e){ const double y=Y[e],f=F[e],k=K[e]; Runs r; runs(y,f,r); __m256d vy=_mm256_set1_pd(y),vf=_mm256_set1_pd(f),vk=_mm256_set1_pd(k),best=_mm256_set1_pd(R2);
    __m256i bi=_mm256_set1_epi64x(-1); const __m256i ve=_mm256_set1_epi64x(e), four=_mm256_set1_epi64x(4);
    for(int q=0;q<r.n;q++){ __m256i ix=_mm256_add_epi64(_mm256_set1_epi64x(r.b[q]),_mm256_setr_epi64x(0,1,2,3));
      for(int i=r.b[q];i<r.e[q];i+=4){ ST(searchvec++); __m256d d=dist4(Y+i,F+i,vy,vf); __m256d m=_mm256_and_pd(_mm256_cmp_pd(d,best,_CMP_LT_OQ),_mm256_cmp_pd(_mm256_loadu_pd(K+i),vk,_CMP_GE_OQ));
        m=_mm256_andnot_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(ix,ve)),m); best=_mm256_blendv_pd(best,d,m); bi=_mm256_blendv_epi8(bi,ix,_mm256_castpd_si256(m)); ix=_mm256_add_epi64(ix,four); } }
    int j; double b=hmin(best,bi,j); ND[e]=b; NN[e]=j>=0?ID[j]:-1; D[e]=k*b; }
  static double hmin(__m256d best,__m256i bi,int&j){ alignas(32) double b[4]; alignas(32) long long x[4]; _mm256_store_pd(b,best);_mm256_store_si256((__m256i*)x,bi); int u=b[1]<b[0]?1:0,v=b[3]<b[2]?3:2; if(b[v]<b[u])u=v; j=int(x[u]); return b[u]; }
  void init_nn(){ for(int e=0;e<n;e++) search(e); }

  static double min16(const double*d){ __m256d a=_mm256_min_pd(_mm256_load_pd(d),_mm256_load_pd(d+4)),b=_mm256_min_pd(_mm256_load_pd(d+8),_mm256_load_pd(d+12)); a=_mm256_min_pd(a,b); __m128d c=_mm_min_pd(_mm256_castpd256_pd128(a),_mm256_extractf128_pd(a,1)); return _mm_cvtsd_f64(_mm_min_sd(c,_mm_unpackhi_pd(c,c))); }
  static int eq16(const double*d,double v){ __m256d x=_mm256_set1_pd(v); int m=0; for(int i=0;i<4;i++) m|=_mm256_movemask_pd(_mm256_cmp_pd(_mm256_load_pd(d+4*i),x,_CMP_EQ_OQ))<<(4*i); return m; }
  void build_min(){ for(int b=0;b<nL1;b++)L1[b]=min16(D+16*b); int e=(nL1+15)&~15; for(int b=nL1;b<e;b++)L1[b]=INF; nL2=e/16; for(int b=0;b<nL2;b++)L2[b]=min16(L1+16*b); int e2=(nL2+3)&~3; for(int b=nL2;b<e2;b++)L2[b]=INF; memset(dirty.p,0,nL1+1); ndl=0; }
  void mark(int e){ int b=e>>4; if(!dirty[b]){dirty[b]=1;dl[ndl++]=b;} }
  void refresh(){ for(int q=0;q<ndl;q++){ int b=dl[q]; dirty[b]=0; L1[b]=min16(D+16*b); } for(int q=0;q<ndl;q++){ int c=dl[q]>>4; L2[c]=min16(L1+16*c);} ndl=0; }
  int argmin()const{ int c=0; double m=L2[0]; for(int i=1;i<nL2;i++) if(L2[i]<m){m=L2[i];c=i;} int b=16*c+__builtin_ctz(eq16(L1+16*c,m)); return 16*b+__builtin_ctz(eq16(D+16*b,m)); }

  void kill(int e){ Y[e]=INF; ND[e]=0; D[e]=INF; ID[e]=-1; mark(e); }
  void loop(){ build_min(); int nid=n; hist_n=0;
    while(alive>0){ ST(steps++); int e=argmin(); int nn=NN[e];
      if(nn<0){ if(ID[e]<0){fallback_done();return;} int id=ID[e]; hist[hist_n++]={id,-1,D[e]*invR2}; jet_id[njets++]=id; pos[id]=-1; kill(e); refresh(); alive--; }
      else { int f=pos[nn]; if(f<0){ ST(research++); search(e); mark(e); refresh(); continue; }
        ST(merges++); int ia=ID[e]; hist[hist_n++]={ia,nn,D[e]*invR2}; __m256d p=_mm256_add_pd(_mm256_load_pd(P+4*ia),_mm256_load_pd(P+4*nn)); _mm256_store_pd(P+4*nid,p);
        double px=P[4*nid],py=P[4*nid+1],kt2=px*px+py*py,y,ph; rap_phi1(p,kt2,y,ph); double k=scale(kt2); pos[ia]=pos[nn]=-1; int ce=CE[e],cf=CE[f]; kill(e);kill(f);
        merged(nid,y,ph,k,e,f,ce,cf); nid++; alive--; refresh(); }
      if(alive<=rebuild_at&&alive>0) rebuild(); } 
    nmerge=nid-n; }
  int hist_n=0;
  void merged(int id,double y,double f,double k,int e1,int e2,int c1,int c2){ Runs r; runs(y,f,r);
    __m256d vy=_mm256_set1_pd(y),vf=_mm256_set1_pd(f),vk=_mm256_set1_pd(k),best=_mm256_set1_pd(R2); __m256i bi=_mm256_set1_epi64x(-1); const __m256i four=_mm256_set1_epi64x(4);
    for(int q=0;q<r.n;q++){ __m256i ix=_mm256_add_epi64(_mm256_set1_epi64x(r.b[q]),_mm256_setr_epi64x(0,1,2,3));
      for(int i=r.b[q];i<r.e[q];i+=4){ ST(scanvec++); __m256d d=dist4(Y+i,F+i,vy,vf), kk=_mm256_loadu_pd(K+i); 
        int u=_mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(d,_mm256_loadu_pd(ND+i),_CMP_LT_OQ),_mm256_cmp_pd(kk,vk,_CMP_LE_OQ)));
        __m256d m=_mm256_and_pd(_mm256_cmp_pd(d,best,_CMP_LT_OQ),_mm256_cmp_pd(kk,vk,_CMP_GE_OQ)); best=_mm256_blendv_pd(best,d,m); bi=_mm256_blendv_epi8(bi,ix,_mm256_castpd_si256(m)); ix=_mm256_add_epi64(ix,four);
        if(u){ alignas(32) double dd[4]; _mm256_store_pd(dd,d); do{ int t=__builtin_ctz(u); u&=u-1; ST(updates++); int x=i+t; ND[x]=dd[t]; NN[x]=id; D[x]=dd[t]*K[x]; mark(x);}while(u); } } }
    int j; double b=hmin(best,bi,j); int c=row(f)*ny+ycell(y), at=-1;
    if(c==c2){at=e2;ST(samehole++);} else if(c==c1){at=e1;ST(samehole++);} else { for(int i=start[c];i<start[c+1];i++) if(ID[i]<0){at=i;ST(cellhole++);break;} }
    if(at<0){ at=ovf+novf++; ST(overflow++); if(novf==OVF) rebuild_at=1<<30; }
    Y[at]=y;F[at]=f;K[at]=k;ND[at]=b;D[at]=k*b;ID[at]=id;NN[at]=j>=0?ID[j]:-1;CE[at]=c; pos[id]=at; mark(at); }
  void rebuild(){ ST(rebuild++); int m=0; int end=ovf+novf; Y2.need(end+8);F2.need(end+8);K2.need(end+8);ND2.need(end+8);D2.need(end+8);ID2.need(end+8);NN2.need(end+8);
    for(int e=0;e<end;e++) if(ID[e]>=0){ Y2[m]=Y[e];F2[m]=F[e];K2[m]=K[e];ND2[m]=ND[e];D2[m]=D[e];ID2[m]=ID[e];NN2[m]=NN[e];m++; }
    geometry(m); alloc(m); int nc=nphi*ny; memset(start.p,0,sizeof(int)*(nc+2)); cellof.need(m+8);
    for(int i=0;i<m;i++){ int c=row(F2[i])*ny+ycell(Y2[i]); cellof[i]=c; start[c+2]++; } for(int c=2;c<=nc+1;c++) start[c]+=start[c-1];
    for(int i=0;i<m;i++){ int c=cellof[i],e=start[c+1]++; Y[e]=Y2[i];F[e]=F2[i];K[e]=K2[i];ND[e]=ND2[i];D[e]=D2[i];ID[e]=ID2[i];NN[e]=NN2[i];CE[e]=c;pos[ID2[i]]=e; }
    alive=m; pad(m); build_min(); }
  void fallback_done(){ nmerge=hist_n-njets; }
  void finish(){ int tot=n+nmerge; for(int j=0;j<njets;j++) label[jet_id[j]]=j; // walk merges backwards
    int id=tot; for(int s=hist_n-1;s>=0;s--) if(hist[s].b>=0){ id--; int l=label[id]; label[hist[s].a]=l; label[hist[s].b]=l; } }
public: int nhist()const{return hist_n;}
};
}
