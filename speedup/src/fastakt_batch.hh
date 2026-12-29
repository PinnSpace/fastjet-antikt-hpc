#pragma once
// fastakt batch engine: 8 events in lock-step, one per AVX2 lane. FP64 results, single thread.
//
//  * Dense O(n) search per recombination, but vectorised ACROSS events: no horizontal reductions, no
//    data-dependent branches in the kernel, kinematics 4-wide.
//  * Rows hold an FP32/int32 mirror. phi is a 32-bit fraction of a turn, so the 2pi wrap is integer overflow.
//  * Kernel keys carry the row number in their 10 low mantissa bits and best+second best are tracked: if the
//    two are not separated by more than the FP32 error budget the lane is redone in FP64. All decisions
//    (nearest neighbour, next recombination) are therefore exact FP64 decisions.
//  * "The harder jet owns the pair" (see fastakt5.hh).
//  * Lazy beam steps: a jet i without softer neighbour within R has d_iB = k_i R^2 >= k_h d(h,i) for any harder h,
//    so it cannot expire before a harder jet that already has it as neighbour absorbs it. Such jets leave the
//    race; only when somebody new comes near is it checked whether their beam step is already in the past.
#include "fastakt5.hh"
#include <vector>
namespace faktb {
using fakt5::Buf; using fakt5::Merge; using fakt5::INF; using fakt5::INFF; using namespace fakt;
#ifdef FAKT_STATS
struct BStats{ long steps=0,queries=0,ambigNN=0,ambigD=0,ann=0,expired=0,fallback=0,research=0; };
extern BStats bst; 
#define FBST(x) (bst.x)
#else
#define FBST(x) ((void)0)
#endif
#ifdef FAKT_FP32
#define FP32MODE 1
// Separate mode, NOT exact: kinematics and every decision in FP32 (momentum sums and E+-|pz| stay FP64). 8 jets at once.
static inline __attribute__((always_inline)) void rap_phi8f(__m256 x,__m256 y,__m256 A,__m256 B,__m256 pz,__m256&rap,__m256&phi,__m256&ik){ auto c=[](float v){return _mm256_set1_ps(v);}; const __m256 sg=c(-0.f),one=c(1); const __m256 kt2=_mm256_fmadd_ps(x,x,_mm256_mul_ps(y,y)); ik=_mm256_div_ps(one,kt2);
  __m256 ax=_mm256_andnot_ps(sg,x),ay=_mm256_andnot_ps(sg,y),mx=_mm256_max_ps(ax,ay),mn=_mm256_min_ps(ax,ay),big=_mm256_cmp_ps(mn,_mm256_mul_ps(mx,c(0.41421356f)),_CMP_GT_OQ); __m256 t=_mm256_div_ps(_mm256_sub_ps(mn,_mm256_and_ps(big,mx)),_mm256_add_ps(mx,_mm256_and_ps(big,mn))),z=_mm256_mul_ps(t,t);
  __m256 p=_mm256_fmadd_ps(z,_mm256_fmadd_ps(z,_mm256_fmadd_ps(z,c(8.05374449538e-2f),c(-1.38776856032e-1f)),c(1.99777106478e-1f)),c(-3.33329491539e-1f)); __m256 at=_mm256_fmadd_ps(_mm256_mul_ps(t,z),p,t);
  __m256 swap=_mm256_cmp_ps(ay,ax,_CMP_GT_OQ),neg=_mm256_cmp_ps(x,_mm256_setzero_ps(),_CMP_LT_OQ),nyg=_mm256_cmp_ps(y,_mm256_setzero_ps(),_CMP_LT_OQ),k=_mm256_and_ps(big,one),s=_mm256_setzero_ps();
  k=_mm256_blendv_ps(k,_mm256_sub_ps(c(2),k),swap);s=_mm256_xor_ps(s,_mm256_and_ps(swap,sg)); k=_mm256_blendv_ps(k,_mm256_sub_ps(c(4),k),neg);s=_mm256_xor_ps(s,_mm256_and_ps(neg,sg)); k=_mm256_blendv_ps(k,_mm256_sub_ps(c(8),k),nyg);s=_mm256_xor_ps(s,_mm256_and_ps(nyg,sg)); phi=_mm256_fmadd_ps(k,c(0.785398163397f),_mm256_xor_ps(at,s)); phi=_mm256_max_ps(phi,_mm256_setzero_ps());
  __m256 g=_mm256_max_ps(kt2,_mm256_mul_ps(A,B)),h=_mm256_mul_ps(A,A); __m256i ki=_mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(_mm256_castps_si256(g),_mm256_castps_si256(h)),_mm256_set1_epi32(1<<22)),23); __m256 hm=_mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(h),_mm256_slli_epi32(ki,23)));
  __m256 ls=_mm256_div_ps(_mm256_sub_ps(g,hm),_mm256_add_ps(g,hm)),zz=_mm256_mul_ps(ls,ls); __m256 lp=_mm256_mul_ps(zz,_mm256_fmadd_ps(zz,_mm256_fmadd_ps(zz,c(0.14285714f),c(0.2f)),c(0.33333333f))); __m256 r=_mm256_fmadd_ps(_mm256_cvtepi32_ps(ki),c(0.34657359f),_mm256_fmadd_ps(ls,lp,ls)); rap=_mm256_xor_ps(r,_mm256_and_ps(_mm256_cmp_ps(pz,_mm256_setzero_ps(),_CMP_GT_OQ),sg)); }
static inline __attribute__((always_inline)) void kin4f(__m256d x,__m256d y,__m256d z,__m256d w,__m256d&r,__m256d&f,__m256d&ik){ const __m256d az=_mm256_andnot_pd(_mm256_set1_pd(-0.0),z); auto f4=[](__m256d v){return _mm256_castps128_ps256(_mm256_cvtpd_ps(v));}; __m256 a,b,c; rap_phi8f(f4(x),f4(y),f4(_mm256_add_pd(w,az)),f4(_mm256_sub_pd(w,az)),f4(z),a,b,c); r=_mm256_cvtps_pd(_mm256_castps256_ps128(a));f=_mm256_cvtps_pd(_mm256_castps256_ps128(b));ik=_mm256_cvtps_pd(_mm256_castps256_ps128(c)); }
#else
#define FP32MODE 0
#endif
// One event: input copy and results
struct Event{ int n=0,nmerge=0,njets=0; bool fallback=false; Buf<double> P,kY,kF,kK,kN; Buf<int> kNN,pos,born,label,jet_id; Buf<Merge> hist; Buf<double> purged; };
constexpr int MAXROW=1000;

class Batch8{ public:
  Event ev[8]; fakt5::Clusterer slow;            // slow: used for events with exotic scales or too many particles
  // p[l]: n[l] x (px,py,pz,E). Results in ev[l]: hist (recombinations in order), P, label, jet_id, njets
  void run(const double*const*p,const int*n,int lanes,double R){ R2=R*R; invR2=1/R2; L=lanes; m_max=0; act=0;
    for(int l=0;l<lanes;l++){ load(l,p[l],n[l]); if(ev[l].fallback){ FBST(fallback++); m[l]=0; redo_slow(l,p[l],R); } m_max=std::max(m_max,m[l]); }
    for(int l=lanes;l<8;l++){ m[l]=0; }
    rows(); init(); loop(); for(int l=0;l<lanes;l++) if(!ev[l].fallback) finish(ev[l]); }
private:
  static constexpr double S=4294967296.0/kTwoPi;  // units: 2^-32 turn
  static constexpr int KM=~1023;
  double R2,invR2; int L,m_max,act; int m[8]; float ymaxl; double unit2=S*S;
  Buf<float> Y,K,N,D; Buf<int> F,I;               // [row][lane]
  alignas(32) float cfer[8]; alignas(32) int nextrow[8]; double nextD[8]; bool live[8]; double Tmax[8];
  float dkey(double kd,int r)const{ float f=float(kd); int b; memcpy(&b,&f,4); b=(b&KM)|r; memcpy(&f,&b,4); return f; }   // d_i with embedded row
  float nbound(double d,int l)const{ return float(d*unit2)*(1+1.0f/4096)+cfer[l]; }

  void load(int l,const double*p4,int n){ Event&e=ev[l]; e.n=n;e.nmerge=e.njets=0;e.fallback=false; m[l]=n; size_t c=2*size_t(n)+8; e.P.need(4*c);e.kY.need(c);e.kF.need(c);e.kK.need(c);e.kN.need(c);e.kNN.need(c);e.pos.need(c);e.born.need(c);e.label.need(c);e.jet_id.need(n+4);e.hist.need(2*c); e.purged.need(1);
    __m256d lo=_mm256_set1_pd(INF),hi=_mm256_set1_pd(-INF),yl=lo,yh=hi; alignas(32) double tail[16]; const __m256d one=_mm256_set1_pd(1);
    for(int i=0;i<n;i+=4){ const double*s=p4+4*i; if(i+4>n){ for(int j=0;j<4;j++)for(int t=0;t<4;t++)tail[4*j+t]=p4[4*std::min(i+j,n-1)+t]; s=tail; }
      __m256d a=_mm256_loadu_pd(s),b=_mm256_loadu_pd(s+4),q=_mm256_loadu_pd(s+8),d=_mm256_loadu_pd(s+12); _mm256_store_pd(e.P+4*i,a);_mm256_store_pd(e.P+4*i+4,b);_mm256_store_pd(e.P+4*i+8,q);_mm256_store_pd(e.P+4*i+12,d);
      __m256d t0=_mm256_unpacklo_pd(a,b),t1=_mm256_unpackhi_pd(a,b),t2=_mm256_unpacklo_pd(q,d),t3=_mm256_unpackhi_pd(q,d);
      __m256d x=_mm256_permute2f128_pd(t0,t2,0x20),y=_mm256_permute2f128_pd(t1,t3,0x20),z=_mm256_permute2f128_pd(t0,t2,0x31),w=_mm256_permute2f128_pd(t1,t3,0x31);
      __m256d k=_mm256_fmadd_pd(x,x,_mm256_mul_pd(y,y)),r,f,ik;
#if FP32MODE
      kin4f(x,y,z,w,r,f,ik);
#else
      rap_phi4(x,y,z,w,k,r,f); ik=_mm256_div_pd(one,k);
#endif
      lo=_mm256_min_pd(lo,k);hi=_mm256_max_pd(hi,k); yl=_mm256_min_pd(yl,r);yh=_mm256_max_pd(yh,r);
      _mm256_store_pd(e.kY+i,r);_mm256_store_pd(e.kF+i,f);_mm256_store_pd(e.kK+i,ik); }
    alignas(32) double a[4],b[4],c1[4],d1[4]; _mm256_store_pd(a,lo);_mm256_store_pd(b,hi);_mm256_store_pd(c1,yl);_mm256_store_pd(d1,yh); double kmin=INF,kmax=0,ym=0,ya=INF,yb=-INF; for(int i=0;i<4;i++){ya=std::min(ya,c1[i]);yb=std::max(yb,d1[i]);kmin=std::min(kmin,a[i]);kmax=std::max(kmax,b[i]);ym=std::max(ym,std::max(std::fabs(c1[i]),std::fabs(d1[i])));}
    // ranges for which FP32 keys neither over- nor underflow; anything else goes to the tiled engine
    if(!(kmin>1e-16&&kmax<1e16&&ym<100)||n>MAXROW||R2>2.4){ e.fallback=true; return; }
    ylo[l]=ya; bscale[l]=(NB-1e-6)/std::max(yb-ya,1e-3); double eps=0x1p-23*(ym+1.0)+4e-9; cfer[l]=float(4*eps*eps*4200*unit2); }     // |sqrt(d32)-sqrt(d)|<eps
  void redo_slow(int l,const double*p4,double R){ slow.run(p4,ev[l].n,R); Event&e=ev[l]; int t=e.n+slow.nmerge; e.nmerge=slow.nmerge;e.njets=slow.njets; memcpy(e.P.p,slow.P.p,32*size_t(t)); e.label.need(t+8);memcpy(e.label.p,slow.label.p,4*size_t(t)); memcpy(e.jet_id.p,slow.jet_id.p,4*size_t(e.njets)); int q=0; for(int i=0;i<slow.nhist();i++) if(slow.hist[i].b>=0) e.hist[q++]=slow.hist[i]; }

  void blank(int l,int r){ const int x=8*r+l; Y[x]=INFF;K[x]=0;N[x]=0;D[x]=INFF;F[x]=0;I[x]=-1; }
  // rows start out roughly sorted in rapidity (counting sort, NB bins), so that init() only needs a window
  static constexpr int NB=64; int st[8][NB+2]; double ylo[8],bscale[8]; Buf<int> bin_;
  void rows(){ size_t c=8*size_t(m_max+4); Y.need(c);K.need(c);N.need(c);D.need(c);F.need(c);I.need(c);
    for(int l=0;l<8;l++){ Event&e=ev[l]; const double*ky=e.kY,*kf=e.kF,*kk=e.kK; int*ps=e.pos; if(!m[l])cfer[l]=0;
      int*c0=st[l]; memset(c0,0,sizeof st[l]); const int n=m[l]; bin_.need(n+8); int*bn=bin_; const double y0=ylo[l],bs=bscale[l]; for(int i=0;i<n;i++){ const int b=int((ky[i]-y0)*bs); bn[i]=b; c0[b+1]++; } for(int b=0;b<=NB;b++)c0[b+1]+=c0[b];
      for(int i=0;i<n;i++){ const int r=c0[bn[i]]++; const int x=8*r+l; Y[x]=float(ky[i]*S);F[x]=int((unsigned)(long long)(kf[i]*S));K[x]=float(kk[i]);I[x]=i;ps[i]=r; } // now st[l][b] = end of bin b
       for(int r=m[l];r<m_max+4;r++)blank(l,r); } }

  double dist(const Event&e,int j,double y,double f)const{ double df=std::fabs(e.kF[j]-f),dy=e.kY[j]-y; df=std::min(df,kTwoPi-df); return df*df+dy*dy; }
  struct Near{double d;int id;};

  // all-pairs start: nearest not-harder neighbour of every row
  void init(){ const __m256i ro=_mm256_set1_epi32(KM); const __m256 R2f=_mm256_add_ps(_mm256_set1_ps(float(R2*unit2)*(1+1.0f/4096)),_mm256_load_ps(cfer)); const __m256 f1=_mm256_set1_ps(1+1.0f/4096),cf=_mm256_load_ps(cfer);
    alignas(32) int ix[8]; int wa=0,wb=m_max; const double RR=std::sqrt(R2)*(1+1e-9)+1e-9; for(int i=0;i<m_max;i++){
      if((i&7)==0){ wa=m_max;wb=0; for(int l=0;l<8;l++) if(i<m[l]){ const double*ky=ev[l].kY; const double w=RR*bscale[l]; const int b0=int((ky[I[8*i+l]]-ylo[l])*bscale[l]),b1=int((ky[I[8*(std::min(i+7,m[l]-1))+l]]-ylo[l])*bscale[l]); const int lo=int(std::floor(b0-w))-1,hi=std::min(int(b1+1+w),NB); wa=std::min(wa,lo<0?0:st[l][lo]); wb=std::max(wb,st[l][hi]); } } const __m256 y=_mm256_load_ps(Y+8*i),k=_mm256_load_ps(K+8*i); const __m256i f=_mm256_load_si256((__m256i*)(F+8*i)); __m256 best=R2f,sec=R2f; __m256i ri=_mm256_set1_epi32(wa); const __m256i one=_mm256_set1_epi32(1);
      auto span=[&](int a,int b)__attribute__((always_inline)){ for(int r=a;r<b;r++){ __m256 dy=_mm256_sub_ps(_mm256_load_ps(Y+8*r),y),df=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((__m256i*)(F+8*r)),f)); __m256 d=_mm256_fmadd_ps(df,df,_mm256_mul_ps(dy,dy));
          d=_mm256_or_ps(d,_mm256_cmp_ps(_mm256_load_ps(K+8*r),k,_CMP_LT_OQ)); d=_mm256_or_ps(_mm256_and_ps(d,_mm256_castsi256_ps(ro)),_mm256_castsi256_ps(ri)); ri=_mm256_add_epi32(ri,one);
          sec=_mm256_min_ps(_mm256_max_ps(best,d),sec); best=_mm256_min_ps(d,best); } };
      span(wa,i); ri=_mm256_add_epi32(ri,one); span(i+1,wb);
      const int none=_mm256_movemask_ps(_mm256_cmp_ps(best,R2f,_CMP_GE_OQ)), amb=_mm256_movemask_ps(_mm256_cmp_ps(sec,_mm256_fmadd_ps(best,f1,cf),_CMP_LE_OQ))&(FP32MODE?0:255); _mm256_store_si256((__m256i*)ix,_mm256_andnot_si256(ro,_mm256_castps_si256(best)));
      for(int l=0;l<8;l++) if(i<m[l]){ Event&e=ev[l]; const int id=I[8*i+l]; const double y=e.kY[id],f=e.kF[id],k=e.kK[id]; Near q{R2,-1}; if(!(none>>l&1)){ if(amb>>l&1) q=exactq<false>(l,y,f,k,id,-1,0,0); else { q.id=I[8*ix[l]+l]; q.d=dist(e,q.id,y,f); if(!(e.kK[q.id]>=k))q=exactq<false>(l,y,f,k,id,-1,0,0); else if(!(q.d<R2))q={R2,-1}; } }
          store_nn(e,l,i,id,q); } } 
    for(int l=0;l<8;l++){ Tmax[l]=0; live[l]=m[l]>0; if(live[l]) exactmin(l); } }
  void store_nn(Event&e,int l,int r,int id,Near q){ const int x=8*r+l; e.kN[id]=q.d;e.kNN[id]=q.id; if(q.id<0)e.born[id]=e.nmerge; N[x]=nbound(q.d,l); D[x]=q.id<0?INFF:dkey(e.kK[id]*q.d,r); }

  // --- exact FP64 scalar versions, one lane ---------------------------------------------------------
  // has the beam step of neighbour-less jet j been overtaken? now = d of the current recombination
  bool expired(const Event&e,int l,int j)const{ if(e.kNN[j]>=0)return false; const double dj=e.kK[j]*R2; if(!(Tmax[l]>dj))return false; for(int s=e.born[j];s<e.nmerge;s++) if(e.hist[s].dij*R2>dj*(1+1e-15)) return true; return false; }
  template<bool ANN> __attribute__((noinline)) Near exactq(int l,double y,double f,double k,int self,int newid,int,int){ Event&e=ev[l]; Near q{R2,-1};
    for(int r=0;r<m[l];r++){ int j=I[8*r+l]; if(j<0||j==self)continue; double d=dist(e,j,y,f); if(!(d<R2))continue; const bool soft=e.kK[j]>=k, ann=ANN&&e.kK[j]<=k&&d<e.kN[j]; if(!((soft&&d<q.d)||ann))continue;
      if(expired(e,l,j)){ FBST(expired++); retire(l,r); r--; continue; }
      if(soft&&d<q.d)q={d,j}; if(ann){ FBST(ann++); store_nn(e,l,r,j,{d,newid}); } } return q; }
  // take jet in row r out of the event (its beam step lies in the past); last row fills the gap
  void retire(int l,int r){ ev[l].pos[I[8*r+l]]=-2; fill(l,r); }
  void fill(int l,int r){ const int z=--m[l]; if(z!=r){ const int a=8*r+l,b=8*z+l; Y[a]=Y[b];F[a]=F[b];K[a]=K[b];N[a]=N[b]; int q; memcpy(&q,D+b,4); if(D[b]<INFF){ q=(q&KM)|r; memcpy(D+a,&q,4); } else D[a]=INFF; const int j=I[b]; I[a]=j; if(j>=0)ev[l].pos[j]=r; } blank(l,z); }
  __attribute__((noinline)) void exactmin(int l){ Event&e=ev[l]; double b=INF; int br=-1; for(int r=0;r<m[l];r++){ int j=I[8*r+l]; if(j<0||e.kNN[j]<0)continue; double d=e.kK[j]*e.kN[j]; if(d<b||(d==b&&br>=0&&j<I[8*br+l])){b=d;br=r;} } nextrow[l]=br; nextD[l]=b; if(br<0)live[l]=false; }

  void loop(){ alignas(32) double px[4][8],yy[8],ff[8],kk[8]; alignas(32) float qy[8],qk[8]; alignas(32) int qf[8]; int mode[8],qid[8],qrow[8]; const __m256i ro=_mm256_set1_epi32(KM); const __m256 cf=_mm256_load_ps(cfer),f1=_mm256_set1_ps(1+1.0f/4096); const __m256 R2f=_mm256_fmadd_ps(_mm256_set1_ps(float(R2*unit2)),f1,cf);
    for(;;){ int any=0; m_max=0; FBST(steps++);
      // --- A: per lane, decide what to do with the smallest d_i
      for(int l=0;l<8;l++){ mode[l]=0; if(!live[l]){ px[0][l]=px[1][l]=1;px[2][l]=0;px[3][l]=2; continue; } any=1; FBST(queries++); Event&e=ev[l]; const int r=nextrow[l],id=I[8*r+l],j=e.kNN[id]; const int rj=e.pos[j];
        if(rj<0){ FBST(research++); mode[l]=1; qid[l]=id;qrow[l]=r; px[0][l]=px[1][l]=1;px[2][l]=0;px[3][l]=2; Y[8*r+l]=INFF; D[8*r+l]=INFF; }
        else { const double d=nextD[l]; if(d>Tmax[l])Tmax[l]=d; const int nid=e.n+e.nmerge; e.hist[e.nmerge++]={id,j,d*invR2}; const __m256d p=_mm256_add_pd(_mm256_load_pd(e.P+4*id),_mm256_load_pd(e.P+4*j)); _mm256_store_pd(e.P+4*nid,p); const double*q=e.P+4*nid; px[0][l]=q[0];px[1][l]=q[1];px[2][l]=q[2];px[3][l]=q[3];
          mode[l]=2; e.pos[id]=e.pos[j]=-1; qid[l]=nid; int keep=r; if(rj!=m[l]-1&&r==m[l]-1) keep=rj; const int gone=keep==r?rj:r; { const int x=8*keep+l; Y[x]=INFF;D[x]=INFF;I[x]=-1; } fill(l,gone); qrow[l]=keep; }
        m_max=std::max(m_max,m[l]); }
      if(!any)break;
      // --- B: kinematics
#if FP32MODE
      { auto two=[](__m256d a,__m256d b){return _mm256_set_m128(_mm256_cvtpd_ps(b),_mm256_cvtpd_ps(a));}; const __m256d sg=_mm256_set1_pd(-0.0),z0=_mm256_load_pd(px[2]),z1=_mm256_load_pd(px[2]+4),w0=_mm256_load_pd(px[3]),w1=_mm256_load_pd(px[3]+4),a0=_mm256_andnot_pd(sg,z0),a1=_mm256_andnot_pd(sg,z1); __m256 r,f,k; rap_phi8f(two(_mm256_load_pd(px[0]),_mm256_load_pd(px[0]+4)),two(_mm256_load_pd(px[1]),_mm256_load_pd(px[1]+4)),two(_mm256_add_pd(w0,a0),_mm256_add_pd(w1,a1)),two(_mm256_sub_pd(w0,a0),_mm256_sub_pd(w1,a1)),two(z0,z1),r,f,k);
        auto st=[](double*d,__m256 v){_mm256_store_pd(d,_mm256_cvtps_pd(_mm256_castps256_ps128(v)));_mm256_store_pd(d+4,_mm256_cvtps_pd(_mm256_extractf128_ps(v,1)));}; st(yy,r);st(ff,f);st(kk,k); }
#else
      for(int h=0;h<8;h+=4){ __m256d x=_mm256_load_pd(px[0]+h),y=_mm256_load_pd(px[1]+h),z=_mm256_load_pd(px[2]+h),w=_mm256_load_pd(px[3]+h),r,f; const __m256d k=_mm256_fmadd_pd(x,x,_mm256_mul_pd(y,y)); rap_phi4(x,y,z,w,k,r,f); _mm256_store_pd(yy+h,r);_mm256_store_pd(ff+h,f);_mm256_store_pd(kk+h,_mm256_div_pd(_mm256_set1_pd(1),k)); }
#endif
      for(int l=0;l<8;l++){ if(mode[l]==1){ const Event&e=ev[l]; yy[l]=e.kY[qid[l]];ff[l]=e.kF[qid[l]];kk[l]=e.kK[qid[l]]; } qy[l]=float(yy[l]*S); qf[l]=int((unsigned)(long long)(ff[l]*S)); qk[l]=mode[l]?float(kk[l]):0; }
      // --- C: one pass over all rows: nearest not-harder neighbour of the query, announcements, next minimum
      __m256 best=R2f,sec=R2f,up=_mm256_setzero_ps(),Db=_mm256_set1_ps(INFF),Ds=Db; { const __m256 y=_mm256_load_ps(qy),k=_mm256_load_ps(qk); const __m256i f=_mm256_load_si256((__m256i*)qf),one=_mm256_set1_epi32(1); __m256i ri=_mm256_setzero_si256(); const float*pY=Y,*pK=K,*pN=N,*pD=D; const int*pF=F;
        for(size_t r=0,R_=8*size_t(m_max);r<R_;r+=8){ const __m256 dy=_mm256_sub_ps(_mm256_load_ps(pY+r),y),df=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((__m256i*)(pF+r)),f)); const __m256 d=_mm256_fmadd_ps(df,df,_mm256_mul_ps(dy,dy)),kr=_mm256_load_ps(pK+r);
          up=_mm256_or_ps(up,_mm256_and_ps(_mm256_cmp_ps(d,_mm256_load_ps(pN+r),_CMP_LT_OQ),_mm256_cmp_ps(kr,k,_CMP_LE_OQ)));
          const __m256 e=_mm256_or_ps(_mm256_and_ps(_mm256_or_ps(d,_mm256_cmp_ps(kr,k,_CMP_LT_OQ)),_mm256_castsi256_ps(ro)),_mm256_castsi256_ps(ri)); ri=_mm256_add_epi32(ri,one);
          sec=_mm256_min_ps(_mm256_max_ps(best,e),sec); best=_mm256_min_ps(e,best);
          const __m256 D_=_mm256_load_ps(pD+r); Ds=_mm256_min_ps(_mm256_max_ps(Db,D_),Ds); Db=_mm256_min_ps(D_,Db); } }
      const int none=_mm256_movemask_ps(_mm256_cmp_ps(best,R2f,_CMP_GE_OQ)),amb=_mm256_movemask_ps(_mm256_cmp_ps(sec,_mm256_fmadd_ps(best,f1,cf),_CMP_LE_OQ))&(FP32MODE?0:255),ann=_mm256_movemask_ps(up), dn=_mm256_movemask_ps(_mm256_cmp_ps(Db,_mm256_set1_ps(INFF),_CMP_GE_OQ)),da=_mm256_movemask_ps(_mm256_cmp_ps(Ds,_mm256_mul_ps(Db,f1),_CMP_LE_OQ))&(FP32MODE?0:~dn);
      alignas(32) int ix[8],dx[8]; _mm256_store_si256((__m256i*)ix,_mm256_andnot_si256(ro,_mm256_castps_si256(best))); _mm256_store_si256((__m256i*)dx,_mm256_andnot_si256(ro,_mm256_castps_si256(Db)));
      // --- D: per lane, exact FP64 decisions
      for(int l=0;l<8;l++) if(mode[l]){ Event&e=ev[l]; const int id=qid[l]; int r=qrow[l]; const double y=yy[l],f=ff[l],k=kk[l]; Near q{R2,-1}; bool dirty=false; const int a=mode[l]==2&&(ann>>l&1);
        if(__builtin_expect(a||(!(none>>l&1)&&(amb>>l&1)),0)){ FBST(ambigNN++); dirty=true; if(mode[l]==2){ I[8*r+l]=-1; q=exactq<true>(l,y,f,k,-1,id,0,0); } else q=exactq<false>(l,y,f,k,id,id,0,0); }
        else if(!(none>>l&1)){ const int j=I[8*ix[l]+l]; const double d=dist(e,j,y,f); if(__builtin_expect(!(e.kK[j]>=k)||expired(e,l,j),0)){ dirty=true; if(mode[l]==2) q=exactq<true>(l,y,f,k,-1,id,0,0); else q=exactq<false>(l,y,f,k,id,id,0,0); } else if(d<R2)q={d,j}; }
        if(__builtin_expect(dirty,0)){ // rows may have moved: the reserved row is the one without jet
          if(mode[l]==1) r=e.pos[id]; else { r=0; while(r<m[l]&&I[8*r+l]>=0)r++; } }
        const int x=8*r+l; e.kY[id]=y;e.kF[id]=f;e.kK[id]=k;e.pos[id]=r; Y[x]=float(y*S);F[x]=qf[l];K[x]=qk[l];I[x]=id; store_nn(e,l,r,id,q);
        if(__builtin_expect(dirty||(da>>l&1),0)){ FBST(ambigD++); exactmin(l); continue; }
        const double dn_=q.id<0?INF:k*q.d; double dr=INF; int rr=-1; if(!(dn>>l&1)){ rr=dx[l]; const int j=I[8*rr+l]; dr=e.kK[j]*e.kN[j]; }
        if(dn_<dr){ nextrow[l]=r; nextD[l]=dn_; } else { nextrow[l]=rr; nextD[l]=dr; if(rr<0)live[l]=false; } } } }

  static void finish(Event&e){ const int t=e.n+e.nmerge; int*lab=e.label; memset(lab,-1,4*size_t(t)); int nj=0; for(int s=e.nmerge-1,id=t-1;s>=0;s--,id--){ int q=lab[id]; if(q<0){ q=nj; e.jet_id[nj++]=id; } lab[id]=q; lab[e.hist[s].a]=q; lab[e.hist[s].b]=q; } for(int i=0;i<e.n;i++) if(lab[i]<0){ lab[i]=nj; e.jet_id[nj++]=i; } e.njets=nj; }
public:
  // FastJet-style sequence including beam steps, in FastJet's order (only needed for validation / exclusive jets)
  static void full_history(const Event&e,double R,std::vector<Merge>&out){ out.clear(); const double R2=R*R; std::vector<int> made(e.n+e.nmerge,0); for(int s=0;s<e.nmerge;s++)made[e.n+s]=s+1;
    std::vector<std::pair<double,int>> pend; std::vector<std::vector<int>> at(e.nmerge+1); for(int j=0;j<e.njets;j++) at[made[e.jet_id[j]]].push_back(e.jet_id[j]);
    auto cmp=[](const std::pair<double,int>&a,const std::pair<double,int>&b){return a>b;}; auto kt=[&](int id){const double*p=e.P.p+4*id;double k=p[0]*p[0]+p[1]*p[1];return (k>1e-300?1/k:1e300)*R2;};
    for(int s=0;s<=e.nmerge;s++){ for(int id:at[s]){pend.push_back({kt(id),id});std::push_heap(pend.begin(),pend.end(),cmp);} double lim=s<e.nmerge?e.hist[s].dij*R2:INF; while(!pend.empty()&&(s==e.nmerge||pend[0].first<lim)){ out.push_back({pend[0].second,-1,pend[0].first/R2}); std::pop_heap(pend.begin(),pend.end(),cmp); pend.pop_back(); } if(s<e.nmerge)out.push_back(e.hist[s]); } }
};
}
