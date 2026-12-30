#pragma once
// fastakt batch engine 2: 8 events in lock-step, one per AVX2 lane. Exact FP64 decisions, certified FP32 arithmetic.
//
//  * No FP64 kinematics in the hot loop. Every jet has an FP32 rapidity, fixed-point azimuth (2^-32 turn) and 1/pt^2 whose
//    errors are bounded (ERR, EPSK; measured with margin in batch_error.cc). Neighbour distances are kept as LOWER
//    bounds. A decision is taken in FP32 only if the budget proves that FP64 would decide the same; otherwise the lane
//    is redone with FP64 kinematics. Momenta are FP64 sums, so the output is bit-identical.
//  * Kernel keys carry the row number in their 10 low mantissa bits; best and second best are tracked.
//  * A pair is owned by the harder jet (by either one if 1/pt^2 agree within EPSK; its value is min(k_i,k_j) d^2 anyway).
//  * Lazy beam steps, see fastakt_batch.hh.
#include "fastakt5.hh"
#include <vector>
namespace faktc {
using fakt5::Buf; using fakt5::Merge; using fakt5::INF; using fakt5::INFF; using namespace fakt;
#ifdef FAKT_STATS
struct BStats{ long steps=0,queries=0,research=0,slowq=0,ann=0,exactmin=0,expired=0,fallback=0,initslow=0; }; extern BStats bst;
#define FC(x) (bst.x)
#else
#define FC(x) ((void)0)
#endif
#define AI static inline __attribute__((always_inline))
constexpr float ETA=1.f/16384, EPSK=2e-6f, ERR=4e-6f, YMAX=20.f; constexpr int KM=1023, MAXROW=1000;
constexpr double S=4294967296.0/kTwoPi, S2=S*S;                          // distances are in (2^-32 turn)^2
constexpr float CC=float(double(ERR)*ERR*(16384+2)*S2), AL=1+4*ETA+3.f*1024/8388608.f+8e-6f, AN=AL*(1+2*ETA);
struct Event{ int n=0,nmerge=0,njets=0; bool fallback=false; Buf<double> P; Buf<int> label,jet_id; Buf<uint32_t> pair; };   // pair[s] = id_a | id_b<<16
AI __m256 c8(float v){return _mm256_set1_ps(v);}
// 8 jets: x, y, A=E+|pz|, B=E-|pz|, pos=mask pz>0
AI void kin32(__m256 x,__m256 y,__m256 A,__m256 B,__m256 pos,__m256&rap,__m256i&phi,__m256&ik){ const __m256 sg=c8(-0.f),one=c8(1),zero=_mm256_setzero_ps(); const __m256 kt2=_mm256_fmadd_ps(x,x,_mm256_mul_ps(y,y)); ik=_mm256_div_ps(one,kt2);
  const __m256 ax=_mm256_andnot_ps(sg,x),ay=_mm256_andnot_ps(sg,y),mx=_mm256_max_ps(ax,ay),mn=_mm256_min_ps(ax,ay),big=_mm256_cmp_ps(mn,_mm256_mul_ps(mx,c8(0.41421356f)),_CMP_GT_OQ);
  const __m256 t=_mm256_div_ps(_mm256_sub_ps(mn,_mm256_and_ps(big,mx)),_mm256_add_ps(mx,_mm256_and_ps(big,mn))),z=_mm256_mul_ps(t,t);
  const __m256 p=_mm256_fmadd_ps(z,_mm256_fmadd_ps(z,_mm256_fmadd_ps(z,c8(8.05374449538e-2f),c8(-1.38776856032e-1f)),c8(1.99777106478e-1f)),c8(-3.33329491539e-1f)); __m256 at=_mm256_fmadd_ps(_mm256_mul_ps(t,z),p,t);
  // octant: q -> 2-q, 4-q, 8-q under the three reflections, each flips the sign of the angle
  const __m256i s1=_mm256_castps_si256(_mm256_cmp_ps(ay,ax,_CMP_GT_OQ)),s2=_mm256_castps_si256(_mm256_cmp_ps(x,zero,_CMP_LT_OQ)),s3=_mm256_castps_si256(_mm256_cmp_ps(y,zero,_CMP_LT_OQ));
  auto refl=[](__m256i q,__m256i m,int w)__attribute__((always_inline)){ return _mm256_add_epi32(_mm256_sub_epi32(_mm256_xor_si256(q,m),m),_mm256_and_si256(m,_mm256_set1_epi32(w))); };
  __m256i q=_mm256_srli_epi32(_mm256_castps_si256(big),31); q=refl(refl(refl(q,s1,2),s2,4),s3,8); at=_mm256_xor_ps(at,_mm256_and_ps(sg,_mm256_castsi256_ps(_mm256_xor_si256(_mm256_xor_si256(s1,s2),s3))));
  phi=_mm256_add_epi32(_mm256_slli_epi32(q,29),_mm256_cvtps_epi32(_mm256_mul_ps(at,c8(float(S)))));
  const __m256 g=_mm256_max_ps(kt2,_mm256_mul_ps(A,B)),h=_mm256_mul_ps(A,A); const __m256i ki=_mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(_mm256_castps_si256(g),_mm256_castps_si256(h)),_mm256_set1_epi32(1<<22)),23); const __m256 hm=_mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(h),_mm256_slli_epi32(ki,23)));
  const __m256 ls=_mm256_div_ps(_mm256_sub_ps(g,hm),_mm256_add_ps(g,hm)),zz=_mm256_mul_ps(ls,ls); const __m256 lp=_mm256_mul_ps(zz,_mm256_fmadd_ps(zz,_mm256_fmadd_ps(zz,c8(0.14285714f),c8(0.2f)),c8(0.33333333f))), r=_mm256_fmadd_ps(ls,lp,ls);
  const __m256 v=_mm256_fmadd_ps(_mm256_cvtepi32_ps(ki),c8(float(0.34657359027997264*S)),_mm256_mul_ps(r,c8(float(S)))); rap=_mm256_xor_ps(v,_mm256_and_ps(pos,sg)); }
// (px,py,pz,E) in FP64 -> (px,py,E+pz,E-pz) in FP32
AI __m128 lc(__m256d p){ const __m256d a=_mm256_permute4x64_pd(p,0xF4),b=_mm256_blend_pd(_mm256_setzero_pd(),_mm256_permute4x64_pd(p,0xAA),0xC); return _mm256_cvtpd_ps(_mm256_addsub_pd(a,_mm256_xor_pd(b,_mm256_set1_pd(-0.0)))); }
AI void kin8(const __m128*q,__m256&rap,__m256i&phi,__m256&ik){ auto two=[](__m128 a,__m128 b)__attribute__((always_inline)){return _mm256_insertf128_ps(_mm256_castps128_ps256(a),b,1);}; const __m256 a=two(q[0],q[4]),b=two(q[1],q[5]),c=two(q[2],q[6]),d=two(q[3],q[7]);
  const __m256 t0=_mm256_unpacklo_ps(a,b),t1=_mm256_unpackhi_ps(a,b),t2=_mm256_unpacklo_ps(c,d),t3=_mm256_unpackhi_ps(c,d); const __m256 x=_mm256_shuffle_ps(t0,t2,0x44),y=_mm256_shuffle_ps(t0,t2,0xEE),u=_mm256_shuffle_ps(t1,t3,0x44),w=_mm256_shuffle_ps(t1,t3,0xEE);
  kin32(x,y,_mm256_max_ps(u,w),_mm256_min_ps(u,w),_mm256_cmp_ps(u,w,_CMP_GT_OQ),rap,phi,ik); }

class Batch8{ public:
  Event ev[8]; fakt5::Clusterer slow;
  void run(const double*const*p,const int*n,int lanes,double R){ R2=R*R; R2u=float(R2*S2); const bool wide=R2>2.4; m_max=0; for(int l=0;l<8;l++){ Event&e=ev[l]; const int k=l<lanes?n[l]:0; work[l]=0; e.n=k;e.nmerge=e.njets=0; e.fallback=k>MAXROW||wide; m[l]=e.fallback?0:k; m_max=std::max(m_max,m[l]); if(k&&!e.fallback){ const size_t c=2*size_t(k)+8; e.P.need(4*c);e.label.need(c);e.jet_id.need(k+8);e.pair.need(k+8); } }
    if(m_max){
      // At small N a full scan costs less than sorting eight lanes into
      // rapidity bins. Keep the input order, so row == particle ID at init.
      if(m_max<=64){ load<true>(p); init<true>(); }
      else { load<false>(p); init<false>(); }
      loop();
    }
    for(int l=0;l<lanes;l++){ if(ev[l].fallback){ FC(fallback++); redo_slow(l,p[l],R); } else finish(ev[l]); } }
private:
  // An event with very many near-ties (e.g. collinear showers down to 1e-9) needs FP64 all the time. Exact work is counted,
  // and an event that has used more than its budget is handed to the single-event engine, which does not have this weakness.
  int work[8]; bool over(int l)const{ return work[l]>16+ev[l].n; } void give_up(int l){ ev[l].fallback=true; live[l]=false; amb_[l]=false; m[l]=0; }
  double R2; float R2u; int m_max; int m[8]; 
  // A row is one 256-byte block with 8 fields x 8 lanes; element x=64*r+l. Everything else is [particle or id][lane].
  template<class T,int O> struct Field{ T*p; T&operator[](size_t i)const{return p[i];} T*operator+(size_t i)const{return p+i;} };
  Buf<float> rows_; Field<float,0> Y; Field<int,1> F; Field<float,2> K; Field<float,3> N; Field<float,4> D; Field<int,5> I; Field<int,6> NN; Buf<float> tY,tK; Buf<int> tF,tB,pos,born;
  void rows(size_t n){ rows_.need(64*n); float*b=rows_; Y.p=b;F.p=(int*)(b+8);K.p=b+16;N.p=b+24;D.p=b+32;I.p=(int*)(b+40);NN.p=(int*)(b+48); }
  alignas(32) int best_[8]; alignas(32) float Tm[8],Td[8]; bool live[8],amb_[8];
  static constexpr int NB=64; int st[8][NB+2]; alignas(32) float ylo[8],bs[8];

  template<bool flat> void load(const double*const*p){
    const size_t c=8*size_t(m_max+2),c2=2*c;
    rows(m_max+2);
    if(!flat){ tY.need(c);tK.need(c);tF.need(c);tB.need(c); }
    pos.need(c2);born.need(c2);
    alignas(32) static const double DUM[4]={1,0,0,1}; __m256 lo=c8(INFF),hi=c8(-INFF),bad=_mm256_setzero_ps(); __m128 q[8]; const __m256i mv=_mm256_loadu_si256((__m256i*)m); const int mm=std::min({m[0],m[1],m[2],m[3],m[4],m[5],m[6],m[7]});
    for(int i=0;i<m_max;i++){ __m256 y,k; __m256i f; if(i<mm){ for(int l=0;l<8;l++){ const __m256d v=_mm256_loadu_pd(p[l]+4*i); _mm256_store_pd(ev[l].P+4*i,v); q[l]=lc(v); } } else for(int l=0;l<8;l++){ __m256d v; if(i<m[l]){ v=_mm256_loadu_pd(p[l]+4*i); _mm256_store_pd(ev[l].P+4*i,v); } else v=_mm256_load_pd(DUM); q[l]=lc(v); }
      kin8(q,y,f,k);
      if(flat){
        const __m256i row=_mm256_set1_epi32(i);
        _mm256_store_ps(Y+64*i,y); _mm256_store_ps(K+64*i,k);
        _mm256_store_si256((__m256i*)(F+64*i),f);
        _mm256_store_si256((__m256i*)(I+64*i),row);
        _mm256_store_si256((__m256i*)(pos+8*i),row);
      } else {
        _mm256_store_ps(tY+8*i,y); _mm256_store_ps(tK+8*i,k);
        _mm256_store_si256((__m256i*)(tF+8*i),f);
      }
      const __m256 in=_mm256_castsi256_ps(_mm256_cmpgt_epi32(mv,_mm256_set1_epi32(i)));
      const __m256 ok=_mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(k,c8(1e-14f),_CMP_GT_OQ),_mm256_cmp_ps(k,c8(1e14f),_CMP_LT_OQ)),_mm256_cmp_ps(_mm256_andnot_ps(c8(-0.f),y),c8(float(YMAX*S)),_CMP_LT_OQ)); bad=_mm256_or_ps(bad,_mm256_andnot_ps(ok,in));
      lo=_mm256_min_ps(_mm256_blendv_ps(c8(INFF),y,in),lo); hi=_mm256_max_ps(_mm256_blendv_ps(c8(-INFF),y,in),hi); }
    const int bm=_mm256_movemask_ps(bad); if(bm){ m_max=0; for(int l=0;l<8;l++){ if(bm>>l&1){ev[l].fallback=true;m[l]=0;} m_max=std::max(m_max,m[l]); } }
    if(flat){
      for(int l=0;l<8;l++) for(int r=m[l];r<m_max+2;r++) blank(64*r+l);
      return;
    }
    const __m256 sc=_mm256_div_ps(c8(NB-0.01f),_mm256_max_ps(_mm256_sub_ps(hi,lo),c8(float(1e-3*S)))); _mm256_store_ps(ylo,lo);_mm256_store_ps(bs,sc);
    memset(st,0,sizeof st); for(int i=0;i<m_max;i++) _mm256_store_si256((__m256i*)(tB+8*i),_mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(tY+8*i),lo),sc)));
    for(int l=0;l<8;l++){ int*c0=st[l]; const int n=m[l]; const int*tb=tB+l,*tf=tF+l; const float*ty=tY+l,*tk=tK+l; for(int i=0;i<n;i++)c0[tb[8*i]+1]++; for(int b=0;b<=NB;b++)c0[b+1]+=c0[b];
      float*y=Y+l,*k=K+l; int*f=F+l,*id=I+l,*ps=pos+l; for(int i=0;i<n;i++){ const int r=c0[tb[8*i]]++,x=64*r; y[x]=ty[8*i];f[x]=tf[8*i];k[x]=tk[8*i];id[x]=i;ps[8*i]=r; } for(int r=n;r<m_max+2;r++)blank(64*r+l); } }   // st[l][b] is now the end of bin b
  void blank(int x){ Y[x]=0;F[x]=0;K[x]=0;N[x]=-1;D[x]=INFF;I[x]=-1;NN[x]=-1; }

  void redo_slow(int l,const double*p4,double R){ slow.run(p4,ev[l].n,R); Event&e=ev[l]; const int t=e.n+slow.nmerge; e.nmerge=slow.nmerge;e.njets=slow.njets; const size_t c=2*size_t(e.n)+8; e.P.need(4*c);e.label.need(c);e.jet_id.need(e.n+8);e.pair.need(e.n+8); memcpy(e.P.p,slow.P.p,32*size_t(t)); memcpy(e.label.p,slow.label.p,4*size_t(t)); memcpy(e.jet_id.p,slow.jet_id.p,4*size_t(e.njets));
    wide_pairs.clear(); if(t>65535){ e.pair[0]=0; for(int i=0;i<slow.nhist();i++) if(slow.hist[i].b>=0) wide_pairs.push_back({slow.hist[i].a,slow.hist[i].b}); return; } int q=0; for(int i=0;i<slow.nhist();i++) if(slow.hist[i].b>=0) e.pair[q++]=unsigned(slow.hist[i].a)|unsigned(slow.hist[i].b)<<16; }
public: std::vector<std::pair<int,int>> wide_pairs; private:

  // certified decision about the nearest neighbour: key best (row in the low bits) and second best -> new neighbour bound
  template<bool flat> void init(){ const __m256i ro=_mm256_set1_epi32(KM),one=_mm256_set1_epi32(1); const __m256 cc3=c8(3*CC),al=c8(AL),r2=c8(R2u),none=_mm256_or_ps(_mm256_andnot_ps(_mm256_castsi256_ps(ro),c8(R2u*(1+4*ETA)+2*CC)),_mm256_castsi256_ps(ro)); const __m256i lane=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
    const double w0=std::sqrt(R2)*(1+1e-5)*S; int wa=0,wb=m_max; std::vector<int>&todo=todo_; todo.clear(); for(int l=0;l<8;l++){Tm[l]=0;live[l]=m[l]>0;}
    for(int i=0;i<m_max;i++){
      if(!flat && (i&7)==0){ wa=m_max;wb=0; for(int l=0;l<8;l++) if(i<m[l]){ const float w=float(w0*bs[l])+1e-3f; const int b0=tB[8*I[64*i+l]+l],b1=tB[8*I[64*std::min(i+7,m[l]-1)+l]+l]; const int lo=int(std::floor(b0-w))-1,hi=std::min(int(b1+1+w),NB); wa=std::min(wa,lo<0?0:st[l][lo]); wb=std::max(wb,st[l][hi]); } }
      const __m256 y=_mm256_load_ps(Y+64*i),k=_mm256_load_ps(K+64*i),kn=_mm256_mul_ps(k,c8(1-EPSK)); const __m256i f=_mm256_load_si256((__m256i*)(F+64*i)); __m256 best=none,sec=none; __m256i ri=_mm256_set1_epi32(wa);
      auto span=[&](int a,int b)__attribute__((always_inline)){ for(int r=a;r<b;r++){ const __m256 dy=_mm256_sub_ps(_mm256_load_ps(Y+64*r),y),df=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((__m256i*)(F+64*r)),f)); __m256 d=_mm256_fmadd_ps(df,df,_mm256_mul_ps(dy,dy));
          d=_mm256_or_ps(d,_mm256_cmp_ps(_mm256_load_ps(K+64*r),kn,_CMP_LT_OQ)); d=_mm256_or_ps(_mm256_andnot_ps(_mm256_castsi256_ps(ro),d),_mm256_castsi256_ps(ri)); ri=_mm256_add_epi32(ri,one); sec=_mm256_min_ps(_mm256_max_ps(best,d),sec); best=_mm256_min_ps(d,best); } };
      span(wa,i); ri=_mm256_add_epi32(ri,one); span(i+1,wb);
      const __m256 in=_mm256_cmp_ps(k,_mm256_setzero_ps(),_CMP_GT_OQ),no=_mm256_or_ps(_mm256_cmp_ps(best,none,_CMP_GE_OQ),_mm256_andnot_ps(in,_mm256_castsi256_ps(_mm256_set1_epi32(-1)))),g=_mm256_andnot_ps(_mm256_castsi256_ps(ro),best),T=_mm256_fmadd_ps(g,al,cc3),am=_mm256_andnot_ps(no,_mm256_or_ps(_mm256_cmp_ps(sec,T,_CMP_LE_OQ),_mm256_cmp_ps(T,r2,_CMP_GE_OQ)));
      const __m256i nr=_mm256_and_si256(_mm256_castps_si256(best),ro),idx=_mm256_add_epi32(_mm256_slli_epi32(nr,6),lane);
      const __m256i id=flat ? _mm256_or_si256(nr,_mm256_castps_si256(no))
                            : _mm256_mask_i32gather_epi32(_mm256_set1_epi32(-1),I.p,idx,_mm256_castps_si256(_mm256_xor_ps(no,_mm256_castsi256_ps(_mm256_set1_epi32(-1)))),4);
      _mm256_store_si256((__m256i*)(NN+64*i),id);
      _mm256_store_ps(N+64*i,_mm256_blendv_ps(c8(-1),_mm256_blendv_ps(_mm256_fmadd_ps(g,c8(AN),c8(5*CC)),c8(R2u*AN+5*CC),no),in)); const __m256 L=_mm256_max_ps(_mm256_fmsub_ps(g,c8(1-ETA),c8(CC)),_mm256_setzero_ps());
      _mm256_store_ps(D+64*i,_mm256_blendv_ps(_mm256_or_ps(_mm256_andnot_ps(_mm256_castsi256_ps(ro),_mm256_mul_ps(k,L)),_mm256_castsi256_ps(_mm256_set1_epi32(i))),c8(INFF),no));
      int a=_mm256_movemask_ps(am); while(a){ const int l=__builtin_ctz(a); a&=a-1; if(i<m[l]) todo.push_back(64*i+l); } }
    memset(born.p,0,32*size_t(m_max));
    for(int x:todo){ FC(initslow++); const int l=x&7; if(over(l))continue; const int id=I[x]; setnone(x); D[x]=INFF; slowq(l,id,false); }
    // Use the Round 2 per-lane minimum for small, sparse binned
    // events and the Round 3 SIMD reduction for larger or wider jets.
    if (!flat && m_max <= 128 && R2 <= 0.25) {
      for (int l=0; l<8; ++l) {
        amb_[l]=false;
        Td[l]=0;
        if (over(l)) give_up(l);
        if (live[l]) minpass(l);
        Tm[l]=Td[l];
      }
      return;
    }
    // Reduce all lanes together after the exact repairs. Blank rows have
    // D == INFF, so shorter events need no per-row masking.
    __m256 b=c8(INFF), s=c8(INFF);
    for(int r=0;r<m_max;r++){
      const __m256 d=_mm256_load_ps(D+64*r);
      s=_mm256_min_ps(_mm256_max_ps(b,d),s);
      b=_mm256_min_ps(b,d);
    }
    _mm256_store_si256((__m256i*)best_,_mm256_castps_si256(b));
    alignas(32) float second[8]; _mm256_store_ps(second,s);
    int valid = _mm256_movemask_ps(_mm256_cmp_ps(b,c8(INFF),_CMP_LT_OQ));
    for(int l=0;l<8;l++){
      live[l]=(valid>>l)&1;
      if(over(l))give_up(l);
      float first; memcpy(&first,best_+l,4);
      Tm[l]=Td[l]=live[l]?dthr(first,l):0;
      amb_[l]=live[l] && second[l]<=Td[l];
    } }
  std::vector<int> todo_;

  // ---- exact FP64 parts, one lane ------------------------------------------------------------------
  struct Kin{double y,f,k;}; Kin kin(int l,int id)const{ Kin o; const __m256d p=_mm256_load_pd(ev[l].P.p+4*size_t(id)); fakt5::FastKinematics()(p,o.y,o.f,o.k); return o; }
  static double dist(const Kin&a,const Kin&b){ double df=std::fabs(a.f-b.f),dy=a.y-b.y; df=std::min(df,kTwoPi-df); return df*df+dy*dy; }
  static float lower(double d){ return std::max(float(d*S2)*(1-ETA)-CC,0.f); } static float upper(double d){ return float(d*S2)*(1+2*ETA)+2*CC; }
  float key(float v,int r)const{ int b; memcpy(&b,&v,4); b=(b&~KM)|r; memcpy(&v,&b,4); return v; }
  void setnone(int x){ N[x]=R2u*AN+5*CC; D[x]=INFF; NN[x]=-1; }
  void setnn(int l,int x,double d,int j){ N[x]=upper(d); D[x]=key(K[x]*lower(d),x>>6); NN[x]=j; (void)l; }
  void minpass(int l){ float b=INFF,s=INFF; for(int r=0;r<m[l];r++){ const float v=D[64*r+l]; s=std::min(s,std::max(b,v)); b=std::min(b,v); } memcpy(best_+l,&b,4); if(!(b<INFF)){live[l]=false;amb_[l]=false;Td[l]=0;return;} Td[l]=dthr(b,l); amb_[l]=s<=Td[l]; }
  float dthr(float b,int l)const{ int r; memcpy(&r,&b,4); r&=KM; return key(b,0)*AL+K[64*r+l]*(3*CC); }
  __attribute__((noinline)) int exactmin(int l){ FC(exactmin++); work[l]+=1+m[l]/32; float b; memcpy(&b,best_+l,4); const float T=dthr(b,l); double best=INF; int bid=1<<30,br=0; for(int r=0;r<m[l];r++){ const int x=64*r+l; if(!(D[x]<=T))continue; work[l]++; const int i=I[x]; const Kin a=kin(l,i),e=kin(l,NN[x]); const double d=std::min(a.k,e.k)*dist(a,e); if(d<best||(d==best&&i<bid)){best=d;bid=i;br=r;} } return br; }
  // has the beam step of the neighbour-less jet at x been overtaken by an earlier recombination?
  bool expired(int l,int x)const{ if(NN[x]>=0)return false; const float dj=K[x]*R2u; if(Tm[l]<dj*(1-2*EPSK))return false; const Event&e=ev[l]; const int id=I[x]; double Dj=-1; for(int s=born[8*id+l];s<e.nmerge;s++){ { if(Dj<0)Dj=kin(l,id).k*R2; const Kin a=kin(l,e.pair[s]&0xffff),b=kin(l,e.pair[s]>>16); if(std::min(a.k,b.k)*dist(a,b)>Dj*(1+1e-15))return true; } } return false; }
  void fill(int l,int r){ const int z=--m[l],a=64*r+l,b=64*z+l; if(z!=r){ Y[a]=Y[b];F[a]=F[b];K[a]=K[b];N[a]=N[b];D[a]=D[b]<INFF?key(D[b],r):INFF;NN[a]=NN[b];const int i=I[b];I[a]=i;pos[8*i+l]=r; } blank(b); }
  // neighbour search for jet qid, whose row is in place and has no neighbour. Handles announcements and overtaken beam steps
  __attribute__((noinline)) void slowq(int l,int qid,bool announce){ FC(slowq++); const Kin Q=kin(l,qid); for(;;){ work[l]+=1+m[l]/32; const int qr=pos[8*qid+l],qx=64*qr+l; const float qy=Y[qx],kn=K[qx]*(1-EPSK); const int qf=F[qx]; auto d32=[&](int x){ const float dy=Y[x]-qy,df=float(int(unsigned(F[x])-unsigned(qf))); return std::fma(df,df,dy*dy); };
      float b=INFF; for(int r=0;r<m[l];r++){ const int x=64*r+l; if(r!=qr&&K[x]>=kn)b=std::min(b,d32(x)); } const float T=std::min(b*AL+3*CC,R2u*AL+3*CC); double best=INF; int bid=-1; bool again=false;
      for(int r=0;r<m[l];r++){ const int x=64*r+l; if(r==qr)continue; const float d3=d32(x); bool nn=K[x]>=kn&&d3<=T,an=announce&&K[x]<kn&&d3<N[x]; if(!nn&&!an)continue; work[l]++; const int i=I[x]; const Kin a=kin(l,i); const double d=dist(a,Q); nn=nn&&d<R2; if(an)an=d<(NN[x]<0?R2:dist(a,kin(l,NN[x]))); if(!nn&&!an)continue;
        if(expired(l,x)){ FC(expired++); pos[8*i+l]=-1; fill(l,r); again=true; break; }
        if(an){ FC(ann++); setnn(l,x,d,qid); } if(nn){ const double v=std::min(a.k,Q.k)*d; if(v<best||(v==best&&i<bid)){best=v;bid=i;} } }
      if(again)continue; if(bid>=0)setnn(l,qx,dist(kin(l,bid),Q),bid); return; } }

  // ---- main loop -----------------------------------------------------------------------------------
  void loop(){ const __m256i ro=_mm256_set1_epi32(KM),one=_mm256_set1_epi32(1),lane=_mm256_setr_epi32(0,1,2,3,4,5,6,7); const __m256 rof=_mm256_castsi256_ps(ro),cc3=c8(3*CC),al=c8(AL),r2=c8(R2u),none=_mm256_or_ps(_mm256_andnot_ps(rof,c8(R2u*(1+4*ETA)+2*CC)),rof),inf=c8(INFF); const __m128 idle=_mm_setr_ps(1,0,1,1); 
    __m128 q[8]; for(auto&x:q)x=idle; alignas(32) int qr[8]={},qid[8]={}; alignas(32) int mg[8]={}; const int scr=m_max+1; alignas(32) int o1[8],o2[8],o3[8],o4[8],o5[8]; alignas(32) float kt[8]; for(int l=0;l<8;l++)qr[l]=scr;
    for(;;){ /*A*/ int any=0; m_max=0; FC(steps++);
      for(int l=0;l<8;l++){ if(__builtin_expect(live[l]&&over(l),0))give_up(l); if(!live[l]){ q[l]=idle; mg[l]=0; qr[l]=scr; continue; } any=1; FC(queries++); Event&e=ev[l]; int r=best_[l]&KM; if(__builtin_expect(amb_[l],0))r=exactmin(l);
        const int x=64*r+l,id=I[x],j=NN[x],rj=pos[8*j+l]; double*P=e.P; const __m256d a=_mm256_load_pd(P+4*id);
        if(__builtin_expect(rj<0,0)){ FC(research++); mg[l]=0; qid[l]=id; qr[l]=r; q[l]=lc(a); K[x]=0;N[x]=-1;D[x]=INFF; }
        else { const int s=e.nmerge++,nid=e.n+s; const __m256d p=_mm256_add_pd(a,_mm256_load_pd(P+4*j)); _mm256_store_pd(P+4*nid,p); q[l]=lc(p); e.pair[s]=unsigned(id)|unsigned(j)<<16; pos[8*id+l]=pos[8*j+l]=-1; mg[l]=-1; qid[l]=nid;
          const int z=--m[l]; const bool last=r==z; const int keep=last?rj:r,gone=last?z:rj; qr[l]=keep; const int g=64*gone+l,b=64*z+l,h=64*keep+l; 
          const float dz=D[b]; int i=I[b]; Y[g]=Y[b];F[g]=F[b];K[g]=K[b];N[g]=N[b];NN[g]=NN[b];I[g]=i; int kb; memcpy(&kb,&dz,4); kb=dz<INFF?(kb&~KM)|gone:kb; memcpy(D+g,&kb,4); if(gone!=z)pos[8*i+l]=gone; K[b]=0;N[b]=-1;D[b]=INFF; K[h]=0;N[h]=-1;D[h]=INFF; }
        m_max=std::max(m_max,m[l]); }
      if(!any)break;
      /*B*/ __m256 y,k; __m256i f; kin8(q,y,f,k); const __m256 mm=_mm256_load_ps((float*)mg),kn=_mm256_mul_ps(k,c8(1-EPSK));
      __m256 best=none,sec=none,up=_mm256_setzero_ps(),Db=inf,Ds=inf; { __m256i ri=_mm256_setzero_si256(); const float*p=rows_;
        for(const float*pe=p+64*size_t(m_max);p<pe;p+=64){ const __m256 dy=_mm256_sub_ps(_mm256_load_ps(p),y),df=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((__m256i*)(p+8)),f)); const __m256 d=_mm256_fmadd_ps(df,df,_mm256_mul_ps(dy,dy)),hard=_mm256_cmp_ps(_mm256_load_ps(p+16),kn,_CMP_LT_OQ);
          up=_mm256_or_ps(up,_mm256_and_ps(hard,_mm256_cmp_ps(d,_mm256_load_ps(p+24),_CMP_LT_OQ)));
          const __m256 e=_mm256_or_ps(_mm256_andnot_ps(rof,_mm256_or_ps(d,hard)),_mm256_castsi256_ps(ri)); ri=_mm256_add_epi32(ri,one); sec=_mm256_min_ps(_mm256_max_ps(best,e),sec); best=_mm256_min_ps(e,best);
          const __m256 D_=_mm256_load_ps(p+32); Ds=_mm256_min_ps(_mm256_max_ps(Db,D_),Ds); Db=_mm256_min_ps(D_,Db); } }
      /*D*/ const __m256 no=_mm256_cmp_ps(best,none,_CMP_GE_OQ),g=_mm256_andnot_ps(rof,best),T=_mm256_fmadd_ps(g,al,cc3); const __m256i nr=_mm256_and_si256(_mm256_castps_si256(best),ro),yes=_mm256_castps_si256(_mm256_cmp_ps(best,none,_CMP_LT_OQ));
      const __m256i idx=_mm256_add_epi32(_mm256_slli_epi32(nr,6),lane),nid=_mm256_mask_i32gather_epi32(_mm256_set1_epi32(-1),I.p,idx,yes,4); const __m256 kw=_mm256_mask_i32gather_ps(inf,K.p,idx,_mm256_castsi256_ps(yes),4);
      __m256 sl=_mm256_or_ps(_mm256_or_ps(_mm256_cmp_ps(sec,T,_CMP_LE_OQ),_mm256_cmp_ps(T,r2,_CMP_GE_OQ)),_mm256_cmp_ps(_mm256_load_ps(Tm),_mm256_mul_ps(kw,c8(R2u*(1-2*EPSK))),_CMP_GE_OQ)); sl=_mm256_or_ps(_mm256_andnot_ps(no,sl),_mm256_and_ps(up,mm)); int slow=_mm256_movemask_ps(sl);
      const __m256 L=_mm256_max_ps(_mm256_fmsub_ps(g,c8(1-ETA),c8(CC)),_mm256_setzero_ps()),nN=_mm256_blendv_ps(_mm256_fmadd_ps(g,c8(AN),c8(5*CC)),c8(R2u*AN+5*CC),no),nD=_mm256_blendv_ps(_mm256_or_ps(_mm256_andnot_ps(rof,_mm256_mul_ps(k,L)),_mm256_castsi256_ps(_mm256_load_si256((__m256i*)qr))),inf,no);
      _mm256_store_ps((float*)o1,y);_mm256_store_si256((__m256i*)o2,f);_mm256_store_ps((float*)o3,nN);_mm256_store_ps((float*)o4,nD);_mm256_store_si256((__m256i*)o5,nid);_mm256_store_ps(kt,k);
      for(int l=0;l<8;l++){ const int x=64*qr[l]+l,i=qid[l]; ((int*)Y.p)[x]=o1[l];F[x]=o2[l];((int*)N.p)[x]=o3[l];((int*)D.p)[x]=o4[l];NN[x]=o5[l];K[x]=kt[l];I[x]=i;pos[8*i+l]=qr[l]; born[8*i+l]=ev[l].nmerge; }
      for(int l=0;l<8;l++) if(!live[l]){ blank(64*scr+l); }
      Ds=_mm256_min_ps(_mm256_max_ps(Db,nD),Ds);Db=_mm256_min_ps(nD,Db); const __m256i dr=_mm256_add_epi32(_mm256_slli_epi32(_mm256_and_si256(_mm256_castps_si256(Db),ro),6),lane); const __m256 fin=_mm256_cmp_ps(Db,inf,_CMP_LT_OQ),kd=_mm256_mask_i32gather_ps(_mm256_setzero_ps(),K.p,dr,fin,4),TD=_mm256_fmadd_ps(_mm256_andnot_ps(rof,Db),al,_mm256_mul_ps(kd,cc3)); const int amb=_mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(Ds,TD,_CMP_LE_OQ),fin)),fm=_mm256_movemask_ps(fin);
      _mm256_store_ps((float*)best_,Db); _mm256_store_ps(Td,TD); for(int l=0;l<8;l++){ amb_[l]=amb>>l&1; live[l]=live[l]&&((fm|slow)>>l&1); }
      while(__builtin_expect(slow,0)){ const int l=__builtin_ctz(slow); slow&=slow-1; if(!live[l])continue; setnone(64*qr[l]+l); slowq(l,qid[l],mg[l]!=0); minpass(l); }
      _mm256_store_ps(Tm,_mm256_max_ps(_mm256_load_ps(Tm),_mm256_load_ps(Td))); /*E*/ } }

  static void finish(Event&e){ const int t=e.n+e.nmerge; int*lab=e.label; memset(lab,-1,4*size_t(t)); int nj=0; for(int s=e.nmerge-1,id=t-1;s>=0;s--,id--){ int q=lab[id]; if(q<0){ q=nj; e.jet_id[nj++]=id; } lab[id]=q; const uint32_t h=e.pair[s]; lab[h&0xffff]=q; lab[h>>16]=q; } for(int i=0;i<e.n;i++) if(lab[i]<0){ lab[i]=nj; e.jet_id[nj++]=i; } e.njets=nj; }
public:
  // the recombinations with their d_ij (FP64), and FastJet's complete sequence including beam steps
  void history(int l,double R,std::vector<Merge>&out)const{ const Event&e=ev[l]; const double r2=R*R,i2=1/r2; std::vector<Merge> h(e.nmerge); std::vector<Kin> k(e.n+e.nmerge); for(size_t i=0;i<k.size();i++)k[i]=kin(l,i); for(int s=0;s<e.nmerge;s++){ int a=e.pair[s]&0xffff,b=e.pair[s]>>16; if(e.fallback&&!wide_pairs.empty()){a=wide_pairs[s].first;b=wide_pairs[s].second;} h[s]={a,b,std::min(k[a].k,k[b].k)*dist(k[a],k[b])*i2}; }
    out.clear(); std::vector<int> made(e.n+e.nmerge,0); for(int s=0;s<e.nmerge;s++)made[e.n+s]=s+1; std::vector<std::pair<double,int>> pend; std::vector<std::vector<int>> at(e.nmerge+1); for(int j=0;j<e.njets;j++) at[made[e.jet_id[j]]].push_back(e.jet_id[j]); auto cmp=[](const std::pair<double,int>&a,const std::pair<double,int>&b){return a>b;}; 
    for(int s=0;s<=e.nmerge;s++){ for(int id:at[s]){pend.push_back({k[id].k*r2,id});std::push_heap(pend.begin(),pend.end(),cmp);} const double lim=s<e.nmerge?h[s].dij*r2:INF; while(!pend.empty()&&(s==e.nmerge||pend[0].first<lim)){ out.push_back({pend[0].second,-1,pend[0].first/r2}); std::pop_heap(pend.begin(),pend.end(),cmp); pend.pop_back(); } if(s<e.nmerge)out.push_back(h[s]); } }
};
#undef AI
}
