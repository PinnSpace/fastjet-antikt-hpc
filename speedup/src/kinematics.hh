#pragma once
// Vectorised (AVX2+FMA) pt^2, rapidity and azimuth with FastJet's conventions
// (PseudoJet::_set_rap_phi). One 4-wide division serves both atan2 and log.
#include <immintrin.h>
#include <cmath>
#include <cfloat>
namespace fakt {
constexpr double kPi=3.141592653589793238462643383279502884197, kTwoPi=6.283185307179586476925286766559005768394;
// Exact scalar fallback, line by line what FastJet does.
inline void rap_phi_scalar(double px,double py,double pz,double E,double kt2,double&rap,double&phi){
  phi = kt2==0.0 ? 0.0 : std::atan2(py,px); if(phi<0)phi+=kTwoPi; if(phi>=kTwoPi)phi-=kTwoPi;
  if(E==std::fabs(pz)&&kt2==0){ double m=1e5+std::fabs(pz); rap = pz>=0?m:-m; }
  else { double m2=(E+pz)*(E-pz)-kt2, em=m2>0?m2:0.0, ep=E+std::fabs(pz); rap=0.5*std::log((kt2+em)/(ep*ep)); if(pz>0)rap=-rap; } }
namespace detail {
using V=__m256d;
static inline V c(double x){return _mm256_set1_pd(x);}
static inline V fma(V a,V b,V d){return _mm256_fmadd_pd(a,b,d);}
// atan(t), |t|<=tan(pi/8) : fdlibm coefficients, Estrin evaluation
static inline V atan_core(V t){ V z=_mm256_mul_pd(t,t), z2=_mm256_mul_pd(z,z), z4=_mm256_mul_pd(z2,z2);
  V a=fma(z,c(-1.99999999998764832476e-01),c(3.33333333333329318027e-01)), b=fma(z,c(-1.11111104054623557880e-01),c(1.42857142725034663711e-01));
  V d=fma(z,c(-7.69187620504482999495e-02),c(9.09088713343650656196e-02)), e=fma(z,c(-5.83357013379057348645e-02),c(6.66107313738753120669e-02));
  V f=fma(z,c(-3.65315727442169155270e-02),c(4.97687799461593236017e-02)); f=fma(z2,c(1.62858201153657823623e-02),f);
  V lo=fma(z2,b,a), mid=fma(z2,e,d); V p=fma(z4,fma(z4,f,mid),lo);
  return _mm256_fnmadd_pd(_mm256_mul_pd(t,z),p,t); }
}
// Four (px,py,pz,E) -> kt2,rap,phi. Lanes with exotic kinematics are redone with the scalar code.
static inline __attribute__((always_inline)) void rap_phi4(__m256d px,__m256d py,__m256d pz,__m256d E,__m256d kt2,__m256d&rap,__m256d&phi){
  using namespace detail; const V sgn=c(-0.0), one=c(1.0);
  // --- atan2: t = (mn - s*mx)/(mx + s*mn), s=1 if mn/mx > tan(pi/8)
  V ax=_mm256_andnot_pd(sgn,px), ay=_mm256_andnot_pd(sgn,py), mx=_mm256_max_pd(ax,ay), mn=_mm256_min_pd(ax,ay);
  V big=_mm256_cmp_pd(mn,_mm256_mul_pd(mx,c(0.41421356237309503)),_CMP_GT_OQ);
  V num=_mm256_sub_pd(mn,_mm256_and_pd(big,mx)), den=_mm256_add_pd(mx,_mm256_and_pd(big,mn));
  V t=_mm256_div_pd(num,den);
  V at=atan_core(t); // in [-pi/8,pi/8]
  // octant assembly: phi = base + sg*at, base a multiple of pi/4, with hi/lo parts
  V swap=_mm256_cmp_pd(ay,ax,_CMP_GT_OQ), neg=_mm256_cmp_pd(px,_mm256_setzero_pd(),_CMP_LT_OQ), nyg=_mm256_cmp_pd(py,_mm256_setzero_pd(),_CMP_LT_OQ);
  // a in first octant (0..pi/4): k0 = big ; swap: pi/2 - a ; neg: pi - a ; nyg: 2pi - a
  V k=_mm256_and_pd(big,one), s=one;
  k=_mm256_blendv_pd(k,_mm256_sub_pd(c(2),k),swap); s=_mm256_xor_pd(s,_mm256_and_pd(swap,sgn));
  k=_mm256_blendv_pd(k,_mm256_sub_pd(c(4),k),neg);  s=_mm256_xor_pd(s,_mm256_and_pd(neg,sgn));
  k=_mm256_blendv_pd(k,_mm256_sub_pd(c(8),k),nyg);  s=_mm256_xor_pd(s,_mm256_and_pd(nyg,sgn));
  V sat=_mm256_xor_pd(at,_mm256_and_pd(s,sgn));
  phi=fma(k,c(0.78539816339744830962),fma(k,c(3.061616997868383e-17),sat));
  phi=_mm256_blendv_pd(phi,_mm256_setzero_pd(),_mm256_cmp_pd(phi,c(kTwoPi),_CMP_GE_OQ));
  // --- 0.5*log(n/d)
  V apz=_mm256_andnot_pd(sgn,pz), epz=_mm256_add_pd(E,apz);
  V m2=_mm256_sub_pd(_mm256_mul_pd(_mm256_add_pd(E,pz),_mm256_sub_pd(E,pz)),kt2);
  V n=_mm256_add_pd(kt2,_mm256_max_pd(m2,_mm256_setzero_pd())), d=_mm256_mul_pd(epz,epz);
  // n/d = m*2^k with m in ~[2/3,3/2]: k from the difference of the bit patterns
  __m256i ni=_mm256_castpd_si256(n), di=_mm256_castpd_si256(d);
  __m256i kb=_mm256_srli_epi64(_mm256_add_epi64(_mm256_sub_epi64(ni,di),_mm256_set1_epi64x((1024LL<<52)+(1LL<<51))),52);
  __m256i ki=_mm256_sub_epi64(kb,_mm256_set1_epi64x(1024));
  const __m256i magic=_mm256_castpd_si256(c(6755399441055744.0));
  V kd=_mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(ki,magic)),c(6755399441055744.0));
  V nm=n, dm=_mm256_castsi256_pd(_mm256_add_epi64(di,_mm256_slli_epi64(ki,52)));
  V ls=_mm256_div_pd(_mm256_sub_pd(nm,dm),_mm256_add_pd(nm,dm)); // s=f/(2+f)
  V z=_mm256_mul_pd(ls,ls), z2=_mm256_mul_pd(z,z), z4=_mm256_mul_pd(z2,z2);
  // atanh series, minimax (fdlibm Lg1..Lg7): log(m)=2s + s*z*(Lg1+...)
  V p0=fma(z,c(3.999999999940941908e-01),c(6.666666666666735130e-01)), p1=fma(z,c(2.222219843214978396e-01),c(2.857142874366239149e-01));
  V p2=fma(z,c(1.531383769920937332e-01),c(1.818357216161805012e-01)), p3=c(1.479819860511658591e-01);
  V P=fma(z4,fma(z2,p3,p2),fma(z2,p1,p0));
  V half=fma(_mm256_mul_pd(ls,z),_mm256_mul_pd(P,c(0.5)),ls);          // 0.5*log(m)
  V r=fma(kd,c(0.34657359027997264),half);                             // + k*ln2/2
  V flip=_mm256_cmp_pd(pz,_mm256_setzero_pd(),_CMP_GT_OQ);
  rap=_mm256_xor_pd(r,_mm256_and_pd(flip,sgn));
  // --- exotic lanes (kt2 zero/denormal-ish, infinite, NaN)
  V ok=_mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(kt2,c(1e-280),_CMP_GT_OQ),_mm256_cmp_pd(n,c(1e280),_CMP_LT_OQ)),_mm256_and_pd(_mm256_cmp_pd(d,c(1e280),_CMP_LT_OQ),_mm256_cmp_pd(d,c(1e-280),_CMP_GT_OQ)));
  int bad=~_mm256_movemask_pd(ok)&15;
  if(__builtin_expect(bad,0)){ alignas(32) double a[7][4]; _mm256_store_pd(a[0],px);_mm256_store_pd(a[1],py);_mm256_store_pd(a[2],pz);_mm256_store_pd(a[3],E);_mm256_store_pd(a[4],kt2);_mm256_store_pd(a[5],rap);_mm256_store_pd(a[6],phi);
    for(int i=0;i<4;i++)if(bad>>i&1)rap_phi_scalar(a[0][i],a[1][i],a[2][i],a[3][i],a[4][i],a[5][i],a[6][i]); rap=_mm256_load_pd(a[5]);phi=_mm256_load_pd(a[6]); }
}
struct Oct{double hi,lo;unsigned long long sg;double pad;};
alignas(64) static const Oct OCT[16]={
{0x0.0p+0,0x0.0p+0,0ULL,0},
{0x1.921fb54442d18p-1,0x1.1a62633145c07p-55,0ULL,0},
{0x1.921fb54442d18p+0,0x1.1a62633145c07p-54,0x8000000000000000ULL,0},
{0x1.921fb54442d18p-1,0x1.1a62633145c07p-55,0x8000000000000000ULL,0},
{0x1.921fb54442d18p+1,0x1.1a62633145c07p-53,0x8000000000000000ULL,0},
{0x1.2d97c7f3321d2p+1,0x1.a79394c9e8a0ap-54,0x8000000000000000ULL,0},
{0x1.921fb54442d18p+0,0x1.1a62633145c07p-54,0ULL,0},
{0x1.2d97c7f3321d2p+1,0x1.a79394c9e8a0ap-54,0ULL,0},
{0x1.921fb54442d18p+2,0x1.1a62633145c07p-52,0x8000000000000000ULL,0},
{0x1.5fdbbe9bba775p+2,0x1.ee2c2d963a10cp-53,0x8000000000000000ULL,0},
{0x1.2d97c7f3321d2p+2,0x1.a79394c9e8a0ap-53,0ULL,0},
{0x1.5fdbbe9bba775p+2,0x1.ee2c2d963a10cp-53,0ULL,0},
{0x1.921fb54442d18p+1,0x1.1a62633145c07p-53,0ULL,0},
{0x1.f6a7a2955385ep+1,0x1.60fafbfd97309p-53,0ULL,0},
{0x1.2d97c7f3321d2p+2,0x1.a79394c9e8a0ap-53,0x8000000000000000ULL,0},
{0x1.f6a7a2955385ep+1,0x1.60fafbfd97309p-53,0x8000000000000000ULL,0}};
// Single jet, latency-optimised: atan2, log and 1/kt2 share one 256-bit division, the two series one Estrin tree.
static inline __attribute__((always_inline)) void rap_phi1(__m256d p,double kt2,double&rap,double&phi,double&ik){
  const __m128d sg=_mm_set1_pd(-0.0); __m128d pt=_mm256_castpd256_pd128(p), ze=_mm256_extractf128_pd(p,1);
  __m128d apt=_mm_andnot_pd(sg,pt), rpt=_mm_unpackhi_pd(apt,apt);           // |px| , |py|
  __m128d mx=_mm_max_sd(apt,rpt), mn=_mm_min_sd(apt,rpt);
  double pz=_mm_cvtsd_f64(ze), E=_mm_cvtsd_f64(_mm_unpackhi_pd(ze,ze)), epz=E+std::fabs(pz);
  double m2=(E+pz)*(E-pz)-kt2, n=kt2+(m2>0?m2:0.0), d=epz*epz;
  __m256d L=_mm256_set_m128d(_mm_setzero_pd(),_mm_unpacklo_pd(mn,rpt)), G=_mm256_set_m128d(pt,_mm_unpacklo_pd(_mm_mul_sd(mx,_mm_set_sd(0.41421356237309503)),apt));
  int o=_mm256_movemask_pd(_mm256_cmp_pd(L,G,_CMP_GT_OQ)); const Oct&T=OCT[o];
  __m128d bg=_mm_cmpgt_sd(mn,_mm_mul_sd(mx,_mm_set_sd(0.41421356237309503)));
  __m128d an=_mm_sub_sd(mn,_mm_and_pd(bg,mx)), ad=_mm_add_sd(mx,_mm_and_pd(bg,mn));
  long long ni=_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(n))), di=_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(d)));
  long long k=(ni-di+(1LL<<51))>>52; double dm=_mm_cvtsd_f64(_mm_castsi128_pd(_mm_cvtsi64_si128(di+(long long)((unsigned long long)k<<52))));
  __m256d num=_mm256_set_m128d(_mm_set_sd(1.0),_mm_unpacklo_pd(an,_mm_set_sd(n-dm))), den=_mm256_set_m128d(_mm_set_pd(1.0,kt2),_mm_unpacklo_pd(ad,_mm_set_sd(n+dm)));
  __m256d q=_mm256_div_pd(num,den); __m128d s=_mm256_castpd256_pd128(q); ik=_mm_cvtsd_f64(_mm256_extractf128_pd(q,1));
  __m128d z=_mm_mul_pd(s,s), z2=_mm_mul_pd(z,z), z4=_mm_mul_pd(z2,z2);
  #define CC(a,l) _mm_set_pd(l,a)
  __m128d a=_mm_fmadd_pd(z,CC(1.99999999998764832476e-01,3.999999999940941908e-01/2),CC(-3.33333333333329318027e-01,6.666666666666735130e-01/2));
  __m128d b=_mm_fmadd_pd(z,CC(1.11111104054623557880e-01,2.222219843214978396e-01/2),CC(-1.42857142725034663711e-01,2.857142874366239149e-01/2));
  __m128d c=_mm_fmadd_pd(z,CC(7.69187620504482999495e-02,1.531383769920937332e-01/2),CC(-9.09088713343650656196e-02,1.818357216161805012e-01/2));
  __m128d e=_mm_fmadd_pd(z,CC(5.83357013379057348645e-02,0.0),CC(-6.66107313738753120669e-02,1.479819860511658591e-01/2));
  __m128d f=_mm_fmadd_pd(z,CC(3.65315727442169155270e-02,0.0),CC(-4.97687799461593236017e-02,0.0)); f=_mm_fmadd_pd(z2,CC(-1.62858201153657823623e-02,0.0),f);
  #undef CC
  __m128d P=_mm_fmadd_pd(z4,_mm_fmadd_pd(z4,f,_mm_fmadd_pd(z2,e,c)),_mm_fmadd_pd(z2,b,a));
  __m128d r=_mm_fmadd_pd(_mm_mul_pd(s,z),P,s);
  double at=_mm_cvtsd_f64(_mm_xor_pd(r,_mm_castsi128_pd(_mm_cvtsi64_si128(T.sg)))), lg=_mm_cvtsd_f64(_mm_unpackhi_pd(r,r));
  phi=T.hi+(T.lo+at); rap=double(k)*0.34657359027997264+lg; rap=_mm_cvtsd_f64(_mm_xor_pd(_mm_set_sd(rap),_mm_and_pd(sg,_mm_cmpgt_sd(_mm_set_sd(pz),_mm_setzero_pd()))));
  if(__builtin_expect(!(kt2>1e-280&&n<1e280&&d<1e280&&d>1e-280),0)){ rap_phi_scalar(_mm256_cvtsd_f64(p),_mm_cvtsd_f64(_mm_unpackhi_pd(pt,pt)),pz,E,kt2,rap,phi); ik=kt2>1e-300?1.0/kt2:1e300; }
  if(phi>=kTwoPi)phi=0; }
}
