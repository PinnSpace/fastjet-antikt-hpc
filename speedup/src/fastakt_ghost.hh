#pragma once
#include "fastakt5.hh"

namespace fakt {

// Raw jets only. The plugin needs the full history, including ghost merges.
// FastJet's default area grid has one very soft particle per cell appended
// after the physical event. Verify that geometry before using it as an index.
class GhostGrid {
  using Clusterer = fakt5::Clusterer;
  template<class T> using Buf = fakt5::Buf<T>;
  Buf<double> y, phi, score, maxima, residual;
  Buf<int> owner, birth, death, remaining;
  int cols, rows, base;
  double dy, df;

  bool grid(const double *p, int n) {
    // Infer the grid dimensions for |y| < 5 from its approximately square
    // cells, then check every cell. Nonstandard layouts can always fall back.
    const int guess=int(std::sqrt(n*kTwoPi/10)+0.5);
    cols=0;
    for(int w=guess-1; w<=guess+1; ++w)
      if(w>0 && n%w==0 && n/w%2==0 &&
         int(kTwoPi/(10.0*w/n)+0.5)==w) { cols=w; break; }
    if(!cols) return false;
    rows=n/cols;
    dy=10.0/rows; df=kTwoPi/cols;
    y.need(n+4); phi.need(n+4);
    for(int i=0;i<n;i+=4){
      const double *s=p+4*i;
      __m256d a=_mm256_loadu_pd(s),b=_mm256_loadu_pd(s+4);
      __m256d c=_mm256_loadu_pd(s+(i+2<n?8:0)),d=_mm256_loadu_pd(s+(i+3<n?12:4));
      __m256d t0=_mm256_unpacklo_pd(a,b),t1=_mm256_unpackhi_pd(a,b);
      __m256d t2=_mm256_unpacklo_pd(c,d),t3=_mm256_unpackhi_pd(c,d);
      __m256d x=_mm256_permute2f128_pd(t0,t2,0x20),v=_mm256_permute2f128_pd(t1,t3,0x20);
      __m256d z=_mm256_permute2f128_pd(t0,t2,0x31),e=_mm256_permute2f128_pd(t1,t3,0x31);
      __m256d k=_mm256_fmadd_pd(x,x,_mm256_mul_pd(v,v)),r,f;
      const auto ok=_mm256_and_pd(_mm256_cmp_pd(k,_mm256_set1_pd(1e-210),_CMP_GT_OQ),
                                  _mm256_cmp_pd(k,_mm256_set1_pd(1e-190),_CMP_LT_OQ));
      const auto small=_mm256_and_pd(_mm256_cmp_pd(e,_mm256_set1_pd(1e-85),_CMP_LT_OQ),
                                     _mm256_cmp_pd(e,_mm256_andnot_pd(_mm256_set1_pd(-0.),z),_CMP_GT_OQ));
      if(_mm256_movemask_pd(_mm256_and_pd(ok,small))!=15) return false;
      rap_phi4(x,v,z,e,k,r,f);
      _mm256_store_pd(y+i,r); _mm256_store_pd(phi+i,f);
    }
    // The guard band ensures even adjacent ghosts have a pair distance
    // far above all accepted physical merge and beam distances.
    const double gap=1e-11;
    for(int a=0,i=0;a<rows;++a){
      double lo=a*dy-5, hi=lo+dy;
      for(int b=0;b<cols;++b,++i)
        if(!(y[i]>lo+gap && y[i]<hi-gap && phi[i]>b*df+gap && phi[i]<(b+1)*df-gap)) return false;
    }
    return true;
  }

  // Physical distances can decrease. Query the largest physical step in
  // [first,last), never a global prefix maximum from before a jet existed.
  double maximum(int first,int last) const {
    double v=0;
    for(int l=first+base,r=last+base;l<r;l/=2,r/=2){
      if(l&1) v=std::max(v,maxima[l++]);
      if(r&1) v=std::max(v,maxima[--r]);
    }
    return v;
  }

  bool assign(const Clusterer &c, int ng, double R) {
    const int n=c.n;
    birth.need(2*n); death.need(2*n);
    owner.need(ng); score.need(ng);
    std::fill_n(owner.p,ng,-1);
    std::fill_n(birth.p,n,0);
    base=1; while(base<n) base*=2;
    maxima.need(2*base);
    std::fill_n(maxima.p+base,base,0.);
    int total=n;
    for(int t=0;t<n;++t){
      auto h=c.hist[t];
      if(!(h.dij>=0 && h.dij<1e30)) return false;
      maxima[base+t]=h.dij;
      death[h.a]=t+1;
      if(h.b>=0){ death[h.b]=t+1; birth[total++]=t+1; }
    }
    for(int i=base-1;i>0;--i) maxima[i]=std::max(maxima[2*i],maxima[2*i+1]);

    // Process jets in birth order. A ghost already absorbed before this
    // birth cannot switch. Otherwise the smaller pair distance wins.
    const double inv=1/(R*R);
    for(int id=0;id<total;++id){
      const double *p=c.P.p+4*id;
      // Each ghost component is below 1e-85. At this magnitude adding
      // it rounds back to the physical component, including after merges.
      for(int a=0;a<4;++a)
        if(!(std::abs(p[a])>1e-50 && std::abs(p[a])<1e50)) return false;
      double cy,cf,k;
      fakt5::FastKinematics()(_mm256_load_pd(p),cy,cf,k);
      if(!(std::abs(cy)<20 && cf>=0 && cf<kTwoPi && k>0 && k<1e30)) return false;
      const int start=birth[id];
      const double end=maximum(start,death[id]);
      // d_ij = k * deltaR^2 / R^2 for these much softer particles.
      // Include a margin at the edge of the search and decline ambiguous
      // comparisons instead of deciding a near tie with approximate angles.
      const double radius=std::min(R,R*std::sqrt(end/k))+1e-9;
      const int ymin=std::max(0,int((cy-radius+5)/dy));
      const int ymax=std::min(rows-1,int((cy+radius+5)/dy));
      const int left=int(std::floor((cf-radius)/df)),right=int((cf+radius)/df);
      for(int a=ymin;a<=ymax;++a){
        for(int b=left;b<=right;++b){
          const int j=a*cols+(b<0?b+cols:b>=cols?b-cols:b);
          const double u=std::abs(phi[j]-cf),v=std::min(u,kTwoPi-u),w=y[j]-cy;
          const double d2=v*v+w*w, value=k*d2*inv;
          const double eps=1e-11*k*(std::sqrt(d2)+1e-10)*inv;
          if(value>end+eps) continue;
          if(!(value<end-eps && d2<R*R-1e-11 && d2>1e-12)) return false;
          const int old=owner[j];
          if(old>=0){
            if(value>score[j]*(1+1e-8)) continue;
            const double prior=maximum(birth[old],start);
            if(prior>score[j]*(1+1e-8)) continue;
            if(!(prior<score[j]*(1-1e-8) && value<score[j]*(1-1e-8))) return false;
          }
          owner[j]=id;
          score[j]=value;
        }
      }
    }
    return true;
  }

public:
  Buf<int> label, ids;
  Buf<double> jets;
  int njets;
  bool run(Clusterer &c,const double *p,int n,double R) {
    if(!(R>=0.1 && R<=1.2) || n<1024 || n>1000000 || !(p[4*n-1]<1e-85)) return false;
    int m=n;
    while(m>0 && p[4*m-1]<1e-85) --m;
    const int ng=n-m;
    // Sparse events leave too many pure ghost jets. Very busy events
    // produce too many overlapping physical search windows.
    const double occupancy=m*R*R;
    if(ng<3000 || m>ng || occupancy<20 || occupancy>400 || !grid(p+4*m,ng)) return false;
    for(int i=0;i<m;++i){
      const double *q=p+4*i;
      if(!(q[3]>std::abs(q[2]) && q[3]<1e50 &&
           std::abs(q[0])<1e50 && std::abs(q[1])<1e50)) return false;
    }
    c.run(p,m,R);
    if(!assign(c,ng,R)) return false;
    label.need(n); ids.need(n); jets.need(4*n); residual.need(4*ng); remaining.need(ng);
    njets=c.njets;
    for(int j=0;j<njets;++j) memcpy(jets+4*j,c.P.p+4*c.jet_id[j],32);
    std::copy_n(c.label.p,m,label.p);
    int left=0;
    for(int j=0;j<ng;++j){
      if(owner[j]>=0) label[m+j]=c.label[owner[j]];
      else {remaining[left]=m+j; memcpy(residual+4*left,p+4*(m+j),32); ++left;}
    }
    if(left){
      c.run(residual.p,left,R);
      for(int j=0;j<left;++j) label[remaining[j]]=njets+c.label[j];
      for(int j=0;j<c.njets;++j) memcpy(jets+4*(njets+j),c.P.p+4*c.jet_id[j],32);
      njets+=c.njets;
    }
    for(int j=0;j<njets;++j) ids[j]=n+j;
    return true;
  }
};
} // namespace fakt
