// Compare independent events at a fixed thread count. Validation is outside
// the timer. Compile with -DPREVIOUS='".../fastakt.hh"' for a paired CPU run.
#include "common.hh"
#include "fastakt.hh"
#include "fastjet/ClusterSequence.hh"
#include <omp.h>
#include <array>
#include <cmath>
#include <stdexcept>
#ifdef PREVIOUS
#define fakt previous
#define fakt5 previous5
#define faktc previousc
#define faktd previousd
#include PREVIOUS
#undef faktd
#undef faktc
#undef fakt5
#undef fakt
#endif
#ifdef WITH_GPU
#include "fastakt_gpu.hh"
#if defined(PREVIOUS) && defined(PREVIOUS_GPU)
#define COMPARE_GPU
#endif
#endif

using namespace fastjet;
using Particles = std::vector<PseudoJet>;
struct Reference {
  std::vector<int> label;
  std::vector<std::array<double,4>> jets;
};

// Require a bijection of jet indices, not just equal jet counts.
template<class Label, class Jet>
double check(const Reference &ref, int nj, const Label *label, Jet jet) {
  if (nj != int(ref.jets.size())) throw std::runtime_error("jet count mismatch");
  std::vector<int> map(nj,-1), inverse(nj,-1);
  double err = 0;
  for (size_t i=0; i<ref.label.size(); ++i) {
    int a=ref.label[i], b=label[i];
    if (b<0 || b>=nj || (map[a]>=0 && map[a]!=b) || (inverse[b]>=0 && inverse[b]!=a))
      throw std::runtime_error("constituent mismatch");
    if (map[a]>=0) continue;
    map[a]=b; inverse[b]=a;
    const double *p=jet(b);
    for (int j=0; j<4; ++j) {
      double d=std::abs(ref.jets[a][j]-p[j])/std::max(1e-300,ref.jets[a][3]);
      if (!(d<=2.2e-16)) throw std::runtime_error("momentum mismatch");
      err=std::max(err,d);
    }
  }
  return err;
}

template<class Engine>
long batch(Engine *engines, const Events &e, double R, const Reference *ref, double &err, int first=0) {
  long count=0;
  const int group=Engine::group(e.n,R,8);
  #pragma omp parallel for num_threads(8) schedule(dynamic,1) reduction(+:count) reduction(max:err)
  for (int start=first; start<e.nev; start+=group) {
    const double *p[8]; int n[8];
    int len=std::min(group,e.nev-start);
    for (int i=0; i<len; ++i) {p[i]=e.ev(start+i); n[i]=e.n;}
    engines[omp_get_thread_num()].run(p,n,len,R,[&](int i,const auto &r) {
      count+=r.njets;
      if (ref) err=std::max(err,check(ref[start+i],r.njets,r.label,[&](int j){return r.jet(j);}));
    });
  }
  return count;
}

int main(int argc,char **argv) {
  if (argc<3) return 2;
  const int rounds=atoi(argv[1]);
  if (rounds<1) return 2;
  omp_set_dynamic(0);
  int workers=0;
  #pragma omp parallel num_threads(8)
  {
    #pragma omp single
    workers=omp_get_num_threads();
  }
  if (workers!=8) return 3;
  ClusterSequence::set_fastjet_banner_stream(nullptr);
  fakt::Engine current[8];
#ifdef PREVIOUS
  previous::Engine old[8];
#endif
#ifdef WITH_GPU
  faktg::Gpu gpu("speedup/src");
#ifdef COMPARE_GPU
  faktg::Gpu earlier(PREVIOUS_GPU,gpu.ctx);
#endif
#endif
  puts("N R events FastJet_us CPU_us CPU_gain"
#ifdef PREVIOUS
       " previous_us incremental_gain"
#endif
#ifdef WITH_GPU
       " GPU_us GPU_gain hybrid_us hybrid_gain"
#ifdef COMPARE_GPU
       " prior_GPU_us GPU_incremental prior_hybrid_us hybrid_incremental"
#endif
#endif
       " max_relative_error");
  for (int arg=2; arg<argc; ++arg) {
    Events e;
    if (!e.load(argv[arg]) || e.nev<1 || e.n<1) return 4;
    // Give short runs enough work to amortize the OpenMP wake-up and
    // GPU launch. Rotate whole events in azimuth before preparing either
    // input format. Every implementation sees exactly the same doubles.
    const int copies=std::max(1,400/e.n);
    if (copies>1) {
      const size_t stride=e.p.size();
      e.p.resize(stride*copies);
      for (int copy=1;copy<copies;++copy) {
        const double c=std::cos(0.7*copy), s=std::sin(0.7*copy);
        for (size_t j=0;j<stride;j+=4) {
          const double *src=e.p.data()+j;
          double *dst=e.p.data()+copy*stride+j;
          dst[0]=c*src[0]-s*src[1]; dst[1]=s*src[0]+c*src[1];
          dst[2]=src[2]; dst[3]=src[3];
        }
      }
      e.nev*=copies;
    }
    std::vector<Particles> input(e.nev);
    for (int i=0;i<e.nev;++i) {
      input[i].reserve(e.n);
      for (int j=0;j<e.n;++j) {
        auto p=e.ev(i)+4*j;
        input[i].emplace_back(p[0],p[1],p[2],p[3]);
      }
    }
#ifdef WITH_GPU
    if (e.n>gpu.MAXN) return 5;
    const int cl=gpu.cls(e.n);
    gpu.get(cl);
#ifdef COMPARE_GPU
    earlier.get(cl);
#endif
    std::vector<faktg::Slot> slots;
    // The first slot also serves as the GPU share in the hybrid run.
    const int chunk=std::max(1,2*e.nev/5);
    for (int i=0;i<e.nev;i+=chunk) {
      int len=std::min(chunk,e.nev-i);
      slots.push_back(gpu.make(len,len*e.n,cl));
      auto &s=slots.back();
      s.ev=len; s.np=len*e.n;
      for (int j=0;j<=len;++j) s.off[j]=j*e.n;
      memcpy(s.in,e.ev(i),32*size_t(s.np));
    }
#endif
    for (double R:{0.4,0.8}) {
      const JetDefinition jd(antikt_algorithm,R,E_scheme,Best);
      std::vector<Reference> refs(e.nev);
      double err=0;
      auto native=[&](bool verify) {
        long count=0;
        #pragma omp parallel for num_threads(8) schedule(dynamic,4) reduction(+:count)
        for (int i=0;i<e.nev;++i) {
          ClusterSequence cs(input[i],jd);
          auto jets=cs.inclusive_jets();
          count+=jets.size();
          if (verify) {
            refs[i].label=cs.particle_jet_indices(jets);
            for (auto &j:jets) refs[i].jets.push_back({j.px(),j.py(),j.pz(),j.E()});
          }
        }
        return count;
      };
      const long expected=native(true);
      std::vector<int> methods{0,1};
#ifdef PREVIOUS
      methods.push_back(2);
#endif
#ifdef WITH_GPU
      methods.push_back(3); methods.push_back(4);
#ifdef COMPARE_GPU
      methods.push_back(5); methods.push_back(6);
#endif
#endif
      std::vector<double> times[7];
      for (int r=-1;r<rounds;++r) {
        for (int method:methods) {
          const double start=now();
          long count=0;
          if (method==0) count=native(false);
          if (method==1) count=batch(current,e,R,r<0?refs.data():nullptr,err);
#ifdef PREVIOUS
          if (method==2) count=batch(old,e,R,r<0?refs.data():nullptr,err);
#endif
#ifdef WITH_GPU
          if (method>=3) {
#ifdef COMPARE_GPU
            auto &device=method>=5?earlier:gpu;
#else
            auto &device=gpu;
#endif
            const size_t active=method%2?slots.size():1;
            for (size_t k=0;k<active;++k) {
              auto &s=slots[k];
              device.upload(s); device.launch(s,R,cl); device.download(s);
            }
            // The submitting thread joins the other seven while the GPU runs.
            if (method==4) count=batch(current,e,R,r<0?refs.data():nullptr,err,chunk);
#ifdef COMPARE_GPU
            if (method==6) count=batch(old,e,R,r<0?refs.data():nullptr,err,chunk);
#endif
            int i=0;
            for (size_t k=0;k<active;++k) {
              auto &s=slots[k];
              device.wait(s);
              count+=*s.njtot;
              for (int j=0;j<s.ev;++j,++i) {
                const int *h=s.head+4*j;
                if (h[0]<0) throw std::runtime_error("GPU fallback required");
                if (r<0) err=std::max(err,check(refs[i],h[0],s.label+s.off[j],
                    [&](int k){return s.jets+4*(h[2]+k);}));
              }
            }
          }
#endif
          double dt=(now()-start)*1e6/e.nev;
          if (count!=expected) return 6;
          if (r>=0) times[method].push_back(dt);
        }
        std::rotate(methods.begin(),methods.begin()+1,methods.end());
      }
      double fj=median(times[0]),cpu=median(times[1]);
      printf("%d %.1f %d %.4f %.4f %.3f",e.n,R,e.nev,fj,cpu,fj/cpu);
#ifdef PREVIOUS
      printf(" %.4f %.3f",median(times[2]),median(times[2])/cpu);
#endif
#ifdef WITH_GPU
      for (int m:{3,4}) printf(" %.4f %.3f",median(times[m]),fj/median(times[m]));
#endif
#ifdef COMPARE_GPU
      for (int m:{5,6}) printf(" %.4f %.3f",median(times[m]),median(times[m])/median(times[m-2]));
#endif
      printf(" %.17g\n",err); fflush(stdout);
    }
#ifdef WITH_GPU
    for (auto &s:slots) gpu.release(s);
#endif
  }
}
