// Can one event be split over threads? Best case for a parallel dense search: every recombination scans the rows with
// AVX2/FP32 on T threads and meets at a spin barrier. Lower bound of the time (no other work), against the serial engine.
#include "common.hh"
#include "fastakt5.hh"
#include <omp.h>
#include <atomic>
#include <immintrin.h>
struct alignas(128) Cell{ std::atomic<int> a{0}; float r=0; char pad[120]; };
int main(int c,char**v){ std::string pre=v[1]; for(int N:{100,1000,5000,20000}){ std::vector<double> p; if(N<=5000){Events E;E.load(pre+std::to_string(N)+".bin");p.assign(E.ev(0),E.ev(0)+4*N);} else {Events E;E.load(pre+"5000.bin");p.assign(E.ev(0),E.ev(0)+4*N);} fakt5::Clusterer cl; std::vector<double> ts; for(int i=0;i<std::max(9,20000/N);i++){double t=now();cl.run(p.data(),N,0.4);ts.push_back(now()-t);} const double ser=median(ts)*1e6;
    printf("N=%5d serial engine %8.1f us (%.0f ns per particle) |",N,ser,ser*1e3/N); fakt5::Buf<float> Y,F; Y.need(N+64);F.need(N+64); for(int i=0;i<N;i++){Y[i]=p[4*i];F[i]=p[4*i+1];}
    for(int T:{1,2,4,8}){ std::vector<Cell> cell(T); std::atomic<int> go{0}; double best=1e9; const int steps=std::max(2000,400000/N);
      #pragma omp parallel num_threads(T)
      { const int id=omp_get_thread_num(); for(int rep=0;rep<5;rep++){
          #pragma omp barrier
          double t0=now(); for(int s=0;s<steps;s++){ const int m=std::max(8,N-int((long)s*N/steps)),a=(long)m*id/T&~7,b=id==T-1?m:(long)m*(id+1)/T&~7; __m256 bst=_mm256_set1_ps(1e30f),y=_mm256_set1_ps(Y[s%N]),f=_mm256_set1_ps(F[s%N]); for(int i=a;i<b;i+=8){ __m256 dy=_mm256_sub_ps(_mm256_loadu_ps(&Y[i]),y),df=_mm256_sub_ps(_mm256_loadu_ps(&F[i]),f); bst=_mm256_min_ps(bst,_mm256_fmadd_ps(dy,dy,_mm256_mul_ps(df,df))); } cell[id].r=_mm256_cvtss_f32(bst);
            const int tk=rep*steps+s+1; if(T>1){ if(id){ cell[id].a.store(tk,std::memory_order_release); while(go.load(std::memory_order_acquire)<tk)_mm_pause(); } else { for(int k=1;k<T;k++)while(cell[k].a.load(std::memory_order_acquire)<tk)_mm_pause(); go.store(tk,std::memory_order_release); } } }
          if(id==0)best=std::min(best,(now()-t0)/steps); } }
      printf("  T=%d %.0f ns",T,best*1e9); } printf("  per recombination\n"); fflush(stdout); } }
