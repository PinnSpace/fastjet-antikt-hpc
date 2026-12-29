// Batched throughput with GPU: kernel only, full pipeline (host->device, kernel, device->host, double buffered),
// and hybrid: one thread feeds the GPU, the others run the CPU batch engine, both take chunks from one queue.
#include "common.hh"
#include "fastakt.hh"
#include "fastakt_gpu.hh"
#include <omp.h>
#include <mutex>
#include <atomic>
#include <memory>
#include <cmath>
#include <cstring>
int main(int c,char**v){ std::string pre=v[1]; const int nev=atoi(v[2]),rounds=atoi(v[3]),only=c>4?atoi(v[4]):0; faktg::Gpu g("speedup/src"); struct alignas(128) A{fakt::Engine b;char pad[128];}; std::vector<std::unique_ptr<A>> ar(8); for(auto&x:ar)x.reset(new A);
  printf("%5s %4s %6s | us/event: %10s %10s %14s %14s %12s | jets\n","N","R","events","kernel","full pipe","+copy to pinned","hybrid GPU+7T","CPU 8T");
  for(int N:{50,100,200,500,1000,2000,5000}){ if(only&&only!=N)continue; Events E; E.load(pre+std::to_string(N)+".bin"); const size_t st=4*size_t(N); std::vector<double> in(st*nev); for(int e=0;e<nev;e++){ const double*s=E.ev(e%E.nev); const double a=0.7*(e/E.nev),ca=cos(a),sa=sin(a); for(int i=0;i<N;i++){ double*d=&in[st*e+4*i]; d[0]=ca*s[4*i]-sa*s[4*i+1]; d[1]=sa*s[4*i]+ca*s[4*i+1]; d[2]=s[4*i+2]; d[3]=s[4*i+3]; } }
    const int cl=g.cls(N),chunk=std::max(N>=2000?128:N>=1000?256:500,std::min(2000,nev/5)),cpugroup=std::max(8,std::min(64,16000/N)),mingpu=N>=1000?64:256; constexpr int NS=3; std::vector<faktg::Slot> sl; for(int i=0;i<NS;i++)sl.push_back(g.make(chunk,chunk*N,cl)); double*pin; { void*q; GCK(cuMemAllocHost(&q,in.size()*8)); pin=(double*)q; memcpy(pin,in.data(),in.size()*8); }
    for(double R:{0.4,0.8}){ g.get(cl); std::vector<double> t[5]; long ck[5]={0};
      auto start=[&](faktg::Slot&s,int e0,int ne,bool copy){ s.ev=ne;s.np=ne*N; for(int e=0;e<=ne;e++)s.off[e]=e*N; double*keep=s.in; if(copy)memcpy(s.in,&in[st*e0],st*8*ne); else s.in=pin+st*e0; g.upload(s); s.in=keep; g.launch(s,R,cl); g.download(s); };
      for(int r=-1;r<rounds;r++) for(int w=0;w<5;w++){ long nj=0; double t0=now();
        if(w==0){ double tk=0; for(int e=0;e<nev;e+=chunk){ auto&s=sl[0]; s.ev=std::min(chunk,nev-e);s.np=s.ev*N; for(int i=0;i<=s.ev;i++)s.off[i]=i*N; memcpy(s.in,&in[st*e],st*8*s.ev); g.upload(s); GCK(cuStreamSynchronize(s.st)); double a=now(); g.launch(s,R,cl); GCK(cuStreamSynchronize(s.st)); tk+=now()-a; g.download(s);g.wait(s); nj+=*s.njtot; } t0=now()-tk; }
        else if(w==1||w==2){ int head=0,tail=0; for(int e=0;e<nev;){ if(head-tail==NS){ auto&s=sl[tail++%NS]; g.wait(s); nj+=*s.njtot; } auto&s=sl[head++%NS]; int ne=std::min(chunk,nev-e); start(s,e,ne,w==2); e+=ne; } while(tail<head){ auto&s=sl[tail++%NS]; g.wait(s); nj+=*s.njtot; } }
        else { std::atomic<int> lo{0},hi{nev}; std::mutex mx; // GPU takes chunks from the front, the CPU groups of 64 from the back
          auto take=[&](bool gpu,int want,int&a,int&n){ std::lock_guard<std::mutex> l(mx); int left=hi-lo; if(left<=0)return false; if(gpu)want=std::min(want,std::max(mingpu,left/2)); n=std::min(want,left); if(gpu){a=lo;lo+=n;}else{hi-=n;a=hi;} return true; };
          #pragma omp parallel num_threads(8) reduction(+:nj)
          { const int id=omp_get_thread_num(); if(w==3&&id==0){ cuCtxSetCurrent(g.ctx); int head=0,tail=0,a,n; for(;;){ if(head-tail==2){ auto&s=sl[tail++%NS]; g.wait(s); nj+=*s.njtot; } if(!take(true,chunk/2,a,n))break; start(sl[head++%NS],a,n,false); } while(tail<head){ auto&s=sl[tail++%NS]; g.wait(s); nj+=*s.njtot; } }
            { int a,n; const int G=fakt::Engine::group(N,R,8); auto&B=ar[id]->b; while(take(false,cpugroup,a,n)) for(int b=0;b<n;b+=G){ const double*p[8];int m[8];int L=std::min(G,n-b); for(int l=0;l<L;l++){p[l]=&in[st*(a+b+l)];m[l]=N;} B.run(p,m,L,R,[&](int,const fakt::Result&q){nj+=q.njets;}); } } } }
        double dt=(now()-t0)/nev*1e6; ck[w]=nj; if(r>=0)t[w].push_back(dt); }
      bool same=true; for(int w=1;w<5;w++)same&=ck[w]==ck[0]; printf("%5d %4.1f %6d |           %10.3f %10.3f %14.3f %14.3f %12.3f | %ld %s\n",N,R,nev,median(t[0]),median(t[1]),median(t[2]),median(t[3]),median(t[4]),ck[0],same?"":"MISMATCH"); fflush(stdout); }
    cuMemFreeHost(pin); } }
