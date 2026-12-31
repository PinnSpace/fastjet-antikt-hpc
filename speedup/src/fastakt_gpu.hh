#pragma once
// Host side of the GPU engine: run-time compilation (NVRTC) and driver API; needs no nvcc.
#include <cuda.h>
#include <nvrtc.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
namespace faktg {
#define GCK(x) do{ int e_=(int)(x); if(e_){ fprintf(stderr,"GPU: %s -> %d (line %d)\n",#x,e_,__LINE__); exit(3);} }while(0)
struct Slot{ size_t got=0,guess=0; int ev=0,np=0; double*in=nullptr; int*off=nullptr,*head=nullptr; unsigned*hist=nullptr; unsigned short*label=nullptr; double*jets=nullptr; int*njtot=nullptr; CUdeviceptr din=0,doff=0,dhead=0,dhist=0,dlabel=0,djets=0,dnj=0,dwork=0,dscr=0; CUstream st=nullptr; };
class Gpu{ public: CUcontext ctx; std::map<int,CUfunction> fn; int capEv=0,capP=0; std::string src; int maxregs=63;
  std::string architecture;
  // A second set of kernels can share the active context and transfer buffers.
  explicit Gpu(const std::string&dir, CUcontext active=nullptr) : ctx(active) {
    if(!ctx){ GCK(cuInit(0)); CUdevice d; GCK(cuDeviceGet(&d,0)); GCK(cuCtxCreate(&ctx,CU_CTX_SCHED_SPIN,d)); }
    CUdevice device;
    int major, minor;
    GCK(cuCtxGetDevice(&device));
    GCK(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device));
    GCK(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device));
    architecture="--gpu-architecture=compute_"+std::to_string(major)+std::to_string(minor);
    if(!active) {
      char name[256];
      GCK(cuDeviceGetName(name,sizeof(name),device));
      fprintf(stderr,"CUDA device %s, NVRTC %s\n",name,architecture.c_str());
    }
    std::ifstream f(dir+"/fastakt_gpu_kernel.cu"); std::stringstream s; s<<f.rdbuf(); src=s.str(); std::ifstream f2(dir+"/fastakt_gpu_tiles.cu"); std::stringstream s2; s2<<f2.rdbuf(); src_tiles=s2.str(); if(const char*x=getenv("GPUTILES"))tiles_from=atoi(x); }
  // events with more particles than this use the tiled kernel
  int tiles_from=255; int wid(int nmax)const{ if(const char*x=getenv("GPUWID"))return atoi(x); return nmax<=2016?16:32; }
  std::string src_tiles; bool tiled(int nmax)const{ return nmax>tiles_from; }
  static constexpr int MAXN=6000; static int cls(int n){ for(int c:{32,48,64,80,104,127,160,208,255,336,511,768,1000,2016,5024}) if(n<=c)return c; return MAXN; }
  CUfunction get(int nmax,const char*name="akt"){ if(fn.count(nmax))return fn[nmax]; nvrtcProgram p; GCK(nvrtcCreateProgram(&p,(tiled(nmax)?src_tiles:src).c_str(),"akt.cu",0,0,0)); std::string d="-DNMAX="+std::to_string(nmax),wd=tiled(nmax)?"-DWID="+std::to_string(wid(nmax)):"-DWPB="+std::to_string(wpb(nmax)); std::vector<const char*> o={architecture.c_str(),d.c_str(),wd.c_str(),"-w","--std=c++14"}; std::vector<std::string> ex; if(tiled(nmax)&&nmax>1000&&!getenv("GPUOPT")) ex=nmax<=2016?std::vector<std::string>{"-DGW=2","-DCMAX=1024","-DUNR=4"}:std::vector<std::string>{"-DGW=3","-DCMAX=1536","-DUNR=4"}; if(const char*x=getenv("GPUOPT")){ std::stringstream q(x); std::string w; while(q>>w)ex.push_back(w); } for(auto&w2:ex)o.push_back(w2.c_str()); int e=nvrtcCompileProgram(p,o.size(),o.data()); if(e){ size_t s; nvrtcGetProgramLogSize(p,&s); std::string l(s,0); nvrtcGetProgramLog(p,&l[0]); fprintf(stderr,"%s\n",l.c_str()); exit(3);} size_t s; nvrtcGetPTXSize(p,&s); std::vector<char> t(s); nvrtcGetPTX(p,t.data()); nvrtcDestroyProgram(&p); CUmodule m; const char*mr=getenv("GPUREGS"); CUjit_option jo[]={CU_JIT_MAX_REGISTERS}; void*jv[]={(void*)(size_t)(mr?atoi(mr):nmax>127?127:maxregs)}; GCK(cuModuleLoadDataEx(&m,t.data(),1,jo,jv)); CUfunction f; GCK(cuModuleGetFunction(&f,m,name)); if(getenv("GPUOPT")){ int r,sh,lo; cuFuncGetAttribute(&r,CU_FUNC_ATTRIBUTE_NUM_REGS,f);cuFuncGetAttribute(&sh,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,f);cuFuncGetAttribute(&lo,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,f); printf("# NMAX %d: %d registers, %d B shared, %d B local\n",nmax,r,sh,lo); } return fn[nmax]=f; }
  Slot make(int evs,int parts,int nmax){ Slot s; auto H=[](auto&p,size_t b){void*v;GCK(cuMemAllocHost(&v,b));p=(std::decay_t<decltype(p)>)v;}; H(s.in,32*size_t(parts));H(s.off,4*(evs+1));H(s.head,16*evs);H(s.hist,4*parts);H(s.label,2*parts);H(s.jets,32*size_t(parts));H(s.njtot,4);
    GCK(cuMemAlloc(&s.din,32*size_t(parts)));GCK(cuMemAlloc(&s.doff,4*(evs+1)));GCK(cuMemAlloc(&s.dhead,16*evs));GCK(cuMemAlloc(&s.dhist,4*parts));GCK(cuMemAlloc(&s.dlabel,2*parts));GCK(cuMemAlloc(&s.djets,32*size_t(parts)));GCK(cuMemAlloc(&s.dnj,4));GCK(cuMemAlloc(&s.dwork,32*size_t(parts)));GCK(cuMemAlloc(&s.dscr,size_t(evs)*stride(nmax))); GCK(cuStreamCreate(&s.st,0)); return s; }
  static int wpb(int nmax){ if(const char*x=getenv("GPUWPB"))return atoi(x); return nmax<=64?2:1; }
  int stride(int nmax)const{ if(!tiled(nmax))return (12*nmax+63)&~63; const int nr=((nmax+31)&~31)+32; return (52*nr+8*nmax+4*nmax+2*nr+4*nmax+127)&~63; }
  void upload(Slot&s){ GCK(cuMemcpyHtoDAsync(s.din,s.in,32*size_t(s.np),s.st)); GCK(cuMemcpyHtoDAsync(s.doff,s.off,4*(s.ev+1),s.st)); }
  void launch(Slot&s,double R,int nmax){ GCK(cuMemsetD32Async(s.dnj,0,1,s.st)); int str=stride(nmax); double R2=R*R; void*a[]={&s.din,&s.doff,&s.dwork,&s.dscr,&str,&s.dhead,&s.dhist,&s.dlabel,&s.djets,&s.dnj,&R2,&s.ev}; CUfunction f=get(nmax); const bool t=tiled(nmax); const int w=t?32/wid(nmax):wpb(nmax); GCK(cuLaunchKernel(f,(s.ev+w-1)/w,1,1,t?32:32*w,1,1,0,s.st,a,0)); }
  void release(Slot &s) {
    GCK(cuStreamSynchronize(s.st));
    GCK(cuStreamDestroy(s.st));
    for (auto ptr : {s.din,s.doff,s.dhead,s.dhist,s.dlabel,s.djets,s.dnj,s.dwork,s.dscr})
      GCK(cuMemFree(ptr));
    GCK(cuMemFreeHost(s.in)); GCK(cuMemFreeHost(s.off)); GCK(cuMemFreeHost(s.head));
    GCK(cuMemFreeHost(s.hist)); GCK(cuMemFreeHost(s.label)); GCK(cuMemFreeHost(s.jets));
    GCK(cuMemFreeHost(s.njtot));
    s = Slot{};
  }
  // Each outstanding transfer has its own length, even when a later slot
  // in the pipeline holds a shorter final batch.
  // jets are packed; how many there are is only known afterwards -> guess from the previous batch, fetch the rest if needed
  void download(Slot&s){ size_t &guess=s.guess; GCK(cuMemcpyDtoHAsync(s.njtot,s.dnj,4,s.st)); GCK(cuMemcpyDtoHAsync(s.head,s.dhead,16*size_t(s.ev),s.st)); GCK(cuMemcpyDtoHAsync(s.hist,s.dhist,4*size_t(s.np),s.st)); GCK(cuMemcpyDtoHAsync(s.label,s.dlabel,2*size_t(s.np),s.st)); if(guess>size_t(s.np)||!guess)guess=s.np; s.got=guess; GCK(cuMemcpyDtoHAsync(s.jets,s.djets,32*guess,s.st)); }
  void wait(Slot&s){ const size_t got=s.got; GCK(cuStreamSynchronize(s.st)); size_t t=*s.njtot; if(t>got) GCK(cuMemcpyDtoH(s.jets+4*got,s.djets+32*got,32*(t-got))); s.guess=t+t/16+64; }
};
}
