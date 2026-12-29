// Poor man's sampling profiler (no perf on this box): SIGPROF -> RIP -> symbol via dladdr.
#include "common.hh"
#include "fastjet/ClusterSequence.hh"
#include <signal.h>
#include <sys/time.h>
#include <ucontext.h>
#include <dlfcn.h>
#include <cxxabi.h>
#include <map>
using namespace fastjet; static void* S[200000]; static volatile int ns=0;
static void h(int,siginfo_t*,void*u){ if(ns<200000) S[ns++]=(void*)((ucontext_t*)u)->uc_mcontext.gregs[REG_RIP]; }
int main(int c,char**v){ int N=atoi(v[1]); double R=atof(v[2]); Events E; E.load(std::string(v[3])+std::to_string(N)+".bin");
  std::vector<std::vector<PseudoJet>> in(100); for(int e=0;e<100;e++)for(int i=0;i<N;i++){const double*p=E.ev(e)+4*i;in[e].emplace_back(p[0],p[1],p[2],p[3]);}
  JetDefinition jd(antikt_algorithm,R); struct sigaction a{}; a.sa_sigaction=h;a.sa_flags=SA_SIGINFO|SA_RESTART; sigaction(SIGPROF,&a,0);
  itimerval t{{0,1000},{0,1000}}; setitimer(ITIMER_PROF,&t,0); double end=now()+4; double s=0; while(now()<end)for(auto&x:in){ClusterSequence cs(x,jd);s+=cs.inclusive_jets(0.).size();}
  itimerval z{}; setitimer(ITIMER_PROF,&z,0); std::map<std::string,int> m; for(int i=0;i<ns;i++){Dl_info d; std::string n="?"; if(dladdr(S[i],&d)){ if(d.dli_sname){int st;char*q=abi::__cxa_demangle(d.dli_sname,0,0,&st);n=st?d.dli_sname:q;} else {const char*b=strrchr(d.dli_fname,'/');n=std::string("[")+(b?b+1:d.dli_fname)+"]";}} m[n.substr(0,95)]++;}
  std::vector<std::pair<int,std::string>> q; for(auto&x:m)q.push_back({x.second,x.first}); std::sort(q.rbegin(),q.rend()); printf("N=%d R=%.1f\n",N,R); for(size_t i=0;i<q.size()&&i<11;i++)printf("  %5.1f%%  %s\n",100.*q[i].first/ns,q[i].second.c_str()); }
