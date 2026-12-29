// sampling profile of the engine by source line
#include "common.hh"
#include ENGINE
#include <signal.h>
#include <sys/time.h>
#include <ucontext.h>
static void* S[200000]; static volatile int ns=0; static void h(int,siginfo_t*,void*u){ if(ns<200000) S[ns++]=(void*)((ucontext_t*)u)->uc_mcontext.gregs[REG_RIP]; }
extern char __executable_start;
int main(int c,char**v){ int N=atoi(v[1]); double R=atof(v[2]); Events E; E.load(std::string(v[3])+std::to_string(N)+".bin"); ENGINE_CLASS cl; int ne=std::min(E.nev,200);
  struct sigaction a{}; a.sa_sigaction=h;a.sa_flags=SA_SIGINFO|SA_RESTART; sigaction(SIGPROF,&a,0); itimerval t{{0,1000},{0,1000}}; for(int e=0;e<ne;e++)cl.run(E.ev(e),N,R); setitimer(ITIMER_PROF,&t,0);
  double end=now()+5; while(now()<end)for(int e=0;e<ne;e++)cl.run(E.ev(e),N,R); itimerval z{}; setitimer(ITIMER_PROF,&z,0); for(int i=0;i<ns;i++)printf("0x%lx\n",(unsigned long)S[i]-(unsigned long)&__executable_start); }
