#pragma once
// fastakt batch engine 3: 8 events interleaved, for N of about 200 and more. Certified FP32 arithmetic of fastakt_batch2.hh.
//
//  * Each event has its own rows, in blocks of 8 (one vector per field), sorted in rapidity within a few wide azimuthal
//    sectors. A search reads one or two short, contiguous runs of blocks: no ghosts, no table walks.
//  * Everything around the searches (kinematics, windows, reductions, decisions) is vectorised ACROSS the 8 events.
//  * A lane that finishes its event takes the next one at once, so nothing is lost to padding.
#include "fastakt_batch2.hh"
namespace faktd {
using fakt5::Buf; using fakt5::Merge; using fakt5::INF; using fakt5::INFF; using namespace fakt; using faktc::S; using faktc::S2; using faktc::c8; using faktc::ETA; using faktc::EPSK;
#ifdef FAKT_STATS
struct BStats{ long steps=0,queries=0,research=0,slowq=0,ann=0,exactmin=0,expired=0,fallback=0,initslow=0,vec=0,over=0,rebuild=0,moved=0,ivec=0; }; extern BStats bst;
#define FD(x) (bst.x)
#else
#define FD(x) ((void)0)
#endif
#define AI inline __attribute__((always_inline))
constexpr float YMAX=20.f, AL=1+4*ETA+3.f*1024/8388608.f+8e-6f, AN=AL*(1+2*ETA), AD=1+4*ETA+3.f*16/8388608.f+8e-6f; constexpr int KM=1023,DM=15,MAXN=8000,OVB=2;   // OVB blocks of overflow rows
struct Merge2{ int a,b; };
struct Event{ int n=0,nmerge=0,njets=0; bool fallback=false; const double*in=nullptr; Buf<double> M; const double*mom(int id)const{ return id<n ? in+4*size_t(id) : M.p+4*size_t(id-n); }   // in: the caller's momenta, M: those of the merged jets
   Buf<int> label,jet_id; Buf<Merge2> pair; };
enum{ fY=0,fF=8,fK=16,fN=24,fD=32,fI=40,fJ=48,fC=56 };       // a block is 64 numbers; slot x=64*block+k, field f of it: B[x+f]
static AI int slot(int r){ return (r>>3<<6)|(r&7); }

class Batch{ public:
  std::vector<Event> ev; fakt5::Clusterer slow; int lanes=8;   // lanes: events in flight
  // p[i]: n[i] x (px,py,pz,E); results in ev[i]
  void run(const double*const*p,const int*n,int count,double R){ if((int)ev.size()<count) std::vector<Event>(count).swap(ev); R_=R;R2=R*R;R2u=float(R2*S2); nextev=0;nev=count;pp=p;nn=n; int act=0; for(int l=0;l<8;l++)L[l].live=false; for(int l=0;l<lanes;l++) act+=start_lane(l); if(act>1) loop(); else if(act) for(int l=0;l<lanes;l++) while(L[l].live){ loop1(l); start_lane(l); } }
private:
  // An event with very many near-ties (e.g. collinear showers down to 1e-9) needs FP64 all the time. Exact work is counted,
  // and an event that has used more than its budget is handed to the single-event engine, which does not have this weakness.
  struct Lane{ Event*e=nullptr; bool live=false,amb=false; int work=0; bool over()const{ return work>16+n; } void exhaust_budget(){ work=17+n; } int n,m,alive,rebuild_at,nid,ob,novf,nB,nL1,nL2,ns,nb,top; float tlo,thi,Tm,CC,ymin,ymax,bw,ty; unsigned secw,tf; double fsec; Buf<float> Bf,dlo,dhi,L1,L2; Buf<int> start,pos; float*B; int*Bi; int*st; };
  Lane L[8]; Buf<float> Yt,Kt,Nt,Dt; Buf<int> Ft,It,Jt,Ct,Cp;   // the temporaries of one sort, shared by all lanes
  double R_,R2; float R2u; int nextev,nev; const double*const*pp; const int*nn;
  alignas(32) float g_y0[8],g_ib[8],g_rp[8],g_cc[8]; alignas(32) float g_bw[8],g_ty[8]; alignas(32) int g_nb[8],g_ns[8],g_rf[8],g_sw[8],g_tf[8],g_lim[8];     // window parameters of the lanes

  bool start_lane(int l){ Lane&q=L[l]; for(;;){ if(nextev>=nev){ q.live=false; return false; } const int i=nextev++; Event&e=ev[i]; const int n=nn[i]; e.n=n;e.nmerge=e.njets=0;e.fallback=false;e.in=pp[i]; if(n<=0)continue; q.e=&e; if(n>MAXN||R2>1.7||!load(q,pp[i],n)){ redo_slow(e,pp[i]); continue; } build(l,true); if(q.over()){ redo_slow(e,pp[i]); continue; } q.live=true; select(q); if(q.live)return true; finish(e); } }
  void redo_slow(Event&e,const double*p4){ FD(fallback++); slow.run(p4,e.n,R_); e.fallback=true; const int t=e.n+slow.nmerge; e.nmerge=slow.nmerge;e.njets=slow.njets; const size_t c=2*size_t(e.n)+8; e.in=p4;e.M.need(4*size_t(e.n)+32);e.label.need(c);e.jet_id.need(e.n+8);e.pair.need(e.n+8); memcpy(e.M.p,slow.P.p+4*size_t(e.n),32*size_t(slow.nmerge));memcpy(e.label.p,slow.label.p,4*size_t(t));memcpy(e.jet_id.p,slow.jet_id.p,4*size_t(e.njets)); int k=0; for(int i=0;i<slow.nhist();i++) if(slow.hist[i].b>=0) e.pair[k++]={slow.hist[i].a,slow.hist[i].b}; }

  bool load(Lane&q,const double*p4,int n){ Event&e=*q.e; const size_t c=2*size_t(n)+16,s=n+64; e.M.need(4*size_t(n)+32); e.label.need(c);e.jet_id.need(n+8);e.pair.need(n+8); q.n=q.nid=n; q.work=0; q.Bf.need(8*size_t(n)+64*(OVB+4)); q.B=q.Bf;q.Bi=(int*)q.B; for(auto*b:{&Yt,&Kt,&Nt,&Dt,&q.dlo,&q.dhi})b->need(s); for(auto*b:{&Ft,&It,&Jt,&Ct,&Cp})b->need(s); q.pos.need(c); q.L1.need(s/16+24);q.L2.need(s/128+24);
    __m256 lo=c8(INFF),hi=c8(-INFF); __m256 ok=_mm256_castsi256_ps(_mm256_set1_epi32(-1)); __m128 v[8]; __m256i id=_mm256_setr_epi32(0,1,2,3,4,5,6,7); for(int i=0;i<n;i+=8){ if(i+8<=n) for(int j=0;j<8;j++) v[j]=faktc::lc(_mm256_loadu_pd(p4+4*(i+j))); else for(int j=0;j<8;j++)v[j]=faktc::lc(_mm256_loadu_pd(p4+4*std::min(i+j,n-1)));
      __m256 y,k; __m256i f; faktc::kin8(v,y,f,k); _mm256_store_ps(Yt+i,y);_mm256_store_ps(Kt+i,k);_mm256_store_si256((__m256i*)(Ft+i),f);_mm256_store_si256((__m256i*)(It+i),id); id=_mm256_add_epi32(id,_mm256_set1_epi32(8)); lo=_mm256_min_ps(y,lo);hi=_mm256_max_ps(y,hi);
      ok=_mm256_and_ps(ok,_mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(k,c8(1e-14f),_CMP_GT_OQ),_mm256_cmp_ps(k,c8(1e14f),_CMP_LT_OQ)),_mm256_cmp_ps(_mm256_andnot_ps(c8(-0.f),y),c8(float(YMAX*S)),_CMP_LT_OQ))); }
    if(_mm256_movemask_ps(ok)!=255)return false; alignas(32) float a[8],b[8]; _mm256_store_ps(a,lo);_mm256_store_ps(b,hi); q.ymin=*std::min_element(a,a+8);q.ymax=std::max(*std::max_element(b,b+8),q.ymin+float(1e-3*S)); const double ym=std::max(std::fabs(q.ymin),std::fabs(q.ymax))/S,er=1e-6+1.6e-7*ym; q.CC=float(er*er*(1/double(ETA)+2)*S2); q.m=n;q.Tm=0; return true; }

  // ---- rows: sort the q.m temporaries (Yt..) into sectors and rapidity bins ------------------------
  // Cover the kinematic error (up to 4.2e-6 at |y|=20) and
  // endpoint rounding, including for radii much smaller than 0.4.
  double initial_radius() const { return R_*(1+1e-5)+8e-6; }
  void geometry(int l,int m){ Lane&q=L[l]; const double ext=(q.ymax-q.ymin)/S,t=0.07*R_,Rp=initial_radius()+t; const double mu=m*(2*Rp+0.2*R_)/std::max(ext,2*Rp+0.2*R_)/8; const int nm=std::min(12,int(kTwoPi/(2*Rp+1e-6))); int ns=1; double best=1e9; for(int s=1;s<=nm;s++){ const double w=kTwoPi/s,v=s==1?mu+1:(1+2*Rp/w)*(mu/s+2.2); if(v<best*0.97){best=v;ns=s;} } if(nm<2)ns=1;
    int nb=int(ext/(0.22*R_))+1; const int lim=std::max(8,2*m/ns); if(nb>lim)nb=lim; const double bw=ext/nb*(1+1e-6); q.ns=ns;q.nb=nb;q.bw=float(bw*S);q.ty=float(t*S);q.fsec=4294967296.0/ns;q.secw=ns==1?0u:unsigned(q.fsec);q.tf=unsigned(t*S); q.start.need(ns*nb+2); q.st=q.start; g_y0[l]=q.ymin;g_ib[l]=float(1/(bw*S));g_rp[l]=float(Rp*S);g_cc[l]=q.CC;g_nb[l]=nb;g_ns[l]=ns;g_rf[l]=ns==1?0:int(unsigned(Rp*S)); g_bw[l]=q.bw;g_ty[l]=q.ty;g_sw[l]=int(q.secw);g_tf[l]=int(q.tf);g_lim[l]=ns==1?-1:int(q.secw+2*q.tf); }
  static AI __m256i mulhi(__m256i a,__m256i b){ const __m256i e=_mm256_srli_epi64(_mm256_mul_epu32(a,b),32),o=_mm256_mul_epu32(_mm256_srli_epi64(a,32),_mm256_srli_epi64(b,32)); return _mm256_blend_epi32(e,o,0xAA); }
  static AI __m256i binof(__m256 y,__m256 y0,__m256 ib,__m256i nb){ const __m256i b=_mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(y,y0),ib)); return _mm256_max_epi32(_mm256_setzero_si256(),_mm256_min_epi32(b,_mm256_sub_epi32(nb,_mm256_set1_epi32(1)))); }
  __attribute__((noinline)) void build(int l,bool first){ Lane&q=L[l]; const int m=q.m; geometry(l,m); const int nc=q.ns*q.nb; int*s=q.st; memset(s,0,4*size_t(nc+2)); const int*ct=Ct,*Ct2=Cp; const __m256 y0=c8(g_y0[l]),ib=c8(g_ib[l]); const __m256i nb=_mm256_set1_epi32(q.nb),ns=_mm256_set1_epi32(q.ns);
    for(int i=0;i<m;i+=8){ const __m256i b=binof(_mm256_load_ps(Yt+i),y0,ib,nb),w=mulhi(_mm256_load_si256((__m256i*)(Ft+i)),ns); _mm256_store_si256((__m256i*)(Ct+i),_mm256_add_epi32(_mm256_mullo_epi32(w,nb),b)); _mm256_store_si256((__m256i*)(Cp+i),_mm256_or_si256(_mm256_slli_epi32(w,16),b)); }
    for(int i=0;i<m;i++)s[ct[i]+1]++; { int a=0; for(int c=0;c<=nc;c++){ a+=s[c]; s[c]=a; } }       // s[c]=first row of c; filling advances it to the end, hence the shift below
    q.ob=(m+15)/16*2;q.novf=0;q.alive=m;q.nB=q.ob+OVB;q.nL1=q.nB/2;q.nL2=(q.nL1+7)/8; float*B=q.B; int*Bi=q.Bi; for(int r=m&~7;r<8*q.nB;r+=8)blankblock(q,r>>3); int*pos=q.pos; const float*Yt=this->Yt,*Kt=this->Kt; const int*Ft=this->Ft,*It=this->It;
    if(first) for(int i=0;i<m;i++){ const int x=slot(s[ct[i]]++),id=It[i]; B[x+fY]=Yt[i];Bi[x+fF]=Ft[i];B[x+fK]=Kt[i];Bi[x+fI]=id;Bi[x+fC]=Ct2[i];pos[id]=x; }
    else for(int i=0;i<m;i++){ const int r=s[ct[i]]++,x=slot(r),id=It[i]; B[x+fY]=Yt[i];Bi[x+fF]=Ft[i];B[x+fK]=Kt[i];Bi[x+fI]=id;Bi[x+fC]=Ct2[i];pos[id]=x; B[x+fN]=Nt[i];B[x+fD]=dkey(Dt[i],x);Bi[x+fJ]=Jt[i]; }
    memmove(s+1,s,4*size_t(nc)); s[0]=0; if(first){ bounds(l); if(q.over())return; } minall(q); q.rebuild_at=m>=48?int(m*0.5):0; }
  void blankblock(Lane&q,int b){ float*p=q.B+64*b; const __m256 z=_mm256_setzero_ps(); _mm256_store_ps(p+fY,z);_mm256_store_ps(p+fF,z);_mm256_store_ps(p+fK,z);_mm256_store_ps(p+fN,c8(-1));_mm256_store_ps(p+fD,c8(INFF));const __m256 no=_mm256_castsi256_ps(_mm256_set1_epi32(-1));_mm256_store_ps(p+fI,no);_mm256_store_ps(p+fJ,no);_mm256_store_ps(p+fC,no); }
  static AI float dkey(float d,int x){ if(!(d<INFF))return INFF; int b; memcpy(&b,&d,4); b=(b&~DM)|((x>>3)&8)|(x&7); memcpy(&d,&b,4); return d; }
  __attribute__((noinline)) void rebuild(int l){ FD(rebuild++); Lane&q=L[l]; int k=0; for(int b=0;b<q.nB;b++){ const float*p=q.B+64*b; const int*pi=q.Bi+64*b; int mk=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(p+fK),_mm256_setzero_ps(),_CMP_GT_OQ)); while(mk){ const int j=__builtin_ctz(mk); mk&=mk-1; Yt[k]=p[j+fY];Ft[k]=pi[j+fF];Kt[k]=p[j+fK];Nt[k]=p[j+fN];Dt[k]=p[j+fD];It[k]=pi[j+fI];Jt[k]=pi[j+fJ];k++; } } q.m=k; build(l,false); }

  // ---- one search: smallest and second smallest key (distance^2, offset in the low 10 bits) per vector lane
  // The low ten bits identify the row in the combined search runs. A
  // highly concentrated event can overflow them even though n <= MAXN.
  static AI bool too_wide(int blocks){ return __builtin_expect(blocks>(KM+1)/8,0); }
  struct Scan{ __m256 best,sec,up; __m256i ri; };
  static AI void vec(Scan&s,const float*p,__m256 y,__m256i f,__m256 kn,__m256 rof,bool ann,__m256 ex){ const __m256 dy=_mm256_sub_ps(_mm256_load_ps(p+fY),y),df=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i*)(p+fF)),f)); const __m256 d=_mm256_fmadd_ps(df,df,_mm256_mul_ps(dy,dy)); __m256 hard=_mm256_cmp_ps(_mm256_load_ps(p+fK),kn,_CMP_LT_OQ);
    if(ann)s.up=_mm256_or_ps(s.up,_mm256_and_ps(hard,_mm256_cmp_ps(d,_mm256_load_ps(p+fN),_CMP_LT_OQ))); else hard=_mm256_or_ps(hard,ex); const __m256 e=_mm256_or_ps(_mm256_andnot_ps(rof,_mm256_or_ps(d,hard)),_mm256_castsi256_ps(s.ri)); s.ri=_mm256_add_epi32(s.ri,_mm256_set1_epi32(8)); s.sec=_mm256_min_ps(_mm256_max_ps(s.best,e),s.sec); s.best=_mm256_min_ps(e,s.best); }
  // 8 (best,second) vector pairs -> one pair with the result of search i in lane i
  // two runs may share a block where the sectors meet: take it out of the second one
  static AI void clip(int a0,int a1,int&d0,int&d1){ if(d0>=a0)d0=std::max(d0,a1); else d1=std::min(d1,a0); d1=std::max(d0,d1); }
  // blocks a0..a1 and then b0..b1 in ONE loop: only its total length is unpredictable
  static AI void runs2(Scan&s,const float*B,int a0,int a1,int b0,int b1,__m256 y,__m256i f,__m256 kn,__m256 rof){ const float*const ea=B+64*size_t(a1),*const pb=B+64*size_t(b0),*p=a0<a1?B+64*size_t(a0):pb; for(int t=a1-a0+b1-b0;t>0;t--){ vec(s,p,y,f,kn,rof,true,kn); p+=64; const float*nx=p; asm("cmpq %2,%0\n\tcmoveq %1,%0":"+r"(nx):"r"(pb),"r"(ea):"cc"); p=nx; } }
  static AI void two(__m256&b,__m256&s,__m256 b2,__m256 s2){ s=_mm256_min_ps(_mm256_max_ps(b,b2),_mm256_min_ps(s,s2)); b=_mm256_min_ps(b,b2); }
  static AI void reduce(__m256*b,__m256*s,__m256&B_,__m256&S_){ for(int i=0;i<4;i++){ __m256 x=_mm256_permute2f128_ps(b[i],b[i+4],0x20),u=_mm256_permute2f128_ps(s[i],s[i+4],0x20); two(x,u,_mm256_permute2f128_ps(b[i],b[i+4],0x31),_mm256_permute2f128_ps(s[i],s[i+4],0x31)); b[i]=x;s[i]=u; }
    for(int i=0;i<2;i++){ __m256 x=_mm256_shuffle_ps(b[i],b[i+2],0x44),u=_mm256_shuffle_ps(s[i],s[i+2],0x44); two(x,u,_mm256_shuffle_ps(b[i],b[i+2],0xEE),_mm256_shuffle_ps(s[i],s[i+2],0xEE)); b[i]=x;s[i]=u; }
    B_=_mm256_shuffle_ps(b[0],b[1],0x88);S_=_mm256_shuffle_ps(s[0],s[1],0x88); two(B_,S_,_mm256_shuffle_ps(b[0],b[1],0xDD),_mm256_shuffle_ps(s[0],s[1],0xDD)); B_=_mm256_permutevar8x32_ps(B_,_mm256_setr_epi32(0,2,1,3,4,6,5,7));S_=_mm256_permutevar8x32_ps(S_,_mm256_setr_epi32(0,2,1,3,4,6,5,7)); }   // results come out as 0 2 1 3 | 4 6 5 7

  // all particles of an event: nearest not-harder neighbour. prepare 8 search windows at once
  void bounds(int l){ Lane&q=L[l]; const float cc3=3*q.CC,rp=float(initial_radius()*S); const __m256i ro=_mm256_set1_epi32(KM); const __m256 rof=_mm256_castsi256_ps(ro),none=_mm256_or_ps(_mm256_andnot_ps(rof,c8(R2u*(1+4*ETA)+2*q.CC)),rof); const __m256i i07=_mm256_setr_epi32(0,1,2,3,4,5,6,7); const int nb=q.nb; const __m256i vrf=_mm256_set1_epi32(q.ns==1?0:int(rp)),vns=_mm256_set1_epi32(q.ns); const float*B=q.B; int*Bi=q.Bi; todo.clear();
    for(int b=0;8*b<q.m;b++){ float*p=q.B+64*b; const int cnt=std::min(8,q.m-8*b); __m256 bv[8],sv[8]; int rb0[8],rn0[8],rb1[8];
      // Compute each particle's own search window. There is no drift before
      // the first merge, so the initial search does not need the slot slack.
      const __m256 yy=_mm256_load_ps(p+fY),y0=c8(q.ymin),ib=c8(g_ib[l]);
      const __m256i ff=_mm256_load_si256((__m256i*)(p+fF)),nbs=_mm256_set1_epi32(nb);
      const __m256i sc=_mm256_srai_epi32(_mm256_load_si256((__m256i*)(p+fC)),16);
      const __m256i left=mulhi(_mm256_sub_epi32(ff,vrf),vns),z=mulhi(_mm256_add_epi32(ff,vrf),vns);
      // Sectors are wider than the window diameter. One endpoint
      // therefore lies in sc, and the other can also lie in sc.
      const __m256i other=_mm256_sub_epi32(_mm256_add_epi32(left,z),sc);
      const __m256i base0=_mm256_mullo_epi32(sc,nbs),base1=_mm256_mullo_epi32(other,nbs);
      const __m256i lo=binof(_mm256_sub_ps(yy,c8(rp)),y0,ib,nbs);
      const __m256i hi=_mm256_add_epi32(binof(_mm256_add_ps(yy,c8(rp)),y0,ib,nbs),_mm256_set1_epi32(1));
      alignas(32) int w0[8],w1[8],w2[8],w3[8];
      _mm256_store_si256((__m256i*)w0,_mm256_add_epi32(base0,lo));
      _mm256_store_si256((__m256i*)w1,_mm256_add_epi32(base0,hi));
      _mm256_store_si256((__m256i*)w2,_mm256_add_epi32(base1,lo));
      _mm256_store_si256((__m256i*)w3,_mm256_add_epi32(base1,hi));
      for(int i=0;i<8;i++){
        if(i>=cnt){ bv[i]=sv[i]=none; rb0[i]=rn0[i]=rb1[i]=0; continue; }
        const __m256 y=c8(p[i+fY]),kn=c8(p[i+fK]*(1-EPSK));
        const __m256i f=_mm256_set1_epi32(Bi[64*b+i+fF]);
        Scan s; s.best=s.sec=none;s.up=_mm256_setzero_ps();s.ri=i07;
        const int a0=q.st[w0[i]]>>3,a1=(q.st[w1[i]]+7)>>3;
        int d0=q.st[w2[i]]>>3,d1=(q.st[w3[i]]+7)>>3;
        clip(a0,a1,d0,d1);
        rb0[i]=a0;rn0[i]=a1-a0;rb1[i]=d0;
        FD(ivec+=a1-a0+d1-d0);
        if(too_wide(a1-a0+d1-d0)){ q.exhaust_budget(); return; }
        const __m256i self=_mm256_set1_epi32(8*(b-a0)+i);
        const float*const ea=B+64*a1,*const pb=B+64*d0,*row=B+64*a0;
        for(int t=a1-a0+d1-d0;t>0;t--){
          vec(s,row,y,f,kn,rof,false,_mm256_castsi256_ps(_mm256_cmpeq_epi32(s.ri,self)));
          row+=64;
          if(row==ea)row=pb;
        }
        bv[i]=s.best;sv[i]=s.sec; }
      __m256 be,se; reduce(bv,sv,be,se); const __m256 no=_mm256_cmp_ps(be,none,_CMP_GE_OQ),g=_mm256_andnot_ps(rof,be),T=_mm256_fmadd_ps(g,c8(AL),c8(cc3)),am=_mm256_andnot_ps(no,_mm256_or_ps(_mm256_cmp_ps(se,T,_CMP_LE_OQ),_mm256_cmp_ps(T,c8(R2u),_CMP_GE_OQ))); const __m256 k=_mm256_load_ps(p+fK),Lo=_mm256_max_ps(_mm256_fmsub_ps(g,c8(1-ETA),c8(q.CC)),_mm256_setzero_ps());
      _mm256_store_ps(p+fN,_mm256_blendv_ps(_mm256_fmadd_ps(g,c8(AN),c8(5*q.CC)),c8(R2u*AN+5*q.CC),no)); const __m256 rn=_mm256_castsi256_ps(_mm256_or_si256(i07,_mm256_set1_epi32((b&1)<<3))); _mm256_store_ps(p+fD,_mm256_blendv_ps(_mm256_or_ps(_mm256_andnot_ps(_mm256_castsi256_ps(_mm256_set1_epi32(DM)),_mm256_mul_ps(k,Lo)),rn),c8(INFF),no));
      alignas(32) int off[8]; _mm256_store_si256((__m256i*)off,_mm256_and_si256(_mm256_castps_si256(be),ro)); const int nm=_mm256_movemask_ps(no),a=_mm256_movemask_ps(am); for(int i=0;i<cnt;i++){ int J=-1; if(!(nm>>i&1)){ const int v=off[i]>>3,t=v<rn0[i]?rb0[i]+v:rb1[i]+v-rn0[i]; J=Bi[64*t+(off[i]&7)+fI]; } Bi[64*b+i+fJ]=J; if(a>>i&1)todo.push_back(64*b+i); }
      for(int i=cnt;i<8;i++){ p[i+fN]=-1;p[i+fD]=INFF; } }
    for(int x:todo) if(q.B[x+fK]>0&&!q.over()){ FD(initslow++); setnone(q,x); slowq(l,x,false); } }
  std::vector<int> todo;

  // ---- minimum of the keys: 16 rows -> L1, 8 of those -> L2, the L2 are scanned ---------------------
  static AI float hmin(__m256 b){ __m128 q=_mm_min_ps(_mm256_castps256_ps128(b),_mm256_extractf128_ps(b,1)); q=_mm_min_ps(q,_mm_movehl_ps(q,q)); return _mm_cvtss_f32(_mm_min_ss(q,_mm_movehdup_ps(q))); }
  static AI float min16(const Lane&q,int b){ const float*p=q.B+128*size_t(b); return hmin(_mm256_min_ps(_mm256_load_ps(p+fD),_mm256_load_ps(p+64+fD))); }
  void minall(Lane&q){ for(int b=0;b<q.nL1;b++)q.L1[b]=min16(q,b); for(int b=q.nL1;b<8*q.nL2;b++)q.L1[b]=INFF; for(int b=0;b<q.nL2;b++)q.L2[b]=hmin(_mm256_load_ps(q.L1+8*b)); for(int b=q.nL2;b<((q.nL2+7)&~7);b++)q.L2[b]=INFF; }
  static AI void upd(Lane&q,int x){ const int b=x>>7; q.L1[b]=min16(q,b); q.L2[b>>3]=hmin(_mm256_load_ps(q.L1+(b&~7))); }
  static AI int le(__m256 a,__m256 b){ return _mm256_movemask_ps(_mm256_cmp_ps(a,b,_CMP_LE_OQ)); }
  AI void select(Lane&q){ const float*L2=q.L2; int c=0,k; float m; __m256 a=_mm256_load_ps(L2); if(__builtin_expect(q.nL2>8,0)){ for(int i=8;i<q.nL2;i+=8)a=_mm256_min_ps(a,_mm256_load_ps(L2+i)); m=hmin(a); for(int i=0;i<q.nL2;i+=8){ const int t=le(_mm256_load_ps(L2+i),c8(m)); if(t){c=i+__builtin_ctz(t);break;} } } else { m=hmin(a); c=__builtin_ctz(le(a,c8(m))|256); }
    if(__builtin_expect(!(m<INFF),0)){ q.live=false; return; } const __m256 v1=_mm256_load_ps(q.L1+8*c); const int b=8*c+__builtin_ctz(le(v1,c8(m))|256); memcpy(&k,&m,4); const int r=k&DM; q.top=128*b+((r&8)<<3)+(r&7); const float*p=q.B+128*size_t(b);
    const float T=m*AD+q.B[q.top+fK]*(3*q.CC); q.tlo=m;q.thi=T; const __m256 tv=c8(T); int n=__builtin_popcount(le(v1,tv)|le(_mm256_load_ps(p+fD),tv)<<8|le(_mm256_load_ps(p+64+fD),tv)<<16); if(q.nL2<=8)n+=__builtin_popcount(le(a,tv)); else for(int i=0;i<q.nL2;i+=8)n+=__builtin_popcount(le(_mm256_load_ps(L2+i),tv)); q.amb=n>3; }

  // ---- exact FP64 parts ----------------------------------------------------------------------------
  struct Kin{double y,f,k;}; static Kin kin(const Event&e,int id){ Kin o; const __m256d p=_mm256_loadu_pd(e.mom(id)); fakt5::FastKinematics()(p,o.y,o.f,o.k); return o; }
  static double dist(const Kin&a,const Kin&b){ double df=std::fabs(a.f-b.f),dy=a.y-b.y; df=std::min(df,kTwoPi-df); return df*df+dy*dy; }
  void setnone(Lane&q,int x){ q.B[x+fN]=R2u*AN+5*q.CC; q.B[x+fD]=INFF; q.Bi[x+fJ]=-1-q.e->nmerge; }
  void setnn(Lane&q,int x,double d,int j){ const float g=float(d*S2); q.B[x+fN]=g*AN+5*q.CC; q.B[x+fD]=dkey(q.B[x+fK]*std::max(g*(1-ETA)-q.CC,0.f),x); q.Bi[x+fJ]=j; }
  __attribute__((noinline)) int exactmin(Lane&q){ FD(exactmin++); q.work+=1+q.nL1/4; const __m256 tv=c8(q.thi); double best=INF; int bid=1<<30,bx=q.top; for(int b=0;b<q.nL1;b++){ if(!(q.L1[b]<=q.thi))continue; const float*p=q.B+128*b; int k=le(_mm256_load_ps(p+fD),tv)|le(_mm256_load_ps(p+64+fD),tv)<<8; while(k){ const int r=__builtin_ctz(k); k&=k-1; q.work++; const int x=128*b+((r&8)<<3)+(r&7),i=q.Bi[x+fI],j=q.Bi[x+fJ]; const Kin a=kin(*q.e,i),e=kin(*q.e,j); const double d=std::min(a.k,e.k)*dist(a,e); if(d<best||(d==best&&i<bid)){best=d;bid=i;bx=x;} } } return bx; }
  bool expired(const Lane&q,int x)const{ if(q.Bi[x+fJ]>=0)return false; const float dj=q.B[x+fK]*R2u; if(q.Tm<dj*(1-2*EPSK))return false; const Event&e=*q.e; const int id=q.Bi[x+fI]; double Dj=-1; for(int s=-1-q.Bi[x+fJ];s<e.nmerge;s++){ if(q.dlo[s]>dj*(1+2*EPSK))return true; if(q.dhi[s]>=dj*(1-2*EPSK)){ if(Dj<0)Dj=kin(e,id).k*R2; const Kin a=kin(e,e.pair[s].a),b=kin(e,e.pair[s].b); if(std::min(a.k,b.k)*dist(a,b)>Dj*(1+1e-15))return true; } } return false; }
  // the runs of blocks that hold everything within R of (y,f)
  int runs(int l,float y,int f,int*a,int*z)const{ const Lane&q=L[l]; const int nb=q.nb; const float u=(y-g_rp[l]-q.ymin)*g_ib[l],v=(y+g_rp[l]-q.ymin)*g_ib[l]; const int w0=u>0?std::min(int(u),nb-1):0,w1=v>0?std::min(int(v),nb-1):0; const unsigned rf=g_rf[l]; const int s0=int((uint64_t(unsigned(f)-rf)*q.ns)>>32),s1=int((uint64_t(unsigned(f)+rf)*q.ns)>>32); int k=0; a[k]=q.st[s0*nb+w0]>>3;z[k++]=(q.st[s0*nb+w1+1]+7)>>3; if(s1!=s0){ a[k]=q.st[s1*nb+w0]>>3;z[k++]=(q.st[s1*nb+w1+1]+7)>>3; } if(q.novf){ a[k]=q.ob;z[k++]=q.ob+OVB; } return k; }
  // FP64 neighbour search for the jet in slot qx, which has no neighbour yet; also announcements and overtaken beam steps
  __attribute__((noinline)) void slowq(int l,int qx,bool announce){ FD(slowq++); Lane&q=L[l]; const Event&e=*q.e; float*B=q.B; int*Bi=q.Bi; const int qid=Bi[qx+fI]; const Kin Q=kin(e,qid); const float qy=B[qx+fY],kn=B[qx+fK]*(1-EPSK); const int qf=Bi[qx+fF]; int a[3],z[3]; const int nr=runs(l,qy,qf,a,z);

    // The double-precision tie break is sparse. Filter eight rows at a time
    // with the same single-precision expression used by the main search.
    const __m256 y=c8(qy),kmin=c8(kn);
    const __m256i f=_mm256_set1_epi32(qf);
    auto dist8=[&](const float *p){
      const __m256 dy=_mm256_sub_ps(_mm256_load_ps(p+fY),y);
      const __m256 df=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_load_si256((const __m256i*)(p+fF)),f));
      return _mm256_fmadd_ps(df,df,_mm256_mul_ps(dy,dy));
    };
    for(;;){
      q.work++;
      __m256 mins=c8(INFF);
      for(int k=0;k<nr;k++)for(int t=a[k];t<z[k];t++){
        const float*p=B+64*t;
        __m256 skip=_mm256_cmp_ps(_mm256_load_ps(p+fK),kmin,_CMP_LT_OQ);
        if(t==(qx>>6))skip=_mm256_or_ps(skip,one(qx&7));
        mins=_mm256_min_ps(_mm256_or_ps(dist8(p),skip),mins);
      }
      const __m256 T=c8(std::min(hmin(mins)*AL+3*q.CC,R2u*AL+3*q.CC));
      double best=INF; int bid=-1; bool again=false;
      for(int k=0;k<nr&&!again;k++)for(int t=a[k];t<z[k]&&!again;t++){
        const float*p=B+64*t;
        const __m256 d3=dist8(p),kt=_mm256_load_ps(p+fK);
        const __m256 hard=_mm256_cmp_ps(kt,kmin,_CMP_LT_OQ);
        const int candidates=_mm256_movemask_ps(_mm256_andnot_ps(hard,_mm256_cmp_ps(d3,T,_CMP_LE_OQ)));
        const int announce_mask=announce?_mm256_movemask_ps(_mm256_and_ps(hard,_mm256_cmp_ps(d3,_mm256_load_ps(p+fN),_CMP_LT_OQ))):0;
        int mask=candidates|announce_mask;
        while(mask){
          const int r=__builtin_ctz(mask),x=64*t+r;
          mask&=mask-1;
          if(x==qx||!(B[x+fK]>0))continue;
          bool nn=(candidates>>r)&1,an=(announce_mask>>r)&1;
          q.work++;
          const int i=Bi[x+fI];
          const Kin o=kin(e,i);
          const double d=dist(o,Q);
          nn=nn&&d<R2;
          if(an){
            const int j=Bi[x+fJ];
            an=d<(j<0?R2:dist(o,kin(e,j)));
          }
          if(!nn&&!an)continue;
          // Update changed leaves here. The caller handles qx and the
          // removed partner, so no full minimum-tree rebuild is necessary.
          if(expired(q,x)){
            FD(expired++);
            q.pos[i]=-1; B[x+fK]=0; B[x+fN]=-1; B[x+fD]=INFF;
            upd(q,x);
            q.alive--; again=true; break;
          }
          if(an){ FD(ann++); setnn(q,x,d,qid); upd(q,x); }
          if(nn){
            const double v=std::min(o.k,Q.k)*d;
            if(v<best||(v==best&&i<bid)){best=v;bid=i;}
          }
        }
      }
      if(again)continue;
      if(bid>=0)setnn(q,qx,dist(kin(e,bid),Q),bid);
      return;
    }
  }

  // ---- one event alone: the same rows and decisions, arranged for latency ---------------------------
  // The minimum of all OTHER keys is found while the kinematics and the search of the new jet run; the new key then only
  // has to be compared with it.
  static AI void put(Lane&q,int x,__m256 kd){ float*a=q.L1+(x>>7&~7),*b=q.L2+(x>>10&~7); const __m256 inf=c8(INFF); _mm256_store_ps(a,_mm256_min_ps(_mm256_load_ps(a),_mm256_blendv_ps(inf,kd,one(x>>7&7)))); _mm256_store_ps(b,_mm256_min_ps(_mm256_load_ps(b),_mm256_blendv_ps(inf,kd,one(x>>10&7)))); }
  static AI void drop(Lane&q,int x){ float*d=q.B+(x&~63)+fD,*a=q.L1+(x>>7&~7),*b=q.L2+(x>>10&~7); const __m256 v=_mm256_blendv_ps(_mm256_load_ps(d),c8(INFF),one(x&7)); _mm256_store_ps(d,v); const __m256 u=_mm256_blendv_ps(_mm256_load_ps(a),bmin(_mm256_min_ps(v,_mm256_load_ps(q.B+((x&~63)^64)+fD))),one(x>>7&7)); _mm256_store_ps(a,u); _mm256_store_ps(b,_mm256_blendv_ps(_mm256_load_ps(b),bmin(u),one(x>>10&7))); }
  static AI __m256 bmin(__m256 b){ b=_mm256_min_ps(b,_mm256_permute2f128_ps(b,b,1)); b=_mm256_min_ps(b,_mm256_permute_ps(b,0x4E)); return _mm256_min_ps(b,_mm256_permute_ps(b,0xB1)); }
  __attribute__((noinline)) void loop1(int l){ Lane&q=L[l]; Event&e=*q.e; float*const B=q.B; int*const Bi=q.Bi; const __m256i ro=_mm256_set1_epi32(KM),i07=_mm256_setr_epi32(0,1,2,3,4,5,6,7); const __m256 rof=_mm256_castsi256_ps(ro),inf=c8(INFF); const float cc=q.CC; const __m256 none=_mm256_or_ps(_mm256_andnot_ps(rof,c8(R2u*(1+4*ETA)+2*cc)),rof); const float nonef=_mm256_cvtss_f32(none);
    geo: const int*const st=q.st; const float y0=q.ymin,ib=g_ib[l],rp=g_rp[l],bw=q.bw,ty=q.ty; const int nb=q.nb; const unsigned ns=q.ns,rf=g_rf[l],lim=g_lim[l];
    while(q.live){ if(__builtin_expect(q.over(),0)){ redo_slow(e,e.in); q.live=false; return; } FD(steps++);FD(queries++); const int x0=__builtin_expect(q.amb,0)?exactmin(q):q.top; const int i=Bi[x0+fI],j=Bi[x0+fJ],xj=q.pos[j]; int x1=x0,id=i; __m256d p=_mm256_loadu_pd(e.mom(i)); bool mg=false;
      if(__builtin_expect(xj>=0,1)){ const int s=e.nmerge++; id=q.nid++; p=_mm256_add_pd(p,_mm256_loadu_pd(e.mom(j))); _mm256_store_pd(e.M+4*size_t(s),p); e.pair[s]={i,j}; q.dlo[s]=q.tlo;q.dhi[s]=q.thi;q.Tm=std::max(q.Tm,q.thi); q.pos[i]=q.pos[j]=-1; mg=true; q.alive--; x1=xj; B[xj+fK]=0;B[xj+fN]=-1; drop(q,xj); } else FD(research++);
      B[x0+fK]=0;B[x0+fN]=-1; drop(q,x0); const int co=Bi[x0+fC];
      bool reselect=true;
      next_seed:
      const __m128 v=faktc::lc(p); __m256 vy,vk; __m256i vf; { const __m256 V=_mm256_broadcast_ps(&v),u=_mm256_permute_ps(V,0xAA),w=_mm256_permute_ps(V,0xFF); faktc::kin32(_mm256_permute_ps(V,0x00),_mm256_permute_ps(V,0x55),_mm256_max_ps(u,w),_mm256_min_ps(u,w),_mm256_cmp_ps(u,w,_CMP_GT_OQ),vy,vf,vk); }
      if(reselect)select(q); const bool rest=q.live,ramb=q.amb; const float rm=rest?q.tlo:INFF,rthi=q.thi; const int rtop=q.top; q.live=true;
      const float y=_mm256_cvtss_f32(vy),k=_mm256_cvtss_f32(vk); const unsigned f=_mm_cvtsi128_si32(_mm256_castsi256_si128(vf)); const auto bin=[&](float a)__attribute__((always_inline)){ return std::max(0,std::min(int(a),nb-1)); }; const int w0=bin((y-rp-y0)*ib),w1=bin((y+rp-y0)*ib); const int s0=int((uint64_t(f-rf)*ns)>>32),s1=int((uint64_t(f+rf)*ns)>>32),cn=int((uint64_t(f)*ns)>>32)<<16|bin((y-y0)*ib);
      const __m256 kn=_mm256_mul_ps(vk,c8(1-EPSK)); Scan s; s.best=s.sec=none;s.up=_mm256_setzero_ps();s.ri=i07; const int a0=st[s0*nb+w0]>>3,a1=(st[s0*nb+w1+1]+7)>>3; int b0=st[s1*nb+w0]>>3,b1=(st[s1*nb+w1+1]+7)>>3; clip(a0,a1,b0,b1);
      if(too_wide(a1-a0+b1-b0+(q.novf?OVB:0))){ redo_slow(e,e.in); q.live=false; return; }
      runs2(s,B,a0,a1,b0,b1,vy,vf,kn,rof); if(q.novf)for(int t=q.ob;t<q.ob+OVB;t++)vec(s,B+64*size_t(t),vy,vf,kn,rof,true,inf); FD(vec+=a1-a0+b1-b0+(q.novf?OVB:0));
      const __m256 bb=bmin(s.best); const float be=_mm256_cvtss_f32(bb),se=_mm256_cvtss_f32(bmin(_mm256_blendv_ps(s.best,s.sec,_mm256_cmp_ps(s.best,bb,_CMP_EQ_OQ)))); bool sl=mg&&_mm256_movemask_ps(s.up); int J=-1-e.nmerge; float N=R2u*AN+5*cc,D=INFF; int bits; memcpy(&bits,&be,4);
      if(be<nonef){ const int t=(bits&KM)>>3; bits&=~KM; float g; memcpy(&g,&bits,4); const float T=g*AL+3*cc; sl|=se<=T||T>=R2u; const int na=a1-a0,nbk=b1-b0; const int w=64*(t<na?a0+t:t<na+nbk?b0+t-na:q.ob+t-na-nbk)+(_mm_cvtsi128_si32(_mm_castps_si128(_mm256_castps256_ps128(bb)))&7); J=Bi[w+fI]; sl|=q.Tm>=B[w+fK]*(R2u*(1-2*EPSK))&&Bi[w+fJ]<0; N=g*AN+5*cc; D=k*std::max(g*(1-ETA)-cc,0.f); }
      // If the seed's upper bound beats every other lower bound, the
      // next merge is known. Keep its four-vector in registers until a
      // different winner, an ambiguity, or a tile rebuild ends the chain.
      if(!sl && J>=0 && q.alive>=q.rebuild_at){
        const float lo=dkey(D,x0),hi=lo*AD+k*(3*cc);
        if(hi<rm){
          FD(steps++); FD(queries++);
          const int partner=q.pos[J],step=e.nmerge++;
          e.pair[step]={id,J}; q.dlo[step]=lo; q.dhi[step]=hi;
          q.Tm=std::max(q.Tm,hi);
          p=_mm256_add_pd(p,_mm256_loadu_pd(e.mom(J)));
          _mm256_store_pd(e.M+4*size_t(step),p);
          q.pos[id]=q.pos[J]=-1;
          id=q.nid++; mg=true; --q.alive; x1=partner;
          B[partner+fK]=0; B[partner+fN]=-1;
          // Removing a nonwinner cannot lower the minimum or introduce
          // ambiguity. A retained ambiguity only causes extra exact work.
          reselect=rest && rtop==partner;
          q.live=rest;
          const float old=B[partner+fD];
          B[partner+fD]=INFF;
          if(old<INFF && old==q.L1[partner>>7]) upd(q,partner);
          goto next_seed;
        }
      }
      int x=x0; if(__builtin_expect(co!=cn,0)){ const int b=co&0xffff,w=co>>16; const float lo=y0+b*bw; if(!((b==0||y>=lo-ty)&(b==nb-1||y<=lo+bw+ty)&(f-(unsigned(w)*q.secw-q.tf)<=lim)))co_place(q,cn,y,int(f),x,x1); }
      B[x+fY]=y;Bi[x+fF]=int(f);B[x+fK]=k;Bi[x+fI]=id;B[x+fN]=N;Bi[x+fJ]=J;q.pos[id]=x; D=dkey(D,x); const __m256 kd=c8(D); { float*d=B+(x&~63)+fD; _mm256_store_ps(d,_mm256_blendv_ps(_mm256_load_ps(d),kd,one(x&7))); }
      if(__builtin_expect(sl||q.alive<q.rebuild_at,0)){ if(sl){ setnone(q,x); slowq(l,x,mg); upd(q,x); } if(q.alive<q.rebuild_at){ rebuild(l); select(q); goto geo; } select(q); continue; }
      put(q,x,kd); const float dthi=D*AD+k*(3*cc); const long nw=-long(D<rm); q.top=int((x&nw)|(rtop&~nw)); q.tlo=std::min(D,rm); q.thi=_mm_cvtss_f32(_mm_blendv_ps(_mm_set_ss(rthi),_mm_set_ss(dthi),_mm_cmplt_ss(_mm_set_ss(D),_mm_set_ss(rm)))); q.amb=int((rm<=dthi)&nw)|int((ramb|(D<=rthi))&~nw); q.live=q.tlo<INFF; }
    finish(e); }
  void co_place(Lane&q,int cn,float y,int f,int&x,int x1){ const int c=place(q,cn,y,f,x,x1); q.Bi[x+fC]=c; }

  // ---- main loop -----------------------------------------------------------------------------------
  void loop(){ alignas(32) __m128 v[8]; const __m128 idle=_mm_setr_ps(1,0,1,1); int x0[8],x1[8],id[8]; bool mg[8]; const __m256i ro=_mm256_set1_epi32(KM),i07=_mm256_setr_epi32(0,1,2,3,4,5,6,7); const __m256 rof=_mm256_castsi256_ps(ro),inf=c8(INFF); alignas(32) float ya[8],ka[8],ga[8],aN[8],aD[8]; alignas(32) int fa[8],w0[8],w1[8],s0[8],s1[8],cn[8],oa[8],co8[8]={0}; __m256 bv[8],sv[8]; int rb0[8],rb1[8],rn0[8],rn1[8]; 
    for(int l=0;l<8;l++)if(!L[l].live)park(l);
    for(;;){ FD(steps++); int any=0;
      /*A*/ for(int l=0;l<8;l++){ Lane&q=L[l]; if(__builtin_expect(!q.live,0)){ v[l]=idle; continue; } any=1; FD(queries++); Event&e=*q.e; const int x=__builtin_expect(q.amb,0)?exactmin(q):q.top; float*B=q.B; int*Bi=q.Bi; const int i=Bi[x+fI],j=Bi[x+fJ],xj=q.pos[j]; const __m256d a=_mm256_loadu_pd(e.mom(i)); x0[l]=x;
        if(__builtin_expect(xj<0,0)){ FD(research++); mg[l]=false; id[l]=i; x1[l]=x; v[l]=faktc::lc(a); }
        else { const int s=e.nmerge++,nid=q.nid++; const __m256d p=_mm256_add_pd(a,_mm256_loadu_pd(e.mom(j))); _mm256_store_pd(e.M+4*size_t(s),p); v[l]=faktc::lc(p); e.pair[s]={i,j}; q.dlo[s]=q.tlo;q.dhi[s]=q.thi;q.Tm=std::max(q.Tm,q.thi); q.pos[i]=q.pos[j]=-1; mg[l]=true; id[l]=nid; q.alive--; x1[l]=xj; B[xj+fK]=0;B[xj+fN]=-1;B[xj+fD]=INFF; }
        co8[l]=Bi[x+fC]; B[x+fK]=0;B[x+fN]=-1;B[x+fD]=INFF; }
      if(!any)break;
      // kinematics and search windows
      /*B*/ __m256 y,k; __m256i f; faktc::kin8(v,y,f,k); _mm256_store_ps(ya,y);_mm256_store_ps(ka,k);_mm256_store_si256((__m256i*)fa,f); const __m256 y0=_mm256_load_ps(g_y0),ib=_mm256_load_ps(g_ib),rp=_mm256_load_ps(g_rp),cc=_mm256_load_ps(g_cc),cc3=_mm256_mul_ps(cc,c8(3)); const __m256i nb=_mm256_load_si256((__m256i*)g_nb),ns=_mm256_load_si256((__m256i*)g_ns),rf=_mm256_load_si256((__m256i*)g_rf);
      { const __m256i a=mulhi(_mm256_sub_epi32(f,rf),ns),b=mulhi(_mm256_add_epi32(f,rf),ns),c=mulhi(f,ns),ta=_mm256_mullo_epi32(a,nb),tb=_mm256_mullo_epi32(b,nb),lo=binof(_mm256_sub_ps(y,rp),y0,ib,nb),hi=_mm256_add_epi32(binof(_mm256_add_ps(y,rp),y0,ib,nb),_mm256_set1_epi32(1)); _mm256_store_si256((__m256i*)w0,_mm256_add_epi32(ta,lo));_mm256_store_si256((__m256i*)w1,_mm256_add_epi32(ta,hi)); _mm256_store_si256((__m256i*)s0,_mm256_add_epi32(tb,lo));_mm256_store_si256((__m256i*)s1,_mm256_add_epi32(tb,hi)); _mm256_store_si256((__m256i*)cn,_mm256_or_si256(_mm256_slli_epi32(c,16),binof(y,y0,ib,nb))); }
      int fit; { const __m256i co=_mm256_load_si256((__m256i*)co8),b=_mm256_and_si256(co,_mm256_set1_epi32(0xffff)),w=_mm256_srai_epi32(co,16); const __m256 bw=_mm256_load_ps(g_bw),ty=_mm256_load_ps(g_ty),lo=_mm256_fmadd_ps(_mm256_cvtepi32_ps(b),bw,y0); const __m256i u=_mm256_add_epi32(_mm256_sub_epi32(f,_mm256_mullo_epi32(w,_mm256_load_si256((__m256i*)g_sw))),_mm256_load_si256((__m256i*)g_tf)),lim=_mm256_load_si256((__m256i*)g_lim);
        const __m256 a=_mm256_or_ps(_mm256_cmp_ps(_mm256_sub_ps(lo,ty),y,_CMP_LE_OQ),_mm256_castsi256_ps(_mm256_cmpeq_epi32(b,_mm256_setzero_si256()))),z=_mm256_or_ps(_mm256_cmp_ps(_mm256_add_ps(lo,_mm256_add_ps(bw,ty)),y,_CMP_GE_OQ),_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_add_epi32(b,_mm256_set1_epi32(1)),nb))); fit=_mm256_movemask_ps(_mm256_and_ps(_mm256_and_ps(a,z),_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(u,lim),lim)))); }
      for(int l=0;l<8;l++){ const Lane&q=L[l]; const int*st=q.st; if(!q.live)continue; const char*p=(const char*)(q.B+64*size_t(st[w0[l]]>>3)); _mm_prefetch(p,_MM_HINT_T0);_mm_prefetch(p+64,_MM_HINT_T0);_mm_prefetch(p+256,_MM_HINT_T0);_mm_prefetch(p+320,_MM_HINT_T0); }
      const __m256 kn8=_mm256_mul_ps(k,c8(1-EPSK)),nb8=_mm256_fmadd_ps(cc,c8(2),c8(R2u*(1+4*ETA))),none=_mm256_or_ps(_mm256_andnot_ps(rof,nb8),rof); alignas(32) float kna[8],noa[8]; _mm256_store_ps(kna,kn8);_mm256_store_ps(noa,none); int up=0;
      for(int l=0;l<8;l++){ Lane&q=L[l]; const __m256 no=_mm256_broadcast_ss(noa+l); if(__builtin_expect(!q.live,0)){ bv[l]=sv[l]=no; continue; } const int*st=q.st; const float*B=q.B; const __m256 vy=_mm256_broadcast_ss(ya+l),kn=_mm256_broadcast_ss(kna+l); const __m256i vf=_mm256_set1_epi32(fa[l]); Scan s; s.best=s.sec=no;s.up=_mm256_setzero_ps();s.ri=i07;
        const int a0=st[w0[l]]>>3,a1=(st[w1[l]]+7)>>3; int b0=st[s0[l]]>>3,b1=(st[s1[l]]+7)>>3; clip(a0,a1,b0,b1);
        if(too_wide(a1-a0+b1-b0+(q.novf?OVB:0))){ q.exhaust_budget(); bv[l]=sv[l]=no; continue; }
        runs2(s,B,a0,a1,b0,b1,vy,vf,kn,rof); rb0[l]=a0;rn0[l]=a1-a0;rb1[l]=b0;rn1[l]=b1-b0; FD(vec+=a1-a0+b1-b0);
        if(q.novf){ for(int t=q.ob;t<q.ob+OVB;t++)vec(s,B+64*size_t(t),vy,vf,kn,rof,true,inf); FD(vec+=OVB); }
        bv[l]=s.best;sv[l]=s.sec; up|=(_mm256_movemask_ps(s.up)!=0&&mg[l])<<l; }
      // decisions, 8 events at once
      /*D*/ __m256 be,se; reduce(bv,sv,be,se); const __m256 nn=_mm256_cmp_ps(be,none,_CMP_GE_OQ),g=_mm256_andnot_ps(rof,be),T=_mm256_fmadd_ps(g,c8(AL),cc3); const int nom=_mm256_movemask_ps(nn); int slow=up|(_mm256_movemask_ps(_mm256_or_ps(_mm256_cmp_ps(se,T,_CMP_LE_OQ),_mm256_cmp_ps(T,c8(R2u),_CMP_GE_OQ)))&~nom);
      const __m256 cc5=_mm256_mul_ps(cc,c8(5)),Lo=_mm256_max_ps(_mm256_fmsub_ps(g,c8(1-ETA),cc),_mm256_setzero_ps()); _mm256_store_ps(aN,_mm256_blendv_ps(_mm256_fmadd_ps(g,c8(AN),cc5),_mm256_add_ps(cc5,c8(R2u*AN)),nn)); _mm256_store_ps(aD,_mm256_blendv_ps(_mm256_andnot_ps(_mm256_castsi256_ps(_mm256_set1_epi32(DM)),_mm256_mul_ps(k,Lo)),inf,nn)); _mm256_store_si256((__m256i*)oa,_mm256_and_si256(_mm256_castps_si256(be),ro)); (void)ga;
      // write the 8 new jets; the rare cases (move, slow search, rebuild) are dealt with here, one event at a time
      for(int l=0;l<8;l++){ Lane&q=L[l]; if(__builtin_expect(!q.live,0)){x0[l]=x1[l]=0;continue;} float*B=q.B; int*Bi=q.Bi; int J=-1-q.e->nmerge; bool sl=slow>>l&1; if(!(nom>>l&1)){ const int o=oa[l],t=o>>3; const int b=t<rn0[l]?rb0[l]+t:t<rn0[l]+rn1[l]?rb1[l]+t-rn0[l]:q.ob+t-rn0[l]-rn1[l]; const int w=64*b+(o&7); J=Bi[w+fI]; sl|=q.Tm>=B[w+fK]*(R2u*(1-2*EPSK))&&Bi[w+fJ]<0; }
        int x=x0[l]; if(__builtin_expect(!(fit>>l&1),0)){ const int c=place(q,cn[l],ya[l],fa[l],x,x1[l]); Bi[x+fC]=c; if(x!=x0[l]&&x!=x1[l])upd(q,x0[l]); else if(x!=x0[l])x1[l]=x0[l]; x0[l]=x; } const int i=id[l]; B[x+fY]=ya[l];Bi[x+fF]=fa[l];B[x+fK]=ka[l];Bi[x+fI]=i;q.pos[i]=x; B[x+fN]=aN[l];Bi[x+fJ]=J;
        { int kb; memcpy(&kb,aD+l,4); kb=J<0?kb:kb|((x>>3)&8)|(x&7); float*d=B+(x&~63)+fD; _mm256_store_ps(d,_mm256_blendv_ps(_mm256_load_ps(d),_mm256_castsi256_ps(_mm256_set1_epi32(kb)),one(x&7))); }
        if(__builtin_expect(sl,0)){ setnone(q,x); slowq(l,x,mg[l]); }
        if(__builtin_expect(q.alive<q.rebuild_at,0)){ rebuild(l); x0[l]=x1[l]=0; } }
      // minimum structure of the 8 events, one level at a time: whole vectors only, reduced together
      __m256 V[8],W[8]; alignas(32) float m0[8],m1[8]; for(int l=0;l<8;l++){ const Lane&q=L[l]; const float*a=q.B+(x0[l]&~127)+fD,*b=q.B+(x1[l]&~127)+fD; V[l]=_mm256_min_ps(_mm256_load_ps(a),_mm256_load_ps(a+64)); W[l]=_mm256_min_ps(_mm256_load_ps(b),_mm256_load_ps(b+64)); } _mm256_store_ps(m0,hmin8(V));_mm256_store_ps(m1,hmin8(W));
      for(int l=0;l<8;l++){ float*a=L[l].L1+(x0[l]>>7&~7),*b=L[l].L1+(x1[l]>>7&~7); V[l]=_mm256_blendv_ps(_mm256_load_ps(a),_mm256_broadcast_ss(m0+l),one(x0[l]>>7&7)); _mm256_store_ps(a,V[l]); W[l]=_mm256_blendv_ps(_mm256_load_ps(b),_mm256_broadcast_ss(m1+l),one(x1[l]>>7&7)); _mm256_store_ps(b,W[l]); } _mm256_store_ps(m0,hmin8(V));_mm256_store_ps(m1,hmin8(W));
      int big=0; for(int l=0;l<8;l++){ float*a=L[l].L2; const int g0=x0[l]>>10,g1=x1[l]>>10; if(__builtin_expect(L[l].nL2>8,0)){ big|=1<<l; a[g0]=m0[l];a[g1]=m1[l]; V[l]=inf; continue; } const __m256 v=_mm256_blendv_ps(_mm256_blendv_ps(_mm256_load_ps(a),_mm256_broadcast_ss(m0+l),one(g0)),_mm256_broadcast_ss(m1+l),one(g1)); _mm256_store_ps(a,v); V[l]=v; }
      const __m256 M=hmin8(V); _mm256_store_ps(m0,M); const int none8=_mm256_movemask_ps(_mm256_cmp_ps(M,inf,_CMP_GE_OQ));
      int on=0,over=0; for(int l=0;l<8;l++){ on|=int(L[l].live)<<l; over|=int(L[l].live&&L[l].over())<<l; } if(__builtin_expect(((none8&on)|over)==0,1)){ int bt[8]; const float*pt[8]; __m256 X[8]; alignas(32) float kt[8]; for(int l=0;l<8;l++){ const __m256 m=_mm256_broadcast_ss(m0+l); const int c=__builtin_ctz(_mm256_movemask_ps(_mm256_cmp_ps(V[l],m,_CMP_EQ_OQ))); X[l]=_mm256_load_ps(L[l].L1+8*c); const int b=8*c+__builtin_ctz(_mm256_movemask_ps(_mm256_cmp_ps(X[l],m,_CMP_EQ_OQ))); int k; memcpy(&k,m0+l,4); bt[l]=128*b+((k&8)<<3)+(k&7); pt[l]=L[l].B+128*size_t(b)+fD; kt[l]=L[l].B[bt[l]+fK]; }
        alignas(32) float th[8]; _mm256_store_ps(th,_mm256_fmadd_ps(M,c8(AD),_mm256_mul_ps(_mm256_load_ps(kt),cc3)));      // everything that could be the true minimum lies below this
        for(int l=0;l<8;l++){ Lane&q=L[l]; const __m256 t=_mm256_broadcast_ss(th+l); q.top=bt[l];q.tlo=m0[l];q.thi=th[l]; const __m256i u=_mm256_packs_epi32(lei(V[l],t),lei(X[l],t)),w=_mm256_packs_epi32(lei(_mm256_load_ps(pt[l]),t),lei(_mm256_load_ps(pt[l]+64),t)); q.amb=__builtin_popcount(unsigned(_mm256_movemask_epi8(_mm256_packs_epi16(u,w))))>3; if(q.live){ const int j=q.Bi[q.top+fJ]; _mm_prefetch((const char*)q.e->mom(q.Bi[q.top+fI]),_MM_HINT_T0); _mm_prefetch((const char*)q.e->mom(j),_MM_HINT_T0); _mm_prefetch((const char*)(q.pos+j),_MM_HINT_T0); } } }
      else for(int l=0;l<8;l++){ Lane&q=L[l]; if(!q.live)continue; if(over>>l&1){ redo_slow(*q.e,q.e->in); if(!start_lane(l))park(l); continue; } select(q); if(!q.live){ finish(*q.e); if(!start_lane(l))park(l); } } /*E*/ } }
  static AI __m256i lei(__m256 a,__m256 b){ return _mm256_castps_si256(_mm256_cmp_ps(a,b,_CMP_LE_OQ)); }
  static AI __m256 one(int i){ alignas(64) static const int t[16]={0,0,0,0,0,0,0,-1,0,0,0,0,0,0,0,0}; return _mm256_loadu_ps((const float*)t+7-i); }
  static AI __m256 hmin8(const __m256*w){ __m256 v[4]; for(int i=0;i<4;i++)v[i]=_mm256_min_ps(_mm256_permute2f128_ps(w[i],w[i+4],0x20),_mm256_permute2f128_ps(w[i],w[i+4],0x31)); for(int i=0;i<2;i++)v[i]=_mm256_min_ps(_mm256_shuffle_ps(v[i],v[i+2],0x44),_mm256_shuffle_ps(v[i],v[i+2],0xEE)); return _mm256_permutevar8x32_ps(_mm256_min_ps(_mm256_shuffle_ps(v[0],v[1],0x88),_mm256_shuffle_ps(v[0],v[1],0xDD)),_mm256_setr_epi32(0,2,1,3,4,6,5,7)); }
  // a lane without an event: every load of the vector code hits harmless rows
  void park(int l){ Lane&q=L[l]; q.live=false; q.Bf.need(128);q.L1.need(8);q.L2.need(8);q.B=q.Bf;q.Bi=(int*)q.B;q.m=q.n=0;q.nL1=q.nL2=1;q.nB=2;q.ob=0;q.novf=0;q.nb=1; blankblock(q,0);blankblock(q,1); _mm256_store_ps(q.L1,c8(INFF));_mm256_store_ps(q.L2,c8(INFF)); g_y0[l]=g_ib[l]=g_rp[l]=g_cc[l]=g_bw[l]=g_ty[l]=0; g_nb[l]=g_ns[l]=1; g_rf[l]=g_sw[l]=g_tf[l]=g_lim[l]=0; }
  // the jet belongs to bin c but its slot x lies in another one: stay if close enough, else take the partner's slot, else a hole, else overflow
  int place(Lane&q,int c,float y,int f,int&x,int xj){ FD(moved++); auto fits=[&](int s){ const int cc=q.Bi[s+fC]; if(s>=64*q.ob||cc==c)return true; const int w=cc>>16,b=cc&0xffff; const float lo=q.ymin+b*q.bw; if(!((b==0||y>=lo-q.ty)&&(b==q.nb-1||y<=lo+q.bw+q.ty)))return false; return q.ns==1||unsigned(f)-(unsigned(w)*q.secw-q.tf)<=q.secw+2*q.tf; };
    if(fits(x))return x<64*q.ob?q.Bi[x+fC]:c; if(fits(xj)){ x=xj; return x<64*q.ob?q.Bi[x+fC]:c; } const int cl=(c>>16)*q.nb+(c&0xffff); for(int r=q.st[cl];r<q.st[cl+1];r++){ const int s=slot(r); if(!(q.B[s+fK]>0)){ x=s; return c; } } FD(over++); if(q.novf>=8*OVB-1)q.rebuild_at=1<<30; x=slot(8*q.ob+q.novf++); return c; }
  static void finish(Event&e){ const int t=e.n+e.nmerge; int*lab=e.label; memset(lab,-1,4*size_t(t)); int nj=0; const Merge2*h=e.pair; for(int s=e.nmerge-1,id=t-1;s>=0;s--,id--){ int q=lab[id]; if(q<0){ q=nj; e.jet_id[nj++]=id; } lab[id]=q; lab[h[s].a]=q; lab[h[s].b]=q; } for(int i=0;i<e.n;i++) if(lab[i]<0){ lab[i]=nj; e.jet_id[nj++]=i; } e.njets=nj; }
public:
  void history(int l,double R,std::vector<Merge>&out)const{ const Event&e=ev[l]; const double r2=R*R,i2=1/r2; std::vector<Merge> h(e.nmerge); std::vector<Kin> k(e.n+e.nmerge); for(size_t i=0;i<k.size();i++)k[i]=kin(e,i); for(int s=0;s<e.nmerge;s++){ int a=e.pair[s].a,b=e.pair[s].b; h[s]={a,b,std::min(k[a].k,k[b].k)*dist(k[a],k[b])*i2}; }
    out.clear(); std::vector<int> made(e.n+e.nmerge,0); for(int s=0;s<e.nmerge;s++)made[e.n+s]=s+1; std::vector<std::pair<double,int>> pend; std::vector<std::vector<int>> at(e.nmerge+1); for(int j=0;j<e.njets;j++) at[made[e.jet_id[j]]].push_back(e.jet_id[j]); auto cmp=[](const std::pair<double,int>&a,const std::pair<double,int>&b){return a>b;}; 
    for(int s=0;s<=e.nmerge;s++){ for(int id:at[s]){pend.push_back({k[id].k*r2,id});std::push_heap(pend.begin(),pend.end(),cmp);} const double lim=s<e.nmerge?h[s].dij*r2:INF; while(!pend.empty()&&(s==e.nmerge||pend[0].first<lim)){ out.push_back({pend[0].second,-1,pend[0].first/r2}); std::pop_heap(pend.begin(),pend.end(),cmp); pend.pop_back(); } if(s<e.nmerge)out.push_back(h[s]); } }
};
typedef Batch Batch8;
#undef AI
}
