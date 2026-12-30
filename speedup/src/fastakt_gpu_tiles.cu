// anti-kT on the GPU for large events (N of a few hundred to 5000): tiles, rows in global memory, WID lanes per event.
// Same arithmetic and same certificates as fastakt_gpu_kernel.cu. A step reads the 3x3 neighbourhood of the new jet and
// one block of 32 rows; only block minima and the tile table live in shared memory, so ~20 events run per SMM.
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned long long u64;
#define ALL 0xffffffffu
#ifndef WID                              // lanes per event: 8, 16 or 32. Several events share a warp and with it the scalar work
#define WID 8
#endif
#define L_ (threadIdx.x&(WID-1))         // lane within the event
#define G0 (threadIdx.x&31&~(WID-1))     // first lane of the event
#define GM (WID==32?ALL:(((1u<<(WID&31))-1)<<G0))
#define GSH ((WID)/2)
__device__ __forceinline__ unsigned ballot_(bool p){ return (__ballot_sync(GM,p)>>G0)&(WID==32?0xffffffffu:((1u<<(WID&31))-1)); }
__device__ __forceinline__ bool any_(bool p){ return __any_sync(GM,p); }
template<class T> __device__ __forceinline__ T shx(T v,int o){ return __shfl_xor_sync(GM,v,o); }
template<class T> __device__ __forceinline__ T shl_(T v,int l){ return __shfl_sync(GM,v,G0+l); }
#define DEAD 0xffffu
#define SYNC __syncwarp(GM)
#ifndef CMAX
#define CMAX 512                         // cells including ghosts
#endif
#define BMAX ((NMAX+31)/32+1)            // blocks of 32 rows, the last one is the overflow area
#ifndef UNR
#define UNR 2                            // chunks of 32 neighbours whose loads are issued together
#endif
#ifndef GW
#define GW 1                             // the neighbourhood is 2*GW+1 cells wide in y
#endif
#define HD __device__ __forceinline__
__constant__ const double OCTHI=0.78539816339744830962, OCTLO=3.061616997868383e-17;
static constexpr double TWOPI=6.283185307179586476925286766559;
static constexpr float ETA=1.f/16384, EPSK=2e-6f;           // relative budget of distances; of k (measured max 4e-7)
static constexpr float ERR=6e-7f;                          // |sqrt(d32)-sqrt(d)| budget (measured kinematics error * 2 jets * sqrt2, with reserve)
static constexpr float CC=ERR*ERR*(16384+2);
static constexpr float AL=1+4*ETA+3.f*32/8388608.f+8e-6f;   // key or L -> upper bound (with 3 CC)
static constexpr float UF=6.283185307179586f/4294967296.f, UY=1.f/67108864.f;   // units of phi, y
struct Kin{ double y,f,k; };
// scalar version of rap_phi4 (kinematics.hh), same operations
__device__ __noinline__ Kin kin64(double px,double py,double pz,double E){ Kin o; const double kt2=fma(px,px,py*py); o.k=1.0/kt2;
  double ax=fabs(px),ay=fabs(py),mx=fmax(ax,ay),mn=fmin(ax,ay); bool big=mn>mx*0.41421356237309503; double t=(big?mn-mx:mn)/(big?mx+mn:mx);
  double z=t*t,z2=z*z,z4=z2*z2; double a=fma(z,-1.99999999998764832476e-01,3.33333333333329318027e-01),b=fma(z,-1.11111104054623557880e-01,1.42857142725034663711e-01),d=fma(z,-7.69187620504482999495e-02,9.09088713343650656196e-02),e=fma(z,-5.83357013379057348645e-02,6.66107313738753120669e-02),f=fma(z,-3.65315727442169155270e-02,4.97687799461593236017e-02); f=fma(z2,1.62858201153657823623e-02,f);
  double p=fma(z4,fma(z4,f,fma(z2,e,d)),fma(z2,b,a)); double at=fma(-(t*z),p,t); double k=big?1:0; bool s=false; if(ay>ax){k=2-k;s=!s;} if(px<0){k=4-k;s=!s;} if(py<0){k=8-k;s=!s;} double ph=fma(k,OCTHI,fma(k,OCTLO,s?-at:at)); if(ph>=TWOPI)ph=0; o.f=ph;
  double apz=fabs(pz),epz=E+apz,m2=(E+pz)*(E-pz)-kt2,n=kt2+fmax(m2,0.0),dd=epz*epz; long long ni=__double_as_longlong(n),di=__double_as_longlong(dd); long long ki=(long long)((u64)(ni-di+(1024LL<<52)+(1LL<<51))>>52)-1024; double kd=(double)(int)ki; double dm=__longlong_as_double(di+(ki<<52));
  double ls=(n-dm)/(n+dm); z=ls*ls;z2=z*z;z4=z2*z2; double p0=fma(z,3.999999999940941908e-01,6.666666666666735130e-01),p1=fma(z,2.222219843214978396e-01,2.857142874366239149e-01),p2=fma(z,1.531383769920937332e-01,1.818357216161805012e-01); double PP=fma(z4,fma(z2,1.479819860511658591e-01,p2),fma(z2,p1,p0));
  double h=fma(ls*z,PP*0.5,ls),r=fma(kd,0.34657359027997264,h); o.y=pz>0?-r:r; return o; }
HD double dist64(const Kin&a,const Kin&b){ double df=fabs(a.f-b.f),dy=a.y-b.y; df=fmin(df,TWOPI-df); return df*df+dy*dy; }
struct K32{ int y,f; float k; };
HD K32 kin32f(float x,float y,float A,float B,bool pos); // A=E+|pz|, B=E-|pz| (differences taken in FP64)
HD K32 kin32(double px,double py,double pz,double E){ const double a=fabs(pz); return kin32f((float)px,(float)py,(float)(E+a),(float)(E-a),pz>0); }
HD K32 kin32f(float x,float y,float A,float B,bool pos){ K32 o; float kt2=fmaf(x,x,y*y); o.k=1.f/kt2;
  float ax=fabsf(x),ay=fabsf(y),mx=fmaxf(ax,ay),mn=fminf(ax,ay); bool big=mn>mx*0.41421356f; float t=(big?mn-mx:mn)/(big?mx+mn:mx),z=t*t;
  float p=fmaf(z,fmaf(z,fmaf(z,8.05374449538e-2f,-1.38776856032e-1f),1.99777106478e-1f),-3.33329491539e-1f); float at=fmaf(t*z,p,t);
  int q=big?1:0; bool s=false; if(ay>ax){q=2-q;s=!s;} if(x<0){q=4-q;s=!s;} if(y<0){q=8-q;s=!s;} o.f=(int)(((u32)q<<29)+(u32)(int)rintf((s?-at:at)*(4294967296.f/6.283185307179586f)));
  float g=fmaxf(kt2,A*B),h=A*A; int gi=__float_as_int(g),hi=__float_as_int(h); int ki=(gi-hi+(1<<22))>>23; float hm=__int_as_float(hi+(ki<<23));
  float ls=(g-hm)/(g+hm),zz=ls*ls; float lp=fmaf(zz,fmaf(zz,fmaf(zz,0.14285714f,0.2f),0.33333333f),0.f); float r=fmaf(ls,lp,ls);   // 0.5 log(g/hm)=atanh(ls)
  long long yy=(long long)ki*23258159LL; int yi=(int)yy+(int)rintf(fmaf((float)ki,0.936090f,r*67108864.f)); /* ln2/2*2^26 */ o.y=pos?-yi:yi; return o; }
HD u32 wmin(u32 v){ for(int o=GSH;o;o>>=1) v=min(v,shx(v,o)); return v; }
HD void wmin2(u32&a,u32&b){ for(int o=GSH;o;o>>=1){ u32 x=shx(a,o),y=shx(b,o); a=min(a,x); b=min(b,y); } }
HD u32 fb(float x){return __float_as_uint(x);} HD float bf(u32 x){return __uint_as_float(x);}
HD float lower(float d){ return fmaxf(d*(1-ETA)-CC,0.f); }


struct Row{ int y,f; float k,l; };                       // l: lower bound of the neighbour distance^2, -R^2: no neighbour. k=0: empty
struct Meta{ u16 id,nrow,nid,cell; };                    // jet, row and jet number of its neighbour, cell the row belongs to
HD Row ldrow(const Row*p){ int4 v=*(const int4*)p; Row r; r.y=v.x;r.f=v.y;r.k=__int_as_float(v.z);r.l=__int_as_float(v.w); return r; }
HD void strow(Row*p,const Row&r){ int4 v; v.x=r.y;v.y=r.f;v.z=__float_as_int(r.k);v.w=__float_as_int(r.l); *(int4*)p=v; }
HD Meta ldm(const Meta*p){ int2 v=*(const int2*)p; Meta m; m.id=v.x&0xffff;m.nrow=(u32)v.x>>16;m.nid=v.y&0xffff;m.cell=(u32)v.y>>16; return m; }
HD void stm(Meta*p,u32 id,u32 nrow,u32 nid,u32 cell){ int2 v; v.x=id|(nrow<<16);v.y=nid|(cell<<16); *(int2*)p=v; }
struct Ctx{ int n; const double4*in; double4*W; u32*hist; char*sc; Row*R; double R2; float R2f; int m,nm,ovf,novf,alive,nb,nphi,ny,NY,ncell; float Tm,ymin,ymax; };
struct Geo{ float invwy,wy,h,hu,sigy,sigf; };              // tile geometry, constant between rebuilds: kept in shared memory
#define EPW (32/WID)                     // events per warp
#define GI ((threadIdx.x&31)/WID)
// scratch of one event: two copies of (rows, meta), then keys, d of the recombinations, birth step of beam jets, maps
#define NR (((NMAX+31)&~31)+32)
#define cM ((Meta*)(c.R+NR))
#define cR2 ((Row*)(c.sc+(c.R==(Row*)c.sc?24*NR:0)))
#define cM2 ((Meta*)(cR2+NR))
#define cD ((u32*)(c.sc+48*NR))
#define cdh ((float2*)(c.sc+52*NR))
#define cborn ((u16*)(c.sc+52*NR+8*NMAX))
#define cmap ((u16*)(c.sc+52*NR+12*NMAX))
#define cpar ((u16*)(c.sc+54*NR+12*NMAX))
__shared__ u32 g_cs[EPW][CMAX/2+2]; __shared__ u32 g_bD[EPW][BMAX],g_bS[EPW][BMAX];
__shared__ Geo g_geo[EPW];
#define geo g_geo[GI]
#define cs_ g_cs[GI]
#define bD g_bD[GI]
#define bS g_bS[GI]
HD int cst(int c){ return ((const u16*)cs_)[c]; }
HD u32 cadd(int c){ return (atomicAdd(&cs_[c>>1],1u<<(16*(c&1)))>>(16*(c&1)))&0xffff; }
HD double4 mom(const Ctx&c,int id){ return id<c.n?c.in[id]:c.W[id-c.n]; }
HD Kin kinid(const Ctx&c,int id){ double4 p=mom(c,id); return kin64(p.x,p.y,p.z,p.w); }
HD int cellof(const Ctx&c,int y,int f){ int w=(int)(((u64)(u32)f*(u32)c.nphi)>>32); int q=(int)(((float)y*UY-c.ymin)*geo.invwy); q=max(0,min(q,c.ny-1)); return (w<<8)|q; }
HD int slot(const Ctx&c,int cl){ return ((cl>>8)+1)*c.NY+GW+(cl&255); }   // position in the table of starts
HD u32 rkey(const Row&r,u32 low){ return (fb(r.k*r.l)&~31u)|low; }
HD void setrow(const Ctx&c,int i,const Row&r){ strow(c.R+i,r); cD[i]=rkey(r,i&31); }     // the keys have their own array: a block is one 128-byte read
HD float dthr(u32 key,float kw){ return bf(key&~31u)*AL+kw*(3*CC); }
HD double wmin64(double v){ for(int o=GSH;o;o>>=1){ double w=__hiloint2double(shx(__double2hiint(v),o),shx(__double2loint(v),o)); v=fmin(v,w);} return v; }

HD void geometry(Ctx&c){ Geo g; const float R=sqrtf(c.R2f)*(1+1e-5f); int np=(int)(6.2831853f/(R*1.045f)); c.nphi=np=max(3,min(np,CMAX>512?60:40)); g.h=6.2831853f/np; g.hu=4294967296.f/np; g.sigf=max(0.f,(g.h-R)*0.98f); g.sigy=0.08f*R; float ext=max(c.ymax-c.ymin,1e-3f); g.wy=(R+1.02f*g.sigy)/GW; int mx=min(255,CMAX/(np+2)-2*GW-1); c.ny=(int)(ext/g.wy)+1; if(c.ny>mx){ c.ny=mx; g.wy=ext/mx*1.0001f; } g.invwy=1.f/g.wy; c.NY=c.ny+2*GW+1; c.ncell=(np+2)*c.NY;  if(L_==0)geo=g; SYNC; }
// two smallest keys of up to K blocks at once; the low 5 bits hold the row within the block
HD void red2(u32&lo,u32&hi,int o){ const u32 a=shx(lo,o),d=shx(hi,o),l2=min(lo,a); hi=min(max(lo,a),min(hi,d)); lo=l2; }
HD void blockmin(const Ctx&c,int b){ u32 lo=ALL,hi=ALL; for(int q=0;q<32;q+=WID){ const u32 k=cD[32*b+q+L_]; hi=min(hi,max(lo,k)); lo=min(lo,k); } for(int o=GSH;o;o>>=1)red2(lo,hi,o); if(L_==0){bD[b]=lo;bS[b]=hi;} }
// counting sort of the live rows of (R,M) into tile order in (R2_,M2_); swaps the buffers. first: rows 0..m-1 are all live
HD Ctx build(Ctx c,bool first){ const int end=first?c.m:c.nb*32; SYNC; for(int i=L_;i<CMAX/2+2;i+=WID)cs_[i]=0; SYNC; geometry(c); int al=0;
  for(int i=L_;i-(int)L_<end;i+=WID){ bool on=i<end; if(on){ const Row r=ldrow(c.R+i); on=r.k>0; if(on){ const int cl=cellof(c,r.y,r.f); cmap[i]=cl; cadd(slot(c,cl)+2); } } al+=__popc(ballot_(on)); } SYNC;
  int a=0; for(int i0=0;i0<CMAX/2+2;i0+=WID){ const int i=i0+L_; u32 v=i<CMAX/2+2?cs_[i]:0; int s=(v&0xffff)+(v>>16); int p=s; for(int o=1;o<WID;o<<=1){ const int t=shl_(p,L_>=o?L_-o:0); if(L_>=o)p+=t; } const int tot=shl_(p,WID-1); p=p-s+a; if(i<CMAX/2+2)cs_[i]=(u32)(p+(v&0xffff))|((u32)(p+s)<<16); a+=tot; } SYNC;
  for(int i=L_;i<end;i+=WID){ const Row r=ldrow(c.R+i); if(r.k>0){ const int cl=cmap[i],e=cadd(slot(c,cl)+1); Meta m=ldm(cM+i); strow(cR2+e,r); cD[e]=rkey(r,e&31); stm(cM2+e,m.id,m.nrow,m.nid,cl); cmap[i]=e; } else cmap[i]=DEAD; } SYNC;
  c.R=cR2; c.m=c.alive=al; c.ovf=(al+31)&~31; c.novf=0; c.nb=c.ovf/32+1; { Row z; z.y=z.f=0;z.k=0;z.l=-0.f; for(int i=al+L_;i<c.ovf+32;i+=WID){ setrow(c,i,z); stm(cM+i,DEAD,DEAD,DEAD,0); } }
  if(!first) for(int i=L_;i<al;i+=WID){ Meta m=ldm(cM+i); if(m.nid!=DEAD){ const int t=cmap[m.nrow]; bool ok=false; if(t!=DEAD)ok=cM[t].id==m.nid; if(ok)cM[i].nrow=t; else cM[i].nrow=i; /* own row never holds jet nid: neighbour gone */ } }
  // ghost rows of the table
  u16*s=(u16*)cs_; for(int i=L_;i<c.NY;i+=WID)s[i]=s[c.nphi*c.NY+i]; SYNC; for(int i=L_;i<c.NY;i+=WID)s[(c.nphi+1)*c.NY+i]=s[c.NY+i]; SYNC; return c; }
struct Runs{ int b0,b1,b2,b3,t0,t1,t2,t3; };             // begins shifted so that row = b_k + i for t_(k-1)<=i<t_k
HD Runs runs(const Ctx&c,int sl){ Runs r; const int a0=cst(sl-GW),e0=cst(sl+GW+1),a1=cst(sl-c.NY-GW),e1=cst(sl-c.NY+GW+1),a2=cst(sl+c.NY-GW),e2=cst(sl+c.NY+GW+1); r.b0=a0;r.t0=e0-a0;r.b1=a1-r.t0;r.t1=r.t0+e1-a1;r.b2=a2-r.t1;r.t2=r.t1+e2-a2;r.b3=c.ovf-r.t2;r.t3=r.t2+c.novf; return r; }
HD int rowat(const Runs&r,int i){ return i<r.t0?r.b0+i:i<r.t1?r.b1+i:i<r.t2?r.b2+i:r.b3+i; }
HD float d2(const Row&r,int qy,int qf){ float dy=(float)(r.y-qy)*UY,df=(float)(r.f-qf)*UF; return fmaf(dy,dy,df*df); }

HD int exactmin(Ctx c,u32 best,int bb){ const float T=dthr(best,c.R[bb*32+(best&31)].k); double b=1e300; u32 id=ALL; int br=0; for(int k=0;k<c.nb;k++) if(bf(bD[k])<=T&&bD[k]<0x7f000000u)for(int q0=0;q0<32;q0+=WID){ const int r=32*k+q0+L_; const Row q=ldrow(c.R+r); if(rkey(q,0)<=fb(T)){ const Meta m=ldm(cM+r); Kin a=kinid(c,m.id),e=kinid(c,m.nid); double d=fmin(a.k,e.k)*dist64(a,e); if(d<b||(d==b&&m.id<id)){b=d;id=m.id;br=r;} } }
  double g=wmin64(b); u32 w=wmin(b==g?id:ALL); const u32 who=ballot_(b==g&&id==w); return shl_(br,__ffs(who)-1); }
HD bool expired(Ctx c,int r){ const float dj=c.R[r].k*c.R2f; if(c.Tm<dj*(1-2*EPSK))return false; const int id=cM[r].id,b=cborn[id]; bool yes=false,maybe=false; for(int s=b+L_;s<c.nm;s+=WID){ float2 d=cdh[s]; if(d.x>dj*(1+2*EPSK))yes=true; else if(d.y>=dj*(1-2*EPSK))maybe=true; }
  if(any_(yes))return true; if(!any_(maybe))return false; const double D=kinid(c,id).k*c.R2;
  for(int s=b+L_;s<c.nm;s+=WID) if(cdh[s].y>=dj*(1-2*EPSK)){ u32 h=c.hist[s]; Kin a=kinid(c,h&0xffff),e=kinid(c,h>>16); if(fmin(a.k,e.k)*dist64(a,e)>D*(1+1e-15))yes=true; } return any_(yes); }
// FP64 search for the jet in row qr (cell cl), which has no neighbour yet. Also announcements and expired jets; updates block minima. Returns jets left
HD int slowq(Ctx c,int qr,int cl,bool announce){ for(;;){ SYNC; const Row q=ldrow(c.R+qr); const int qid=cM[qr].id; const Kin Q=kinid(c,qid); const Runs u=runs(c,slot(c,cl)); double b=1e300; u32 id=ALL; int brow=0; bool again=false; u32 best=ALL;
    for(int i=L_;i<u.t3;i+=WID){ const int r=rowat(u,i); const Row x=ldrow(c.R+r); if(r!=qr&&x.k>=q.k*(1-EPSK)&&x.k>0)best=min(best,fb(d2(x,q.y,q.f))); } best=wmin(best); const float T=fminf(best==ALL?1e30f:bf(best)*AL+3*CC,c.R2f*AL+3*CC);
    for(int i0=0;i0<u.t3&&!again;i0+=WID){ const int i=i0+L_; int r=0; bool nn=false,an=false,cand=false; double d=1e300; double v=1e300; Meta m; m.id=m.nid=DEAD;m.nrow=0;m.cell=0; if(i<u.t3){ r=rowat(u,i); const Row x=ldrow(c.R+r); if(r!=qr&&x.k>0){ const float d3=d2(x,q.y,q.f); nn=x.k>=q.k*(1-EPSK)&&d3<=T; an=announce&&x.k<=q.k*(1+EPSK)&&d3<fabsf(x.l)*AL+5*CC; cand=nn||an; } }
      if(!any_(cand))continue;
      if(cand){ m=ldm(cM+r); Kin a=kinid(c,m.id); d=dist64(a,Q); v=fmin(a.k,Q.k)*d; nn=nn&&d<c.R2; if(an){ double N=m.nid==DEAD?c.R2:dist64(a,kinid(c,m.nid)); an=a.k<=Q.k&&d<N; } }
      u32 chk=ballot_(cand&&(nn||an)&&m.nid==DEAD); while(chk){ int l=__ffs(chk)-1; chk&=chk-1; const int rr=shl_(r,l); if(expired(c,rr)){ SYNC; if(L_==0){ Row z; z.y=z.f=0;z.k=0;z.l=-0.f; setrow(c,rr,z); cM[rr].id=DEAD; } SYNC; blockmin(c,rr>>5); c.alive--; again=true; break; } }
      if(again)break;
      if(cand&&an){ Row z=ldrow(c.R+r); z.l=lower((float)d); setrow(c,r,z); cM[r].nrow=qr; cM[r].nid=qid; } SYNC; { u32 mk=ballot_(cand&&an); while(mk){ int l=__ffs(mk)-1; mk&=mk-1; blockmin(c,shl_(r,l)>>5); } }
      if(cand&&nn&&(v<b||(v==b&&m.id<id))){ b=v; id=m.id; brow=r; } }
    if(again)continue; const double g=wmin64(b); SYNC; if(g<1e299){ const u32 w=wmin(b==g?id:ALL),who=ballot_(b==g&&id==w); const int wr=shl_(brow,__ffs(who)-1); if(L_==0){ const Kin W=kinid(c,w); Row z=q; z.l=lower((float)dist64(W,Q)); setrow(c,qr,z); cM[qr].nrow=wr; cM[qr].nid=w; } } SYNC; blockmin(c,qr>>5); return c.alive; } }

#ifdef PROF
#define PH(i) do{ u32 t_=clock(); pc[i]+=t_-pt; pt=t_; }while(0)
#else
#define PH(i) ((void)0)
#endif
extern "C" __global__ void akt(const double4*__restrict__ in,const int*__restrict__ off,double4*__restrict__ work,char*__restrict__ scratch,int stride,int*__restrict__ head,u32*__restrict__ histo,u16*__restrict__ label,double4*__restrict__ jets,int*__restrict__ jetcount,double R2,int nev){
  const int ev=blockIdx.x*EPW+GI; if(ev>=nev)return; Ctx c; const int n=off[ev+1]-off[ev]; c.n=n;c.in=in+off[ev];c.W=work+off[ev];c.hist=histo+off[ev]; char*sc=scratch+(size_t)ev*stride; c.sc=sc;c.R=(Row*)sc; c.R2=R2;c.R2f=(float)R2;c.m=n;c.nm=0;c.Tm=0; const float R2f=c.R2f; int st0=0,st1=0,st2=0;
#ifdef PROF
  u32 pc[8]={0,0,0,0,0,0,0,0},pt=clock();
#endif
 
  bool bad=n>NMAX||R2f>3.6f; float yl=1e9f,yh=-1e9f;
  if(!bad) for(int r=L_;r<n;r+=WID){ double4 p=c.in[r]; K32 k=kin32(p.x,p.y,p.z,p.w); Row w; w.y=k.y;w.f=k.f;w.k=k.k;w.l=0; strow(c.R+r,w); stm(cM+r,r,DEAD,DEAD,0); const float y=k.y*UY; yl=fminf(yl,y);yh=fmaxf(yh,y); if(!(k.k>1e-14f&&k.k<1e14f&&p.w<1e8&&fabsf(y)<20.f))bad=true; }
  if(any_(bad)){ if(L_==0){head[4*ev]=-1;head[4*ev+1]=0;head[4*ev+2]=0;head[4*ev+3]=0;} return; }
  for(int o=GSH;o;o>>=1){ yl=fminf(yl,shx(yl,o)); yh=fmaxf(yh,shx(yh,o)); } c.ymin=yl;c.ymax=yh;
  c=build(c,true); PH(0);
  // --- first neighbours: every lane is a query (rows are in tile order, so the 32 windows overlap)
  const float T0=R2f*(1+4*ETA)+2*CC; u32*amb=(u32*)cdh;
  for(int q0=0;q0<c.m;q0+=WID){ const int q=q0+L_; const bool on=q<c.m; Row Q; Q.y=Q.f=0;Q.k=1;Q.l=0; Runs u; u.t3=u.t2=u.t1=u.t0=0;u.b0=u.b1=u.b2=u.b3=0; if(on){ Q=ldrow(c.R+q); u=runs(c,slot(c,cM[q].cell)); } const float qk=Q.k*(1-EPSK); float b=T0,s=1e30f; int w=-1;
    for(int i=0;i<u.t2;i++){ const int r=rowat(u,i); const Row x=ldrow(c.R+r); const float d=(x.k>=qk&&r!=q)?d2(x,Q.y,Q.f):1e30f; s=fminf(s,fmaxf(b,d)); if(d<b){b=d;w=r;} }
    bool am=false; if(on){ float l=-R2f; u32 wid=DEAD; if(w>=0){ const float T=b*AL+3*CC; am=T>=s||T>=R2f; if(!am){ l=lower(b); wid=cM[w].id; } } Q.l=l; setrow(c,q,Q); Meta m=ldm(cM+q); if(wid!=DEAD)stm(cM+q,m.id,w,wid,m.cell); else cborn[m.id]=0; } { const u32 bm=ballot_(am); if(L_==0)amb[q0/WID]=bm; } }
  SYNC; for(int b=0;b<c.nb;b++)blockmin(c,b); SYNC;
  for(int q0=0;q0<c.m;q0+=WID){ u32 mk=amb[q0/WID]; while(mk){ const int l=__ffs(mk)-1; mk&=mk-1; const int q=q0+l; if(c.R[q].k>0){ c.alive=slowq(c,q,cM[q].cell,false); st0++; } } }
  PH(1); int rebuild_at=c.alive>=96?c.alive/2:0;
  // --- recombinations. The time goes to waiting for global memory, so loads are issued in groups: (row r), (partner and
  // momenta), (neighbourhood), (changed blocks and the new neighbour's number)
  for(;;){ SYNC; u32 b=ALL,s=ALL; int bb=0; for(int k=L_;k<c.nb;k+=WID){ const u32 d=bD[k],e=bS[k]; s=min(s,min(max(b,d),e)); if(d<b){b=d;bb=k;} } u32 g=wmin((b&~31u)|L_); { const int l=g&31; g=shl_(b,l); bb=shl_(bb,l); }
    if(!(g<0x7f000000u))break; int r=32*bb+(g&31); Row Q0=ldrow(c.R+r); Meta M0=ldm(cM+r); const u32 T=fb(dthr(g,Q0.k)); if(__popc(ballot_(b<=T))>1||any_(s<=T)){ st1++; r=exactmin(c,g,bb); Q0=ldrow(c.R+r); M0=ldm(cM+r); }
    PH(2); const int id=M0.id,j=M0.nid,x=M0.nrow; const Meta MX=ldm(cM+x); const double*pa=id<n?(const double*)&c.in[id]:(const double*)&c.W[id-n],*pb=j<n?(const double*)&c.in[j]:(const double*)&c.W[j-n]; const int le=L_&3; const double va=pa[le],vb=pb[le]; const bool merge=MX.id==j; int qid=id,qy=Q0.y,qf=Q0.f; float qk=Q0.k; Row z; z.y=z.f=0;z.k=0;z.l=-0.f;
    if(!merge){ if(L_==0)setrow(c,r,z); }
    else { const float lo=Q0.k*Q0.l,hi=lo*AL+Q0.k*3*CC; const double v=va+vb; if(L_<4)((double*)&c.W[c.nm])[le]=v; if(L_==0){ c.hist[c.nm]=id|(j<<16); cdh[c.nm]=make_float2(lo*(1-ETA),hi); } if(hi>c.Tm)c.Tm=hi;
      const double u=__hiloint2double(shx(__double2hiint(v),1),shx(__double2loint(v),1)); const int posz=shl_((int)(v>0),2); const double v1=(le<2)?v:(le==2?u:v),v2=(le<2)?0.0:(le==2?fabs(v):-fabs(u)); const float w=(float)(v1+v2);
      K32 k=kin32f(shl_(w,0),shl_(w,1),shl_(w,2),shl_(w,3),posz); qy=k.y;qf=k.f;qk=k.k; qid=n+c.nm; c.nm++; c.alive--;
      if(L_<2){ const int t=L_?x:r; setrow(c,t,z); cM[t].id=DEAD; } }
    SYNC; PH(3); const int cl=cellof(c,qy,qf); const int sl=slot(c,cl); const Runs u=runs(c,sl); const int h0=cst(sl),h1=cst(sl+1); const float ka=merge?qk*(1+EPSK):-1.f,kn=qk*(1-EPSK); float nb=T0,ns=1e30f,wl=0,wk=0; int nw=-1; bool ann=false; int hole=0x7fffffff;
    for(int i0=0;i0<u.t3;i0+=WID*UNR){ Row y[UNR]; int t[UNR];
#pragma unroll
      for(int q=0;q<UNR;q++){ const int i=i0+WID*q+L_; t[q]=i<u.t3?rowat(u,i):r; y[q]=ldrow(c.R+t[q]); }
#pragma unroll
      for(int q=0;q<UNR;q++){ const Row&Y=y[q]; const bool on=i0+WID*q+L_<u.t3; const float d=d2(Y,qy,qf); ann|=on&&Y.k<=ka&&Y.k>0&&d<fmaf(fabsf(Y.l),AL,5*CC); if(on&&Y.k==0&&t[q]>=h0&&t[q]<h1)hole=min(hole,t[q]); const float e=(on&&Y.k>=kn)?d:1e30f; ns=fminf(ns,fmaxf(nb,e)); if(e<nb){nb=e;nw=t[q];wl=Y.l;wk=Y.k;} } }
    u32 kk=nw>=0?((fb(nb)&~31u)|L_):ALL; u32 hh=hole; wmin2(kk,hh); bool slow=any_(ann); float nl=-R2f; int w=-1;
    if(!slow&&kk!=ALL){ const int l=kk&31; const float d=shl_(nb,l); w=shl_(nw,l); const float T=d*AL+3*CC; slow=T>=R2f||__popc(ballot_(nw>=0&&nb<=T))>1||any_(ns<=T)||(shl_(wl,l)<0&&c.Tm>=shl_(wk,l)*R2f*(1-2*EPSK)); if(slow)w=-1; else nl=lower(d); }
    PH(4); // --- a row for the jet: where a parent was, if close enough to that cell; else a hole; else the overflow area
    int e=r,ec=M0.cell; auto fits=[&](int row,int cell){ if(row>=c.ovf||cell==cl)return true; const int wo=cell>>8,o=cell&255; const float y=(float)qy*UY,lo=c.ymin+o*geo.wy; if(!((o==0||y>=lo-geo.sigy)&&(o==c.ny-1||y<=lo+geo.wy+geo.sigy)))return false; const u32 mid=(u32)((wo+0.5f)*geo.hu); return fabsf((float)(int)((u32)qf-mid)*UF)<=0.5f*geo.h+geo.sigf; };
    bool reb=false; if(!fits(e,ec)){ if(merge&&fits(x,MX.cell)){ e=x;ec=MX.cell; } else if(hh!=0x7fffffff){ e=hh;ec=cl; } else { st2++; e=c.ovf+c.novf++;ec=cl; reb=c.novf>=32; } }
    if(L_==0){ Row N; N.y=qy;N.f=qf;N.k=qk;N.l=nl; setrow(c,e,N); if(!merge&&e!=r)cM[r].id=DEAD; } SYNC;
    // Only the parents can remove an existing minimum. If the new
    // row is in another block it replaces an empty slot, so its key
    // can be inserted directly into the two cached minima.
    PH(5); {
      const int parent=r>>5, partner=(merge?x:r)>>5, dest=e>>5;
      const u32 nid=w>=0?cM[w].id:DEAD;
      u32 a=ALL,b=ALL,d=ALL,f=ALL;
#pragma unroll
      for(int t=0;t<32;t+=WID){
        u32 ka=cD[32*parent+t+L_], kb=cD[32*partner+t+L_];
        b=min(b,max(a,ka)); a=min(a,ka);
        f=min(f,max(d,kb)); d=min(d,kb);
      }
      if(L_==0){
        stm(cM+e,qid,w>=0?w:DEAD,nid,ec);
        if(w<0)cborn[qid]=c.nm;
        if(dest!=parent&&dest!=partner){
          const u32 k=(fb(qk*nl)&~31u)|(e&31);
          bS[dest]=min(bS[dest],max(bD[dest],k));
          bD[dest]=min(bD[dest],k);
        }
      }
#pragma unroll
      for(int o=GSH;o;o>>=1){red2(a,b,o);red2(d,f,o);}
      if(L_==0){bD[parent]=a; bS[parent]=b;}
      if(L_==1&&parent!=partner){bD[partner]=d; bS[partner]=f;}
    } SYNC;
    if(slow)c.alive=slowq(c,e,cl,merge);
    if(c.alive<rebuild_at||reb){ c=build(c,false); for(int k=0;k<c.nb;k++)blockmin(c,k); rebuild_at=c.alive>=96?c.alive/2:0; } PH(6); }
  // --- constituents and jets: pointer jumping on the merge tree
  const int t=n+c.nm; for(int i=L_;i<t;i+=WID)cpar[i]=i; SYNC; for(int s=L_;s<c.nm;s+=WID){ u32 h=c.hist[s]; cpar[h&0xffff]=n+s; cpar[h>>16]=n+s; } SYNC;
  for(;;){ bool ch=false; for(int i=L_;i<t;i+=WID){ u32 p=cpar[i],q=cpar[p]; if(q!=p){cpar[i]=q;ch=true;} } SYNC; if(!any_(ch))break; }
  // Each merge removes exactly one root. Reserve the output before scanning
  // the roots, including beam jets already removed from the active rows.
  const int nj=n-c.nm;
  int base=0;
  if(L_==0){
    base=atomicAdd(jetcount,nj);
    head[4*ev]=nj; head[4*ev+1]=c.nm; head[4*ev+2]=base; head[4*ev+3]=min(st0,255)|(min(st1,255)<<8)|(min(st2,255)<<16);
  }
  base=shl_(base,0);
  int preceding=0;
  for(int i0=0;i0<t;i0+=WID){
    const int i=i0+L_;
    const bool root=i<t&&cpar[i]==i;
    const u32 mk=ballot_(root);
    if(root){
      const int q=preceding+__popc(mk&((1u<<L_)-1));
      jets[base+q]=mom(c,i);
      cborn[i]=q;
    }
    preceding+=__popc(mk);
  }
  __threadfence(); SYNC; for(int i=L_;i<n;i+=WID) label[off[ev]+i]=cborn[cpar[i]]; PH(7);
#ifdef PROF
  SYNC; if(L_==0)for(int i=0;i<8;i++)((int*)sc)[i]=pc[i]>>4;
#endif
}
