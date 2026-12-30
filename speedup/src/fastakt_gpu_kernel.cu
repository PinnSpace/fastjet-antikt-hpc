// anti-kT on the GPU, one warp per event. Compiled at run time (NVRTC) with -DNMAX=...
// Rows hold fixed-point y,phi and FP32 k=1/pt^2 and a LOWER bound L of the neighbour distance^2. Every decision is made
// with the full FP32 error budget; undecidable ones are repeated in FP64 with the formulas of the CPU engine.
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned long long u64;
#define L_ (threadIdx.x&31)
#define ALL 0xffffffffu
#if NMAX<=127
#define KB 7
#elif NMAX<=255
#define KB 8
#elif NMAX<=511
#define KB 9
#else
#define KB 10
#endif
#define RM ((1u<<KB)-1)   // row number in the low bits of a key
#define NONE RM
#if NMAX<=127      // row and jet numbers fit in a byte
typedef unsigned char ID;
#define DEAD 0xffu
#else
typedef unsigned short ID;
#define DEAD 0xffffu
#endif
#ifndef WPB        // warps (=events) per block; they share nothing but the block's memory
#define WPB (NMAX<=64?2:1)
#endif
#define HD __device__ __forceinline__
__constant__ const double OCTHI=0.78539816339744830962, OCTLO=3.061616997868383e-17;
static constexpr double TWOPI=6.283185307179586476925286766559;
static constexpr float ETA=1.f/16384, EPSK=2e-6f;           // relative budget of distances; of k (measured max 4e-7)
static constexpr float ERR=6e-7f;                          // |sqrt(d32)-sqrt(d)| budget (measured kinematics error * 2 jets * sqrt2, with reserve)
static constexpr float CC=ERR*ERR*(16384+2);
static constexpr float AL=1+4*ETA+3.f*(1<<KB)/8388608.f+8e-6f;   // key or L -> upper bound (with 3 CC): distance budget, key truncation, k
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
HD u32 wmin(u32 v){ for(int o=16;o;o>>=1) v=min(v,__shfl_xor_sync(ALL,v,o)); return v; }
HD void wmin2(u32&a,u32&b){ for(int o=16;o;o>>=1){ u32 x=__shfl_xor_sync(ALL,a,o),y=__shfl_xor_sync(ALL,b,o); a=min(a,x); b=min(b,y); } }
HD u32 fb(float x){return __float_as_uint(x);} HD float bf(u32 x){return __uint_as_float(x);}
HD float lower(float d){ return fmaxf(d*(1-ETA)-CC,0.f); }

#ifdef STATS
#define CNT(x) (c.st[x]++)
#else
#define CNT(x) ((void)0)
#endif
#ifdef STATS
#define STF int st[8];
#define STV c.st[0]|(c.st[1]<<8)|(c.st[2]<<16)|(c.st[3]<<24)
#else
#define STF
#define STV 0
#endif
struct Ctx{ STF int n; const double4*in; double4*W; u32*hist; float2*dh; u16*born; double R2; float R2f; int m,nm; float Tm; };
__shared__ int gY[WPB][NMAX],gF[WPB][NMAX]; __shared__ float gK[WPB][NMAX],gL[WPB][NMAX]; __shared__ ID gI[WPB][NMAX],gN[WPB][NMAX],gP[WPB][2*NMAX];
#define WW (threadIdx.x>>5)
#define sY gY[WW]
#define sF gF[WW]
#define sK gK[WW]
#define sL gL[WW]
#define sI gI[WW]
#define sN gN[WW]
#define sP gP[WW]
#define SYNC __syncwarp()
HD double4 mom(const Ctx&c,int id){ return id<c.n?c.in[id]:c.W[id-c.n]; }
HD Kin kinid(const Ctx&c,int id){ double4 p=mom(c,id); return kin64(p.x,p.y,p.z,p.w); }
// row a is freed; the last row moves in
HD void fill(Ctx&c,int a){ const int z=--c.m; SYNC; if(L_==0&&a!=z){ sY[a]=sY[z];sF[a]=sF[z];sK[a]=sK[z];sL[a]=sL[z];sN[a]=sN[z]; int i=sI[z];sI[a]=i;sP[i]=a; } SYNC; }
// key of row r for the choice of the next step: lower bound of d_i, row number in the low bits; no neighbour -> sign bit -> huge
HD u32 dkey(int r){ return (fb(sK[r]*sL[r])&~RM)|r; }
HD float dthr(u32 key,float kw){ return bf(key&~RM)*AL+kw*(3*CC); }
struct MinD{ u32 b; bool amb; };
HD MinD settle2(u32 b,u32 s,u32 g){ MinD o; o.b=g; o.amb=false; if(o.b<0x7f000000u){ u32 t=fb(dthr(o.b,sK[o.b&RM])); o.amb=__popc(__ballot_sync(ALL,b<=t))>1||__any_sync(ALL,s<=t); } return o; }
HD MinD settle(u32 b,u32 s){ return settle2(b,s,wmin(b)); }
__device__ __noinline__ MinD minpass(int m){ u32 b=ALL,s=ALL; for(int r=L_;r<m;r+=32){ u32 k=dkey(r); s=min(s,max(b,k)); b=min(b,k); } return settle(b,s); }
HD double wmin64(double v){ for(int o=16;o;o>>=1){ double w=__hiloint2double(__shfl_xor_sync(ALL,__double2hiint(v),o),__shfl_xor_sync(ALL,__double2loint(v),o)); v=fmin(v,w);} return v; }
__device__ __noinline__ int exactmin(Ctx c,u32 best){ float T=dthr(best,sK[best&RM]); double b=1e300; u32 id=ALL; for(int r=L_;r-(int)L_<c.m;r+=32) if(r<c.m){ u32 k=dkey(r); if(k<=fb(T)){ int i=sI[r]; Kin a=kinid(c,i),e=kinid(c,sN[r]); double d=a.k*dist64(a,e); if(d<b||(d==b&&(u32)i<id)){b=d;id=i;} } }
  double g=wmin64(b); u32 w=wmin(b==g?id:ALL); return sP[w]; }
// has the beam step of the neighbour-less jet in row r been overtaken by an earlier recombination?
__device__ __noinline__ bool expired(Ctx c,int r){ const float dj=sK[r]*c.R2f; if(c.Tm<dj*(1-2*EPSK))return false; const int id=sI[r],b=c.born[id]; bool yes=false,maybe=false; for(int s=b+L_;s<c.nm;s+=32){ float2 d=c.dh[s]; if(d.x>dj*(1+2*EPSK))yes=true; else if(d.y>=dj*(1-2*EPSK))maybe=true; }
  if(__any_sync(ALL,yes))return true; if(!__any_sync(ALL,maybe))return false; const double D=kinid(c,id).k*c.R2;
  for(int s=b+L_;s<c.nm;s+=32) if(c.dh[s].y>=dj*(1-2*EPSK)){ u32 h=c.hist[s]; Kin a=kinid(c,h&0xffff),e=kinid(c,h>>16); if(a.k*dist64(a,e)>D*(1+1e-15))yes=true; } return __any_sync(ALL,yes); }
// FP64 neighbour search for the jet qid (its row is in place, without neighbour). Handles announcements and expired jets.
// returns the new number of rows
__device__ __noinline__ int slowq(Ctx c,int qid,bool announce){ for(;;){ SYNC; const int qr=sP[qid]; const int qy=sY[qr],qf=sF[qr]; const float qk=sK[qr]; const Kin Q=kinid(c,qid); 
    double b=1e300; u32 id=ALL; bool again=false; u32 best=ALL; 
    for(int r=L_;r<c.m;r+=32) if(r!=qr){ float dy=(float)(sY[r]-qy)*UY,df=(float)(sF[r]-qf)*UF,d=fmaf(dy,dy,df*df); if(sK[r]>=qk*(1+EPSK))best=min(best,fb(d)); } best=wmin(best); float T=fminf(best==ALL?1e30f:bf(best)*AL+3*CC,c.R2f*AL+3*CC);
    for(int r0=0;r0<c.m&&!again;r0+=32){ const int r=r0+L_; bool nn=false,an=false,cand=false; double d=1e300; if(r<c.m&&r!=qr){ float dy=(float)(sY[r]-qy)*UY,df=(float)(sF[r]-qf)*UF,d3=fmaf(dy,dy,df*df); float kr=sK[r]; nn=kr>=qk*(1-EPSK)&&d3<=T; an=announce&&kr<=qk*(1+EPSK)&&d3<fabsf(sL[r])*AL+5*CC; cand=nn||an; }
      if(!__any_sync(ALL,cand))continue;
      if(cand){ int i=sI[r]; Kin a=kinid(c,i); d=dist64(a,Q); nn=nn&&a.k>=Q.k&&d<c.R2; if(an){ u32 j=sN[r]; double N=j==DEAD?c.R2:dist64(a,kinid(c,j)); an=a.k<=Q.k&&d<N; } }
      u32 chk=__ballot_sync(ALL,cand&&(nn||an)&&sN[r]==DEAD); while(chk){ int l=__ffs(chk)-1; chk&=chk-1; if(expired(c,r0+l)){ SYNC; int i=sI[r0+l]; SYNC; if(L_==0)sP[i]=DEAD; fill(c,r0+l); again=true; break; } }
      if(again)break;
      if(cand&&an){ sL[r]=lower((float)d); sN[r]=qid; } if(cand&&nn&&(d<b||(d==b&&sI[r]<id))){ b=d; id=sI[r]; } }
    if(again)continue; double g=wmin64(b); SYNC; if(g<1e299){ u32 w=wmin(b==g?id:ALL); if(L_==0){ sL[qr]=lower((float)g); sN[qr]=w; } } SYNC; return c.m; } }

extern "C" __global__ void akt(const double4*__restrict__ in,const int*__restrict__ off,double4*__restrict__ work,char*__restrict__ scratch,int stride,int*__restrict__ head,u32*__restrict__ histo,u16*__restrict__ label,double4*__restrict__ jets,int*__restrict__ jetcount,double R2,int nev){
  const int ev=blockIdx.x*WPB+WW; if(ev>=nev)return; Ctx c;
#ifdef STATS
  for(int i=0;i<8;i++)c.st[i]=0;
#endif
  c.n=off[ev+1]-off[ev]; c.in=in+off[ev]; c.W=work+off[ev]; c.hist=histo+off[ev]; char*sc=scratch+(size_t)ev*stride; c.dh=(float2*)sc; c.born=(u16*)(sc+8*NMAX); c.R2=R2;c.R2f=(float)R2; c.m=c.n;c.nm=0;c.Tm=0; const int n=c.n; const float R2f=c.R2f;
  bool bad=n>NMAX;
  if(!bad) for(int r=L_;r<n;r+=32){ double4 p=c.in[r]; K32 k=kin32(p.x,p.y,p.z,p.w); sY[r]=k.y;sF[r]=k.f;sK[r]=k.k;sI[r]=r;sP[r]=r; if(!(k.k>1e-14f&&k.k<1e14f&&p.w<1e8&&fabs(k.y*UY)<20.f))bad=true; }
  if(__any_sync(ALL,bad)){ if(L_==0){head[4*ev]=-1;head[4*ev+1]=0;head[4*ev+2]=0;head[4*ev+3]=0;} return; }
  SYNC;
  const u32 none=(fb(R2f*(1+4*ETA)+2*CC)&~RM)|NONE;
  // --- all pairs: every lane is a query
  for(int q0=0;q0<n;q0+=32){ const int q=q0+L_; const bool on=q<n; int qy=0,qf=0; float qk=0; if(on){qy=sY[q];qf=sF[q];qk=sK[q]*(1-EPSK);} u32 b=none,s=ALL;
    for(int r=0;r<n;r++){ float dy=(float)(sY[r]-qy)*UY,df=(float)(sF[r]-qf)*UF,d=fmaf(dy,dy,df*df); u32 k=(sK[r]>=qk&&r!=q)?((fb(d)&~RM)|r):ALL; s=min(s,max(b,k)); b=min(b,k); }
    bool amb=false; if(on){ sN[q]=DEAD; sL[q]=-R2f; if(b<none){ float d=bf(b&~RM),T=d*AL+3*CC; int w=b&RM; amb=fb(T)>=s||sK[w]<=qk*(1+3*EPSK)||T>=R2f; if(!amb){ sL[q]=lower(d); sN[q]=w; } } if(sN[q]==DEAD)c.born[q]=0; }
    u32 mk=__ballot_sync(ALL,amb); while(mk){ int l=__ffs(mk)-1; mk&=mk-1; CNT(0); c.m=slowq(c,q0+l,false); } }
  SYNC;
  MinD D=minpass(c.m);
  // --- recombinations
  while(D.b<0x7f000000u){ int r=D.b&RM; if(D.amb){CNT(1);r=exactmin(c,D.b);}
    const int id=sI[r],j=sN[r],rj=sP[j]; int qr=r,qid,qy,qf; float qk; const bool merge=rj!=DEAD;
    if(!merge){ qid=id;qy=sY[r];qf=sF[r];qk=sK[r]; }
    else { const float k0=sK[r],lo=k0*sL[r],hi=(lo*AL+k0*3*CC); const double*A=id<n?(const double*)&c.in[id]:(const double*)&c.W[id-n],*B=j<n?(const double*)&c.in[j]:(const double*)&c.W[j-n]; const int e=L_&3; double v=A[e]+B[e]; if(L_<4)((double*)&c.W[c.nm])[e]=v; if(L_==0){ c.hist[c.nm]=id|(j<<16); c.dh[c.nm]=make_float2(lo*(1-ETA),hi); } if(hi>c.Tm)c.Tm=hi;
      // lanes 0..3 hold px,py,pz,E -> px,py,E+|pz|,E-|pz|
      const double u=__hiloint2double(__shfl_xor_sync(ALL,__double2hiint(v),1),__shfl_xor_sync(ALL,__double2loint(v),1)); const int posz=__shfl_sync(ALL,(int)(v>0),2); const double v1=(e<2)?v:(e==2?u:v),v2=(e<2)?0.0:(e==2?fabs(v):-fabs(u)); const float w=(float)(v1+v2);
      K32 k=kin32f(__shfl_sync(ALL,w,0),__shfl_sync(ALL,w,1),__shfl_sync(ALL,w,2),__shfl_sync(ALL,w,3),posz); qy=k.y;qf=k.f;qk=k.k; qid=n+c.nm; c.nm++; int gone=rj; if(r==c.m-1&&rj!=r){qr=rj;gone=r;} { const int z=--c.m; if(L_==0){ sP[id]=DEAD;sP[j]=DEAD; if(gone!=z){ sY[gone]=sY[z];sF[gone]=sF[z];sK[gone]=sK[z];sL[gone]=sL[z];sN[gone]=sN[z]; int i=sI[z];sI[gone]=i;sP[i]=gone; } } } }
    SYNC; const int m=c.m; const float ka=merge?qk*(1+EPSK):-1.f,kn=qk*(1-EPSK); u32 b=none,s=ALL,Db=ALL,Ds=ALL; bool ann=false;
    for(int i=L_;i<m;i+=32){ float dy=(float)(sY[i]-qy)*UY,df=(float)(sF[i]-qf)*UF,d=fmaf(dy,dy,df*df),k=sK[i],l=sL[i]; const bool o=i!=qr; ann|=o&&k<=ka&&d<fmaf(fabsf(l),AL,5*CC); u32 key=(o&&k>=kn)?((fb(d)&~RM)|i):ALL; s=min(s,max(b,key)); b=min(b,key); u32 dk=o?((fb(k*l)&~RM)|i):ALL; Ds=min(Ds,max(Db,dk)); Db=min(Db,dk); }
    u32 g=b,Dg=Db; wmin2(g,Dg); bool slow=__any_sync(ALL,ann); float nl=-R2f; u32 nn=DEAD;
    if(!slow&&g<none){ const float d=bf(g&~RM),T=d*AL+3*CC; const u32 t=fb(T); const int w=g&RM; const float kw=sK[w]; slow=T>=R2f||kw<=qk*(1+EPSK)||__popc(__ballot_sync(ALL,b<=t))>1||__any_sync(ALL,s<=t)||(sL[w]<0&&c.Tm>=kw*R2f*(1-2*EPSK)); if(!slow){ nl=lower(d); nn=sI[w]; } }
    if(L_==0){ sY[qr]=qy;sF[qr]=qf;sK[qr]=qk;sL[qr]=nl;sN[qr]=nn;sI[qr]=qid;sP[qid]=qr; if(nn==DEAD)c.born[qid]=c.nm; } SYNC;
    if(slow){ if(__any_sync(ALL,ann))CNT(3); else CNT(2); c.m=slowq(c,qid,merge); D=minpass(c.m); }
    else { const u32 k=(fb(qk*nl)&~RM)|qr; if(L_==0){ Ds=min(Ds,max(Db,k)); Db=min(Db,k); } D=settle2(Db,Ds,min(Dg,k)); } }
  // --- constituents and jets: pointer jumping on the merge tree (sP reused as parent)
  const int t=n+c.nm; for(int i=L_;i<t;i+=32)sP[i]=i; SYNC; for(int s=L_;s<c.nm;s+=32){ u32 h=c.hist[s]; sP[h&0xffff]=n+s; sP[h>>16]=n+s; } SYNC;
  for(;;){ bool ch=false; for(int i=L_;i<t;i+=32){ u32 p=sP[i],q=sP[p]; if(q!=p){sP[i]=q;ch=true;} } SYNC; if(!__any_sync(ALL,ch))break; }
  __shared__ ID root_label[WPB][2*NMAX];
  // Each merge removes exactly one root. Reserve the output before scanning
  // the roots, including beam jets already removed from the active rows.
  const int nj=n-c.nm;
  int base=0;
  if(L_==0){
    base=atomicAdd(jetcount,nj);
    head[4*ev]=nj; head[4*ev+1]=c.nm; head[4*ev+2]=base; head[4*ev+3]=STV;
  }
  base=__shfl_sync(ALL,base,0);
  int preceding=0;
  for(int i0=0;i0<t;i0+=32){
    const int i=i0+L_;
    const bool root=i<t&&sP[i]==i;
    const u32 mk=__ballot_sync(ALL,root);
    if(root){
      const int q=preceding+__popc(mk&((1u<<L_)-1));
      jets[base+q]=mom(c,i);
      root_label[WW][i]=q;
    }
    preceding+=__popc(mk);
  }
  SYNC; for(int i=L_;i<n;i+=32) label[off[ev]+i]=root_label[WW][sP[i]];
}
