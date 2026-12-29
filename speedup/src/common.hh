#pragma once
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <algorithm>
#include <string>
struct Events{ int nev=0,n=0; std::vector<double> p; // nev*n*(px,py,pz,E)
  const double* ev(int i)const{return &p[size_t(i)*n*4];}
  bool load(const std::string&fn){ FILE*f=fopen(fn.c_str(),"rb"); if(!f)return false; int h[2]; if(fread(h,4,2,f)!=2)return false;
    nev=h[0];n=h[1];p.resize(size_t(nev)*n*4); bool ok=fread(p.data(),8,p.size(),f)==p.size(); fclose(f); return ok; } };
inline double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template<class T> T median(std::vector<T> v){ std::nth_element(v.begin(),v.begin()+v.size()/2,v.end()); return v[v.size()/2]; }
