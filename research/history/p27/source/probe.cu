#include "model.hpp"
#include "calls.hpp"
#include <iostream>
#include <vector>
#include <cmath>
using namespace qwen;
int main(){
 cublasHandle_t h;cublasCreate(&h);cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH);
 DeviceBuffer w(6144*1024),x(512*1024),y(6144*512),z(6144*512);
 std::vector<float> a(6144*1024),b(6144*512),c(b.size());
 for(float& v:a)v=rand()/float(RAND_MAX)-.5f;
 check_cuda(cudaMemcpy(w.data(),a.data(),a.size()*4,cudaMemcpyHostToDevice));
 check_cuda(cudaMemcpy(x.data(),a.data()+211,512*1024*4,cudaMemcpyHostToDevice));
 for(int m:{1,7,12,13,32,128,512})for(int n:{1024,2048,3072}){
  auto run=[&](int mode){
    if(mode==0){
     for(int j=0;j<2;j++)Call{n,m,1024,1024,1024,n,0,0,0,1,true}.invoke(h,w.data()+j*n*1024,x.data(),y.data()+j*n*m);
    }else if(mode==1)Call{n,m,1024,1024,1024,n,n*1024,0,m*n,2,true}.invoke(h,w.data(),x.data(),z.data());
    else Call{n*2,m,1024,1024,1024,n*2,0,0,0,1,true}.invoke(h,w.data(),x.data(),z.data());
  };
  run(0);check_cuda(cudaMemcpy(b.data(),y.data(),n*m*8,cudaMemcpyDeviceToHost));
  std::cout<<m<<" "<<n;
  for(int i:{1,2}){
   run(i);check_cuda(cudaMemcpy(c.data(),z.data(),n*m*8,cudaMemcpyDeviceToHost));
   int bad=0;
   for(int j=0;j<n*m*2;j++)bad+=b[j]!=c[i==1?j:(j/n%m*2+j/(n*m))*n+j%n];
   std::cout<<" "<<bad;
  }
  std::cout<<std::endl;
 }
 cublasDestroy(h);
}
