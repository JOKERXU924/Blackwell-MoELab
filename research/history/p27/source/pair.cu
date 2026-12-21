#include "model.hpp"
#include "calls.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
using namespace qwen;
using namespace std;
int main(){
 Weights weights("../weights/weights.bin");
 cublasHandle_t h;
 if(cublasCreate(&h)||cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH))return 1;
 cudaEvent_t start,stop;
 check_cuda(cudaEventCreate(&start));check_cuda(cudaEventCreate(&stop));
 ofstream log("events.csv");log<<"stage,m,n,round,sample,path,us\n";
 for(int m:{1,7,12})for(bool gate:{false,true}){
  if(gate && m==1)continue;
  int n=gate?Mlp:Kv;
  DeviceBuffer x(m*Hidden),out(m*2*n);
  string tag=gate?"upgate":"kv";
  string fixture=m==1?"teacher_001_p0":m==7?"teacher_007_p0":"empty_chat";
  string file="../p19/check.tNnecDlg/native/"+fixture+"/0.layer00."+(gate?"post_attention_norm":"input_norm")+".f32";
  vector<float> v(m*Hidden);
  ifstream f(file,ios::binary);
  f.read(reinterpret_cast<char*>(v.data()),v.size()*4);if(!f||f.peek()!=EOF)return 2;
  check_cuda(cudaMemcpy(x.data(),v.data(),v.size()*4,cudaMemcpyHostToDevice));
  auto weight=weights[gate?"model.layers.0.mlp.up_proj.weight":"model.layers.0.self_attn.k_proj.weight"];
  Call split{n,m,Hidden,Hidden,Hidden,n,0,0,0,1,true};
  Call pair=m==1?Call{2*n,1,Hidden,Hidden,Hidden,2*n,0,0,0,1,true}:Call{n,m,Hidden,Hidden,Hidden,n,n*Hidden,0,n*m,2,true};
  auto run=[&](int b){
   if(b) pair.invoke(h,weight,x.data(),out.data());
   else for(int i=0;i<2;++i)split.invoke(h,weight+i*n*Hidden,x.data(),out.data()+i*n*m);
  };
  vector<float> ref(n*2*m),test(ref.size());
  for(int b:{0,1}){
   run(b);
   check_cuda(cudaMemcpy(b?test.data():ref.data(),out.data(),ref.size()*4,cudaMemcpyDeviceToHost));
  }
  if(ref!=test)return 3;
  for(int i=0;i<40;++i)run(i%2);
  for(int r=0;r<3;++r)for(int j=0;j<30;++j)for(int arm=0;arm<2;++arm){
   int b=(r+j+arm)%2;
   check_cuda(cudaEventRecord(start));
   for(int i=0;i<100;++i)run(b);
   check_cuda(cudaEventRecord(stop));check_cuda(cudaEventSynchronize(stop));
   float ms;check_cuda(cudaEventElapsedTime(&ms,start,stop));
   log<<tag<<","<<m<<","<<n<<","<<r<<","<<j<<","<<b<<","<<ms*10<<"\n";
  }
 }
 cudaEventDestroy(start);cudaEventDestroy(stop);cublasDestroy(h);
}
