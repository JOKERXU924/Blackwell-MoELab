// Optional C++ ATen arithmetic for Qwen. No Python or model object.
#include <ATen/ATen.h>
#include <cublasLt.h>
#include <ATen/Context.h>
#include <vector>
#include <cublas_v2.h>
#include <c10/cuda/CUDACachingAllocator.h>
void exact_release(){
 c10::cuda::CUDACachingAllocator::emptyCache();
}
static void checked(cublasStatus_t err){
 if(err!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("consistent matmul");
}
#include "lt.inc"
using namespace at;
static Tensor view(const void *p,IntArrayRef shape,ScalarType t=kFloat){
 return from_blob(const_cast<void*>(p),shape,TensorOptions().device(kCUDA).dtype(t));
}
void exact_norm(const float*x,const float*w,float*y,int m,int k,float eps){
 auto a=view(x,{m,k});
 auto inv=rsqrt(a.pow(2).mean(-1,true)+eps);
 view(y,{m,k}).copy_((a*inv)*view(w,{k}));
}
void exact_linear(cublasHandle_t handle,const void*x,const void*w,float*y,int m,int k,int n,const float*s,const float*t,bool tc){
 globalContext().setAllowTF32CuBLAS(false);
 auto a=view(x,{m,k},s?kFloat8_e4m3fn:kFloat);
 auto b=view(w,{n,k},s?kFloat8_e4m3fn:kFloat);
 auto dest=view(y,{m,n});
 const float alpha=1,beta=0;
 if(!s){
  checked(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,(const float*)w,k,(const float*)x,k,&beta,y,n));
  return;
 }

 Tensor z;
 if(tc){z=empty_like(dest);tc_mm(x,w,z.data_ptr<float>(),m,k,n);}
 else{
  auto aw=a.to(kFloat),bw=b.to(kFloat);
  z=empty_like(dest);
  checked(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,bw.data_ptr<float>(),k,aw.data_ptr<float>(),k,&beta,z.data_ptr<float>(),n));
 }
 dest.copy_(z*view(s,{m,1})*view(t,{1,n}));
}
void exact_silu(float*g,float*u,int m,int n){
 auto a=view(g,{m,n});
 a.copy_(at::silu(a)*view(u,{m,n}));
}
void exact_attention(cublasHandle_t handle,const float*q,const float*keys,const float*values,float*y,
                     const int*table,int block,int past,int m){
 int len=past+m;
 std::vector<int64_t> physical(len);
 for(int i=0;i<len;i++)physical[i]=int64_t(table[i/block])*block+i%block;
 auto indices=from_blob(physical.data(),{len},kLong).to(kCUDA);
 int64_t rows=*std::max_element(physical.begin(),physical.end())+1;
 auto expand_heads=[&](const float *base){
   return view(base,{rows,8,128}).index_select(0,indices).transpose(0,1)
    .unsqueeze(1).expand({8,2,len,128}).reshape({16,len,128});
 };
 auto query=view(q,{m,16,128}).transpose(0,1);
 const float one=1,zero=0;
 auto kk=expand_heads(keys).contiguous(),vv=expand_heads(values).contiguous();
 auto logits=empty({16,m,len},query.options());
 checked(cublasSgemmStridedBatched(handle,CUBLAS_OP_T,CUBLAS_OP_N,len,m,128,&one,
    kk.data_ptr<float>(),128,len*128,q,2048,128,&zero,logits.data_ptr<float>(),len,len*m,16));
 logits.mul_(0.08838834764831845);
 auto pos=arange(len,indices.options());
 logits.masked_fill_(pos.unsqueeze(0)>pos.slice(0,past).unsqueeze(1),-INFINITY);
 auto probs=softmax(logits,-1);
 auto result=empty({16,m,128},query.options());
 checked(cublasSgemmStridedBatched(handle,CUBLAS_OP_N,CUBLAS_OP_N,128,m,len,&one,
   vv.data_ptr<float>(),128,len*128,probs.data_ptr<float>(),len,m*len,&zero,result.data_ptr<float>(),128,128*m,16));
 view(y,{m,16,128}).copy_(result.transpose(0,1));
}
