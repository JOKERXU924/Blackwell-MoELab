// cuBLASLt TN. The row-major output is the transpose of the column-major product.
struct LtPlan {
 cublasLtMatmulDesc_t op=nullptr;
 cublasLtMatrixLayout_t a=nullptr,b=nullptr,d=nullptr;
 cublasLtMatmulPreference_t pref=nullptr;
 ~LtPlan(){
   if(pref)cublasLtMatmulPreferenceDestroy(pref);
   if(d)cublasLtMatrixLayoutDestroy(d);
   if(b)cublasLtMatrixLayoutDestroy(b);
   if(a)cublasLtMatrixLayoutDestroy(a);
   if(op)cublasLtMatmulDescDestroy(op);
 }
};
struct LtOwner {
 cublasLtHandle_t handle=nullptr;
 ~LtOwner(){if(handle)cublasLtDestroy(handle);}
};
static thread_local LtOwner lt;
static void tc_mm(const void *x,const void *w,float *out,int m,int k,int n){
 if(!lt.handle)checked(cublasLtCreate(&lt.handle));
 LtPlan plan;
 checked(cublasLtMatmulDescCreate(&plan.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
 cublasOperation_t transpose=CUBLAS_OP_T;
 int8_t fast=1;
 auto scale=at::ones({1},at::TensorOptions().device(at::kCUDA).dtype(at::kFloat));
 auto scalar=scale.data_ptr<float>();
 checked(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&scalar,sizeof(scalar)));
 checked(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&scalar,sizeof(scalar)));
 checked(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose)));
 checked(cublasLtMatmulDescSetAttribute(plan.op,CUBLASLT_MATMUL_DESC_FAST_ACCUM,&fast,sizeof(fast)));
 checked(cublasLtMatrixLayoutCreate(&plan.a,CUDA_R_8F_E4M3,k,n,k));
 checked(cublasLtMatrixLayoutCreate(&plan.b,CUDA_R_8F_E4M3,k,m,k));
 checked(cublasLtMatrixLayoutCreate(&plan.d,CUDA_R_32F,n,m,n));
 checked(cublasLtMatmulPreferenceCreate(&plan.pref));
 uint64_t bytes=1<<20;
 checked(cublasLtMatmulPreferenceSetAttribute(plan.pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
 cublasLtMatmulHeuristicResult_t algo{};
 int found=0;
 checked(cublasLtMatmulAlgoGetHeuristic(lt.handle,plan.op,plan.a,plan.b,plan.d,plan.d,plan.pref,1,&algo,&found));
 if(!found)throw std::runtime_error("no E4M3 matmul plan");
 auto scratch=at::empty({int64_t(bytes)},at::TensorOptions().device(at::kCUDA).dtype(at::kByte));
 const float one=1,zero=0;
 checked(cublasLtMatmul(lt.handle,plan.op,&one,w,plan.a,x,plan.b,&zero,nullptr,plan.d,out,plan.d,&algo.algo,scratch.data_ptr(),bytes,nullptr));
}
