#include <cublas_v2.h>
void exact_release();
void exact_norm(const float*,const float*,float*,int,int,float);
void exact_linear(cublasHandle_t handle,const void*,const void*,float*,int,int,int,const float*,const float*,bool);
void exact_silu(float*,float*,int,int);
void exact_attention(cublasHandle_t handle,const float*,const float*,const float*,float*,const int*,int,int,int);
