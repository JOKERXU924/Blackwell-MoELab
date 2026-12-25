// Numerical replay for the policy shapes observed with SM120 / CUDA 12.8.
// One warp produces one output, including the split-K partial reductions.
template<typename Weight>
__global__ void ordered_projection(Weight w,const float *x,float *y,int m,int n,int k){
 int lane=threadIdx.x%32, index=blockIdx.x*8+threadIdx.x/32;
 if(index>=m*n)return;
 w+=(index%n)*k;x+=(index/n)*k;
 float result=0;
 if(m==1){
  int width=n==3072?16:32;
  if(lane<width)for(int t=lane;t<k;t+=width)result=fmaf(x[t],w[t],result);
  for(int i=width/2;i;i/=2)result+=__shfl_down_sync(0xffffffff,result,i);
 }else if(m<=16){
  if(lane<16)for(int t=0;t<k;t+=256){
   float group=0;
   for(int j=lane;j<256;j+=16)group=fmaf(w[t+j],x[t+j],group);
   result+=group;
  }
  float total=0;
  for(int i=0;i<16;i++)total+=__shfl_sync(0xffffffff,result,i);
  result=total;
 }else{
  for(int t=lane*64;t<k;t+=2048)
   for(int j=t;j<t+64;j++)result=fmaf(w[j],x[j],result);
  float total=0;
  for(int i=0;i<k/64;i++)total+=__shfl_sync(0xffffffff,result,i);
  result=total;
 }
 if(!lane)y[index]=result;
}
