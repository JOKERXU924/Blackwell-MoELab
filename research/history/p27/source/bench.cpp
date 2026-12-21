#include "model.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
using namespace std;
using namespace qwen;
extern thread_local int backend;
int main(int argc,char**argv){
 Weights w("../weights/weights.bin"); Model m(w,540);
 vector<int> modes{0};
 for(int i=1;i<argc;i++) modes.push_back(stoi(argv[i]));
 ofstream log("times.csv"),check("logits.csv");
 log<<"arm,round,n,rep,step,ms,token\n";
 check<<"arm,n,step,maxabs,bad,top1_diff\n";
 using Clock=chrono::steady_clock;
 map<pair<int,int>,vector<float>> refs;
 for(int r=0;r<=3;++r){
  for(int arm:modes)for(int n:{7,12,32,128,512}){
   backend=arm;
   vector<int> x;
   for(int j=0;j<n+8;j++)x.push_back(100+(733*j+17)%10000);
   for(int rep=-1;rep<(r?3:1);rep++){
    m.reset(0);
    for(int j=0;j<=8;j++){
     vector<int>a(x.begin()+(j?n+j-1:0),x.begin()+n+j);
     auto t=Clock::now();
     auto y=m.forward(a);
     int k=max_element(y.begin(),y.end())-y.begin();
     double ms=chrono::duration<double,milli>(Clock::now()-t).count();
     if(m.length()!=n+j||y.size()!=Vocab||!all_of(y.begin(),y.end(),[](float v){return isfinite(v);}))return 2;
     if(rep<0)continue;
     auto key=make_pair(n,j);
     if(!r&&!arm)refs[key]=y;
     auto& z=refs.at(key);
     int diff=k!=max_element(z.begin(),z.end())-z.begin();
     if(!r){
      double maxabs=0;int bad=0;
      for(int i=0;i<Vocab;i++){
       double d=abs(double(y[i])-z[i]);maxabs=max(maxabs,d);
       bad+=d>(n+j<=32?2e-4+5e-5*abs(z[i]):4e-4+1e-4*abs(z[i]));
      }
      check<<arm<<","<<n<<","<<j<<","<<maxabs<<","<<bad<<","<<diff<<endl;
      if(bad)return 3;
     }else log<<arm<<","<<r<<","<<n<<","<<rep<<","<<j<<","<<ms<<","<<k<<"\n";
     if(diff)return 4;
    }
   }
  }
  if(r)rotate(modes.begin(),modes.begin()+1,modes.end());
 }
}
