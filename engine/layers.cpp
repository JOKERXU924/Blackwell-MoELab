#include "model.hpp"
#include <json.hpp>
#include <numeric>
#include <cmath>
#include <fstream>
#include <iostream>
using namespace qwen;
using namespace std;
int main(int argc,char**argv){
 if(argc!=2)return 1;
 Weights w(argv[1]); Model ref(w,80),m(w,80);m.configure(Path::Prefix256);
 nlohmann::json plan;ifstream("teachers.json")>>plan;
 ofstream o("validation/layers.csv");o<<"case,start,tensor,n,max_abs\n";
 int count=0;
 for(auto&t:plan["teachers"]){
 ref.reset(t["offset"]);m.reset(t["offset"]);
 vector<int> x=t["input_ids"];
 for(auto&seg:t["segments"]){
 int begin=seg["start"],end=seg["end"];
 vector<int> ids(x.begin()+begin,x.begin()+end);
 map<string,vector<float>> data;
 bool check=false;
 auto trace=[&](const string&name,const float*p,const vector<int>&shape){
 if(name.find(".probs")!=string::npos)return;
 size_t n=accumulate(shape.begin(),shape.end(),size_t(1),multiplies<size_t>());
 vector<float> v(n);check_cuda(cudaMemcpy(v.data(),p,n*4,cudaMemcpyDeviceToHost));
 if(!check){data.emplace(name,move(v));return;}
 auto &u=data.at(name);if(u.size()!=n)throw runtime_error("size");
 double mx=0;
 for(size_t j=0;j<n;j++){double e=abs(double(v[j])-u[j]);if(!isfinite(e))throw runtime_error(name);mx=max(mx,e);}
 o<<t["name"].get<string>()<<","<<begin<<","<<name<<","<<n<<","<<mx<<endl;
 if(mx!=0)throw runtime_error(name);
 count++;data.erase(name);
 };
 ref.forward(ids,trace);check=true;m.forward(ids,trace);
 if(!data.empty()||m.length()!=end)throw runtime_error("length");
 }}
 m.reset(MaxPosition-1);
 for(int i=0;i<4;i++){
 try{
 if(i==0)m.padded({-1},{0});
 if(i==1)m.padded({1},{0,1});
 if(i==2)m.padded({1},{2});
 if(i==3)m.padded({1,2},{1,1});
 return 2;
 }catch(const invalid_argument&){if(m.length())return 3;}
 }
 m.padded({-1,2},{0,1});if(m.length()!=1)return 4;
 cout<<count<<" tensors bitwise-equivalent numerically, invalid masks and limits OK\n";
}
