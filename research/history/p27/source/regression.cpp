#include "model.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <json.hpp>
#include <numeric>
using namespace std;
using namespace qwen;
extern thread_local int backend;
void load_table(string);
pair<double, double> tolerance(string s) {
  if (s == "embedding")
    return {0, 0};
  if (s.find("rope.") == 0)
    return {1e-6, 1e-6};
  if (s == "logits")
    return {2e-4, 5e-5};
  if (s.find("norm") != string::npos)
    return {2e-5, 2e-5};
  for (string t : {"residual", "output", "swiglu", "up_proj", "down_proj",
                   "gate_proj", "mlp"})
    if (s.find(t) != string::npos)
      return {1e-4, 5e-5};
  return {5e-5, 3e-5};
}
int main(int argc, char **argv) {
  using json = nlohmann::json;
  if (argc != 6)
    return 2;
  json p;
  ifstream("teachers.json") >> p;

  int baseline = stoi(argv[3]), candidate = stoi(argv[4]);
  if (baseline != 0 || (candidate != 1 && candidate != 2)) return 2;
  Weights w(argv[1]);
  Model a(w, 64), b(w, 64);
  ofstream log(argv[5]);
  log.exceptions(ios::failbit | ios::badbit);
  log << "case,start,name,numel,max_abs,rmse,outside_fp32,top1_ref,top1_test\n";
  long long fails = 0, count = 0, top = 0;
  double worst = 0;
  for (auto &t : p["teachers"]) {
    vector<int> ids = t["input_ids"];
    a.reset(t["offset"]);
    b.reset(t["offset"]);
    for (auto &seg : t["segments"]) {
      int start = seg["start"], end = seg["end"];
      vector<int> input(ids.begin() + start, ids.begin() + end);
      map<string, vector<float>> refs;
      auto capture = [&](const string &name, const float *ptr,
                         const vector<int> &shape) {
        int n = accumulate(shape.begin(), shape.end(), 1, multiplies<int>());
        vector<float> v(n);
        check_cuda(cudaMemcpy(v.data(), ptr, n * 4, cudaMemcpyDeviceToHost));
        if (backend == baseline) {
          auto file=std::string(argv[2])+"/"+t["name"].get<string>()+"/"+to_string(start)+"."+name+".f32";
          ifstream f(file,ios::binary);
          vector<float> frozen(n);
          f.read(reinterpret_cast<char*>(frozen.data()),n*4);
          if(!f || f.peek()!=EOF || frozen!=v)throw runtime_error("P19 mismatch "+file);
          refs.emplace(name, move(v));
          return;
        }
        auto &ref = refs.at(name);
        if (ref.size() != n)
          throw runtime_error("shape");
        auto [at, rt] = tolerance(name);
        double mx = 0, ss = 0;
        int bad = 0;
        for (int i = 0; i < n; i++) {
          double err = abs(double(ref[i]) - v[i]);
          if (!isfinite(err))
            throw runtime_error("nonfinite");
          mx = max(mx, err);
          ss += err * err;
          bad += err > at + rt * abs(ref[i]);
        }
        int l = -1, r = -1;
        if (name == "logits") {
          auto arg = [](const vector<float> &u) {
            return max_element(u.end() - Vocab, u.end()) - (u.end() - Vocab);
          };
          l = arg(ref);
          r = arg(v);
          top += l != r;
          worst = max(mx, worst);
        }
        log << t["name"].get<string>() << "," << start << "," << name << ","
            << n << "," << mx << "," << sqrt(ss / n) << "," << bad << "," << l
            << "," << r << "\n";
        refs.erase(name);
        count++;
        fails += bad;
      };
      backend = baseline;
      a.forward(input, capture);
      backend = candidate;
      b.forward(input, capture);
      if (!refs.empty() || a.length() != end || b.length() != end)
        throw runtime_error("length");
    }
  }
  cout << argv[5] << " tensors " << count << " outside " << fails
       << " logits_max " << worst << " top1_diff " << top << endl;
  if (count != 19779)
    return 3;
  return (fails || top) ? 4 : 0;
}