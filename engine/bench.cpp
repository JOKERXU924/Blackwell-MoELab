#include "model.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <nvtx3/nvToolsExt.h>
#include <random>
using namespace std;
using namespace qwen;
using IDs = vector<int>;
using F = vector<float>;
using Clock = chrono::steady_clock;
vector<string> names={"sequence","final","prefix128","prefix256"};
Path route[]={Path::Sequence,Path::Final,Path::Prefix128,Path::Prefix256};
void require(bool ok, string m = "invariant") {
  if (!ok)
    throw runtime_error(m);
}
IDs input(int n, int start = 0) {
  IDs v;
  for (int i = start; i < start + n; i++)
    v.push_back(100 + (733 * i + 17) % 10000);
  return v;
}
int arg(const F &v) {
  return max_element(v.end() - Vocab, v.end()) - (v.end() - Vocab);
}
struct Tensors {
  map<string, F> data;
  Trace trace() {
    return [&](const string &name, const float *p, const IDs &size) {
      if (name != "logits" && name.find(".key") == string::npos &&
          name.find(".value") == string::npos &&
          name.find("attention_context") == string::npos)
        return;
      F &v = data[name];
      v.resize(accumulate(size.begin(), size.end(), 1, multiplies<int>()));
      check_cuda(cudaMemcpy(v.data(), p, 4 * v.size(), cudaMemcpyDeviceToHost));
    };
  }
};
ofstream logcsv;
int compare(const string &name, int offset, int past, int rows, Tensors &a,
            Tensors &b) {
  int total = 0;
  require(a.data.size() == 85 && b.data.size() == 85);
  for (auto &[k, v] : a.data) {
    auto &y = b.data.at(k);
    require(v.size() == y.size());
    bool logits = k == "logits";
    int bad = 0;
    double mx = 0;
    for (size_t j = 0; j < v.size(); j++) {
      double e = abs(double(v[j]) - y[j]);
      require(isfinite(e), "nonfinite");
      mx = max(mx, e);
      bad += e > (logits ? 2e-4 + 5e-5 * abs(v[j]) : 5e-5 + 3e-5 * abs(v[j]));
    }
    total += bad;
    logcsv << name << "," << offset << "," << past << "," << rows << "," << k
           << "," << v.size() << "," << mx << "," << bad << ","
           << (logits ? arg(v) : -1) << "," << (logits ? arg(y) : -1) << "\n";
  }
  return total;
}
void validate(const Weights &w, string file) {
  logcsv.open(file);
  logcsv
      << "path,offset,past,rows,tensor,elements,max_abs,bad,ref_token,token\n";
  for (auto parts : vector<IDs>{{1, 1},
                                {7, 1, 1, 1},
                                {31, 1, 1},
                                {32, 1},
                                {33, 1},
                                {127, 1, 3},
                                {128, 1},
                                {129, 1},
                                {63, 67, 129, 1},
                                {257, 1},
                                {512, 1},
                                {1025, 1}}) {
    int cap = accumulate(parts.begin(), parts.end(), 0);
    int off = cap == 260 ? MaxPosition - cap : (cap % 2 ? 127 : 0);
    vector<unique_ptr<Model>> models;
    for (int i = 0; i < 4; i++) {
      auto m = make_unique<Model>(w, cap);
      m->reset(off);
      m->configure(route[i]);
      models.emplace_back(move(m));
    }
    int past = 0;
    for (int rows : parts) {
      IDs ids = input(rows, past);
      Tensors ref;
      models[0]->forward(ids, ref.trace());
      for (int i = 1; i < 4; i++) {

        auto &m = *models[i];
        Tensors test;
        IDs padded{-1};
        vector<unsigned char> mask{0};
        for (int t : ids) {
          padded.push_back(t);
          mask.push_back(1);
          if (t % 13 == 0) {
            padded.push_back(-1);
            mask.push_back(0);
          }
        }
        padded.push_back(-1);
        mask.push_back(0);
        m.padded(padded, mask, test.trace());
        require(m.length() == past + rows);
        int bad = compare(names[i], off, past, rows, ref, test);
        if (bad)
          cerr << names[i] << " " << past << "+" << rows << " bad=" << bad
               << endl;
        if (i>0)
          require(!bad, "stable route");
      }
      past += rows;
      logcsv.flush();
    }
  }
}

struct Event {
  cudaEvent_t e;
  Event() { check_cuda(cudaEventCreate(&e)); }
  ~Event() { cudaEventDestroy(e); }
  void mark() { check_cuda(cudaEventRecord(e)); }
  void wait() { check_cuda(cudaEventSynchronize(e)); }
  float ms(Event &other) {
    float v;
    check_cuda(cudaEventElapsedTime(&v, e, other.e));
    return v;
  }
};
long long ns(Clock::time_point a) {
  return chrono::duration_cast<chrono::nanoseconds>(Clock::now() - a).count();
}
Path mode(int i) { return route[i]; }
void timing(const Weights &w, string dir, int round) {
  bool profile = round == -1;
  ofstream out;
  if (!profile) {
    out.exceptions(ios::failbit | ios::badbit);
    out.open(dir + "/raw.csv");
    out << "round,path,length,sample,stage,step,wall_ns,event_ms,token,epoch_"
           "ns\n"
        << setprecision(10);
  }
  vector<pair<int, int>> jobs;
  for (int len : {7, 32, 128, 512, 1025})
    for (int i = 0; i < 4; i++) {
      if (profile && (len != 32 || !(i == 0 || i == 3)))
        continue;

      jobs.emplace_back(len, i);
    }
  if (!profile)
    shuffle(jobs.begin(), jobs.end(), mt19937(50907 + round));
  Model m(w, 1050);
  Event start, pref, end;
  for (auto [n, i] : jobs) {
    IDs ids = input(n), tokens = input(8, n);
    int repeats = round > 0 ? 5 : 1;
    IDs expected;
    for (int j = -2; j < repeats; j++) {
      m.reset(0);
      long long pre = 0;
      Clock::time_point begin;
      m.configure(mode(i), [&] {
        pref.mark();
        pref.wait();
        pre = ns(begin);
      });
      if (profile && j == 0)
        nvtxRangePushA(names[i].c_str());
      auto epoch = []() {
        return chrono::duration_cast<chrono::nanoseconds>(
                   chrono::system_clock::now().time_since_epoch())
            .count();
      };
      auto t = epoch();
      begin = Clock::now();
      start.mark();
      auto a = m.forward(ids);
      int token = arg(a);
      end.mark();
      end.wait();
      auto tt = ns(begin);
      require(m.length() == n && pre > 0 && tt >= pre);
      auto log = [&](const string &label, int step, long long duration,
                     Event &e, int tok) {
        if (!profile && j >= 0)
          out << round << "," << names[i] << "," << n << "," << j << ","
              << label << "," << step << "," << duration << "," << start.ms(e)
              << "," << tok << "," << t << "\n";
      };
      log("prefill", 0, pre, pref, -1);
      log("ttft", 0, tt, end, token);
      m.configure(mode(i));
      IDs got{token};
      for (int s = 0; s < 8; s++) {
        IDs one{tokens[s]};
        t = epoch();
        begin = Clock::now();
        start.mark();
        auto b = m.forward(one);
        int next = arg(b);
        end.mark();
        end.wait();
        auto elapsed = ns(begin);
        log("decode", s + 1, elapsed, end, next);
        got.push_back(next);
      }
      if (profile && j == 0)
        nvtxRangePop();
      require(m.length() == n + 8);
      if (j == -2)
        expected = got;
      else
        require(got == expected, "unstable tokens");
    }
    if (!profile)
      out.flush();
    cerr << names[i] << " " << n << " OK\n";
  }
}
void actual(const Weights &w, string dir) {
  ofstream log(dir + "/actual.csv");
  log << "path,length,step,logits_max,logits_bad,kv_max,kv_bad,ref_token,"
         "token\n";
  cudaStream_t stream;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  float *buf = nullptr;
  check_cuda(
      cudaMallocHost(&buf, size_t(2) * Layers * Kv * 1040 * sizeof(float)));
  auto snap = [&](Model &m) {
    check_cuda(cudaDeviceSynchronize());
    m.enqueue_snapshot(buf, stream);
    check_cuda(cudaStreamSynchronize(stream));
    return F(buf, buf + size_t(m.length()) * 2 * Kv * Layers);
  };
  auto diff = [](const F &a, const F &b, double at, double rt) {
    require(a.size() == b.size());
    double mx = 0;
    long bad = 0;
    for (size_t j = 0; j < a.size(); j++) {
      double e = abs(double(a[j]) - b[j]);
      require(isfinite(e));
      mx = max(mx, e);
      bad += e > at + rt * abs(a[j]);
    }
    return pair<double, long>(mx, bad);
  };
  for (int n : {7, 32, 128, 512, 1025}) {
    IDs ids = input(n);
    vector<unique_ptr<Model>> models;
    for (int i = 0; i < 4; i++) {
      auto m = make_unique<Model>(w, n + 8);
      m->reset(0);
      m->configure(mode(i));
      models.emplace_back(move(m));
    }
    for (int step = 0; step <= 8; step++) {
      F ref, kv;
      for (int i = 0; i < 4; i++) {

        auto &m = *models[i];
        F l = step ? m.forward(input(1, n + step - 1)) : m.forward(ids);
        require(m.length() == n + step);
        if (!i) {
          ref = l;
          if (step == 0 || step == 8)
            kv = snap(m);
          continue;
        }
        auto [mx, bad] = diff(ref, l, 2e-4, 5e-5);
        double km = -1;
        long kb = -1;
        if (step == 0 || step == 8)
          tie(km, kb) = diff(kv, snap(m), 5e-5, 3e-5);
        log << names[i] << "," << n << "," << step << "," << mx << "," << bad
            << "," << km << "," << kb << "," << arg(ref) << "," << arg(l)
            << endl;
        if (i>0)
          require(!bad && kb <= 0 && arg(ref)==arg(l), "KV/logits gate");
      }
    }
    cerr << "actual " << n << " OK\n";
  }
  check_cuda(cudaFreeHost(buf));
  check_cuda(cudaStreamDestroy(stream));
}
int main(int argc, char **argv) {
  require(argc >= 4);
  int r = stoi(argv[3]);
  string dir = argv[2];
  if (r == -3) {
    mask_test();
    return 0;
  }
  Weights w(argv[1]);
  if (r == -2) {
    mask_test();
    validate(w, dir + "/trace.csv");
    actual(w, dir);
  } else
    timing(w, dir, r);
}
