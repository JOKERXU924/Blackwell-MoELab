#include "requests.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <openssl/sha.h>
#include <random>
#include <stdexcept>
#include <thread>

using namespace qwen;
using namespace std;
namespace {
void require(bool ok, const string &what) {
  if (!ok)
    throw runtime_error(what);
}
template <class E = logic_error, class F> void rejects(F f) {
  try {
    f();
  } catch (const E &) {
    return;
  }
  throw runtime_error("missing expected rejection");
}
ofstream trend;
void sample(string tag, const Pool *p = nullptr) {
  Stats r = p ? p->stats() : Stats{};
  size_t free, total;
  check_cuda(cudaMemGetInfo(&free, &total));
  cudaMemPool_t pool;
  int dev;
  uint64_t reserved = 0, used = 0;
  check_cuda(cudaGetDevice(&dev));
  check_cuda(cudaDeviceGetDefaultMemPool(&pool, dev));
  check_cuda(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent,
                                     &reserved));
  check_cuda(
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
  trend << tag << ',' << r.owners << ',' << r.retiring << ',' << r.inflight
        << ',' << r.logical_bytes << ',' << r.committed_bytes << ','
        << r.reserved_bytes << ',' << Pool::pinned() << ',' << Pool::streams()
        << ',' << Pool::events() << ',' << DeviceBuffer::live_count() << ','
        << DeviceBuffer::live_bytes() << ',' << reserved << ',' << used << ','
        << total - free << endl;
}
using Hash = array<unsigned char, SHA256_DIGEST_LENGTH>;
Hash digest(const float *p, size_t n) {
  Hash h{};
  SHA256(reinterpret_cast<const unsigned char *>(p), n, h.data());
  return h;
}
struct Result {
  Hash logits, kv;
};
struct Case {
  uint64_t id;
  int offset;
  vector<int> prompt, steps;
  vector<Result> expected;
  void reference(const Weights &w) {
    Model m(w, int(prompt.size() + steps.size()));
    m.reset(offset);
    cudaStream_t reader = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking));
    struct Drain {
      cudaStream_t s;
      ~Drain() { cudaStreamDestroy(s); }
    } drain{reader};
    for (size_t j = 0; j <= steps.size(); ++j) {
      auto out = m.forward(j ? vector<int>{steps[j - 1]} : prompt);
      Snapshot snap(m.length() * TokenBytes);
      try {
        m.enqueue_snapshot(snap.data, reader);
        check_cuda(cudaStreamSynchronize(reader));
      } catch (...) {
        cudaStreamSynchronize(reader);
        throw;
      }
      expected.push_back({digest(out.data(), out.size() * sizeof(float)),
                          digest(snap.data, snap.bytes)});
    }
  }
};
size_t checks = 0, bytes = 0;
void match(Pool &p, Key key, const Case &c, size_t j, const Logits &logits) {
  auto r = p.inspect(key);
  require(r.state == State::Ready && r.committed == c.prompt.size() + j &&
              r.offset == c.offset && key.request_id == c.id &&
              logits.size() == Vocab,
          "request metadata");
  require(digest(logits.data(), logits.size() * sizeof(float)) ==
              c.expected.at(j).logits,
          "logits diverged");
  p.snapshot(key);
  auto snap = p.take(key);
  require(snap->bytes == r.committed * TokenBytes &&
              digest(snap->data, snap->bytes) == c.expected.at(j).kv,
          "KV diverged");
  bytes += snap->bytes;
  ++checks;
}
struct Gate {
  atomic<bool> open{false}, timed_out{false};
  static void CUDART_CB wait(void *data) {
    auto &g = *static_cast<Gate *>(data);
    auto end = chrono::steady_clock::now() + chrono::seconds(12);
    while (!g.open) {
      if (chrono::steady_clock::now() > end) {
        g.timed_out = true;
        break;
      }
      this_thread::sleep_for(chrono::milliseconds(1));
    }
  }
};
void edges(shared_ptr<Weights> w) {
  Gate gate;
  Pool p(w, 1, 8);
  rejects([&] { p.create(1, 0); });
  rejects([&] { p.create(1, 9); });
  rejects([&] { p.create(1, 8, MaxPosition - 7); });
  auto r = p.create(42, 3, MaxPosition - 3);
  Key k = r.key();
  rejects([&] { p.create(42, 1); });
  rejects<length_error>([&] { p.create(43, 1); });
  rejects([&] { p.decode(k, 2); });
  rejects([&] { p.complete(k); });
  rejects([&] { p.prefill(k, {}); });
  rejects([&] { p.prefill(k, {1, 2, 3, 4}); });
  rejects([&] { p.prefill(k, {Vocab}); });
  require(!p.inspect(k).committed, "bad prefill committed");
  p.prefill(k, {1, 2});
  rejects([&] { p.prefill(k, {2}); });
  rejects([&] { p.decode(k, -1); });
  rejects([&] { p.batch({{k, 1}, {k, 2}}); });
  rejects([&] { p.batch({{k, 1}, {{42, 5, k.generation}, 2}}); });
  require(p.inspect(k).committed == 2, "bad batch advanced request");
  p.decode(k, 3);
  rejects<length_error>([&] { p.decode(k, 4); });
  p.complete(k);
  rejects([&] { p.decode(k, 1); });
  rejects([&] { p.cancel(k); });
  r.release();
  r.release();
  auto b = p.create(42, 8);
  Key next = b.key();
  require(next.slot_id == k.slot_id && next.generation != k.generation,
          "ABA generation");
  p.prefill(next, {99});
  rejects<invalid_argument>([&] { p.decode(k, 3); });
  rejects<invalid_argument>([&] { p.cancel(k); });
  rejects<invalid_argument>([&] {
    p.inspect({43, next.slot_id, next.generation});
  });
  require(p.inspect(next).committed == 1, "stale write");
  cout
      << "PASS bounds, exhaustion, duplicate batch, terminal, stale generation "
      << k.generation << " -> " << next.generation << endl;
  p.snapshot_for_test(next, Gate::wait, &gate);
  // No CUDA allocations or blocking CUDA calls while this gate is closed.
  p.cancel(next);
  b.release();
  p.collect();
  auto s = p.stats();
  require(s.owners == 0 && s.retiring == 1 && s.inflight == 1 &&
              s.pinned_bytes == TokenBytes,
          "early reuse");
  rejects<invalid_argument>([&] { p.inspect(next); });
  rejects<length_error>([&] { p.create(77, 8); });
  gate.open = true;
  p.collect(true);
  require(!gate.timed_out && !p.stats().retiring && !Pool::pinned(), "drain");
  cout << "PASS cancelled owner=0 retiring=1 pending=1 blocked reuse until "
          "consumer event"
       << endl;
  auto f = p.create(77, 8);
  p.prefill(f.key(), {3, 2});
  p.inject_after_forward(f.key());
  rejects<runtime_error>([&] { p.decode(f.key(), 1); });
  auto failed = p.inspect(f.key());
  require(failed.state == State::Failed && failed.committed == 2,
          "failed transaction published");
  rejects([&] { p.decode(f.key(), 1); });
  f.release();
  auto recovered = p.create(77, 8);
  auto out = p.prefill(recovered.key(), {3, 2});
  Model ref(*w, 8);
  require(ref.forward({3, 2}) == out, "reuse after failure");
  p.snapshot(recovered.key());
  p.fail(recovered.key());
  recovered.release();
  p.collect(true);
  cout << "PASS injected failure committed=2, rollback by discard, "
          "reallocation, failure during consumer"
       << endl;
  {
    auto a = p.create(55, 4);
    p.cancel(a.key());
  }
  {
    auto a = p.create(56, 4);
    auto moved = std::move(a);
    p.prefill(moved.key(), {13});
    p.snapshot(moved.key());
  }
  p.collect(true);
  require(!p.stats().owners && !Pool::pinned(), "RAII release");
}
// Keep other requests live while replacing individual request IDs in place.
void churn(shared_ptr<Weights> w, int rounds, unsigned seed) {
  struct Live {
    Request owner;
    Case test;
    size_t next = 0;
  };
  mt19937 rng(seed ^ 0xbadc0de);
  Pool p(w, 3, 24);
  const auto baseline = DeviceBuffer::live_bytes();
  vector<Live> live;
  size_t replacements = 0, cancelled = 0, failed = 0, done = 0, reads = 0;
  auto install = [&](size_t index) {
    Case c{700 + index, int(rng() % 512)};
    for (int j = 1 + rng() % 9; j; j--)
      c.prompt.push_back(rng() % Vocab);
    for (int j = 1 + rng() % 5; j; j--)
      c.steps.push_back(rng() % Vocab);
    c.reference(*w);
    auto owner = p.create(c.id, c.prompt.size() + c.steps.size(), c.offset);
    auto k = owner.key();
    match(p, k, c, 0, p.prefill(k, c.prompt));
    return Live{std::move(owner), std::move(c), 0};
  };
  for (size_t i = 0; i < 3; i++)
    live.push_back(install(i));
  for (int i = 0; i < rounds * 3; ++i) {
    int index = rng() % 3;
    auto &item = live[index];
    auto key = item.owner.key();
    auto &c = item.test;
    auto action = rng() % 6;
    if (i == 0)
      action = 0;
    if (i == 1)
      action = 1;
    if (action == 0) {
      p.snapshot(key);
      ++reads;
      p.cancel(key);
      ++cancelled;
    } else if (action == 1) {
      p.inject_after_forward(key);
      rejects<runtime_error>([&] { p.decode(key, c.steps.at(item.next)); });
      require(p.inspect(key).committed == c.prompt.size() + item.next,
              "failure committed");
      ++failed;
    } else {
      auto out = p.decode(key, c.steps.at(item.next));
      match(p, key, c, ++item.next, out);
      if (item.next < c.steps.size())
        continue;
      p.complete(key);
      ++done;
    }
    item.owner.release();
    rejects<invalid_argument>([&] { p.decode(key, 0); });
    if (i < 2)
      sample("released_" + to_string(i), &p);
    p.collect(true);
    item = install(index);
    require(item.owner.key().generation != key.generation &&
                item.owner.key().slot_id == key.slot_id,
            "reuse identity");
    rejects<invalid_argument>([&] { p.cancel(key); });
    ++replacements;
    // Validate even the untouched peers, including all cached layers.
    for (auto &peer : live) {
      p.snapshot(peer.owner.key());
      auto saved = p.take(peer.owner.key());
      require(saved->bytes ==
                      (peer.test.prompt.size() + peer.next) * TokenBytes &&
                  digest(saved->data, saved->bytes) ==
                      peer.test.expected[peer.next].kv,
              "peer overwritten");
    }
    require(DeviceBuffer::live_bytes() == baseline, "device allocation drift");
    if (replacements % 10 == 0)
      sample("reuse_" + to_string(replacements), &p);
  }
  live.clear();
  p.collect(true);
  sample("churn_drained", &p);
  require(!p.stats().owners && !p.stats().retiring && !p.stats().inflight &&
              !Pool::pinned(),
          "churn cleanup");
  cout << "PASS churn replacements=" << replacements
       << " cancelled=" << cancelled << " injected=" << failed
       << " completed=" << done << " stale_rejections=" << 2 * replacements
       << " peer_KV_checks=" << 3 * replacements << " async_release=" << reads
       << endl;
}

void outlive(shared_ptr<Weights> w) {
  auto owner = [&] {
    Pool short_lived(w, 1, 5);
    auto h = short_lived.create(700, 5);
    short_lived.prefill(h.key(), {3, 4});
    short_lived.snapshot(h.key());
    return h;
  }();
  require(Pool::streams() == 1 && Pool::events() == 1,
          "premature pool destruction");
  owner.release();
  require(!Pool::streams() && !Pool::events() && !Pool::pinned(),
          "last owner drain");
  cout << "PASS last owner outlives pool facade, drains pending consumer"
       << endl;
}
void exercise(shared_ptr<Weights> w, int rounds, unsigned seed) {
  mt19937 rng(seed);
  Pool p(w, 3, 24);
  const auto baseline = DeviceBuffer::live_bytes();
  sample("empty_pool", &p);
  for (int round = 0; round < rounds; round++) {
    vector<Case> cases;
    for (int j = 0; j < 3; j++) {
      int len = round ? 1 + rng() % 12 : j * 2 + 1;
      int steps = round ? 1 + rng() % 6 : j + 1;
      Case c{uint64_t(100 + j), int(rng() % 256)};
      for (int t = 0; t < len; t++)
        c.prompt.push_back(rng() % Vocab);
      for (int t = 0; t < steps; t++)
        c.steps.push_back(rng() % Vocab);
      c.reference(*w);
      cases.push_back(std::move(c));
    }
    vector<Request> owners;
    vector<int> active;
    for (int j = 0; j < 3; ++j) {
      auto &c = cases[j];
      owners.emplace_back(
          p.create(c.id, c.prompt.size() + c.steps.size(), c.offset));
      auto k = owners.back().key();
      match(p, k, c, 0, p.prefill(k, c.prompt));
      active.push_back(j);
    }
    sample("prefill_" + to_string(round), &p);
    size_t step = 0;
    while (!active.empty()) {
      if (round)
        shuffle(active.begin(), active.end(), rng);
      else
        reverse(active.begin(), active.end());
      vector<Step> batch;
      for (int idx : active)
        batch.push_back({owners[idx].key(), cases[idx].steps.at(step)});
      auto replies = p.batch(batch);
      ++step;
      vector<int> keep;
      if (!round)
        cout << "batch " << step << " order";
      for (size_t pos = 0; pos < replies.size(); ++pos) {
        int j = active.at(pos);
        Key k = owners[j].key();
        if (!round)
          cout << " " << k.request_id;
        require(replies[pos].key.request_id == k.request_id &&
                    replies[pos].key.generation == k.generation,
                "batch routing");
        match(p, k, cases[j], step, replies[pos].logits);
        if (step == cases[j].steps.size()) {
          p.complete(k);
          owners[j].release();
        } else if (round && rng() % 4 == 0) {
          p.cancel(k);
          owners[j].release();
        } else
          keep.push_back(j);
      }
      if (!round)
        cout << endl;
      active = std::move(keep);
    }
    p.collect(true);
    sample("drained_" + to_string(round), &p);
    auto s = p.stats();
    require(!s.logical_bytes && !s.committed_bytes && !s.owners &&
                !s.retiring && !s.inflight && !Pool::pinned() &&
                baseline == DeviceBuffer::live_bytes(),
            "not at baseline");
    cout << "round " << round << " checks=" << checks
         << " active=0 reserved=" << s.reserved_bytes << endl;
  }
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc != 6)
      throw invalid_argument("lifecycle WEIGHTS GPU ROUNDS SEED TREND.csv");
    int rounds = stoi(argv[3]);
    unsigned seed = stoul(argv[4]);
    require(rounds > 0, "rounds");
    check_cuda(cudaSetDevice(stoi(argv[2])));
    trend.open(argv[5]);
    trend.exceptions(ios::failbit | ios::badbit);
    trend << "phase,owners,retiring,pending,logical_bytes,committed_bytes,kv_"
             "reserved,pinned,streams,events,device_buffers,device_bytes,cuda_"
             "pool_reserved,cuda_pool_used,gpu_used"
          << endl;
    sample("initial");
    auto w = make_shared<Weights>(argv[1]);
    auto weight_bytes = DeviceBuffer::live_bytes();
    cout << "seed=" << seed << " rounds=" << rounds
         << " weights=" << weight_bytes << endl;
    sample("weights");
    edges(w);
    outlive(w);
    sample("after_edges");
    exercise(w, rounds, seed);
    churn(w, rounds, seed);
    sample("after_pool");
    require(DeviceBuffer::live_bytes() == weight_bytes && !Pool::streams() &&
                !Pool::events() && !Pool::pinned(),
            "live resources");
    w.reset();
    check_cuda(cudaDeviceSynchronize());
    sample("final");
    require(!DeviceBuffer::live_bytes() && !DeviceBuffer::live_count(),
            "GPU buffers retained");
    cout << "PASS checks=" << checks << " KV_bytes=" << bytes
         << " logits_elements=" << checks * Vocab << " final_resources=0"
         << endl;
    return 0;
  } catch (const exception &e) {
    cerr << "FAIL " << e.what() << endl;
    return 1;
  }
}
