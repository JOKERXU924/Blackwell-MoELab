#include "requests.hpp"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>

namespace qwen {
namespace {
std::atomic<size_t> stream_count{0}, event_count{0}, host_bytes{0};
std::atomic<uint64_t> next_generation{1};
uint64_t fresh() {
  auto g = next_generation.load();
  do {
    if (g == UINT64_MAX)
      throw std::overflow_error("generation exhausted");
  } while (!next_generation.compare_exchange_weak(g, g + 1));
  return g;
}
struct Stream {
  cudaStream_t handle{};
  Stream() {
    check_cuda(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking));
    ++stream_count;
  }
  ~Stream() {
    if (cudaStreamDestroy(handle) == cudaSuccess)
      --stream_count;
  }
  Stream(const Stream &) = delete;
};
struct Fence {
  cudaEvent_t handle{};
  Fence() {
    check_cuda(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming));
    ++event_count;
  }
  ~Fence() {
    if (cudaEventDestroy(handle) == cudaSuccess)
      --event_count;
  }
  Fence(const Fence &) = delete;
};
struct Slot {
  Info info;
  Model model;
  Stream reader;
  Fence consumed;
  std::shared_ptr<Snapshot> copy;
  bool inject = false, recorded = false;
  Slot(const Weights &w, int capacity) : model(w, capacity) {}
  ~Slot() {
    // A failed fence record also needs draining before buffers disappear.
    if (info.pending && cudaStreamSynchronize(reader.handle) != cudaSuccess)
      std::terminate();
  }
  bool poll(bool wait) {
    if (!info.pending)
      return true;
    auto status = !recorded ? cudaStreamSynchronize(reader.handle)
                            : (wait ? cudaEventSynchronize(consumed.handle)
                                    : cudaEventQuery(consumed.handle));
    if (status == cudaErrorNotReady)
      return false;
    check_cuda(status);
    info.pending = false;
    return true;
  }
  void reclaim() {
    if (info.pending || info.owned)
      throw std::logic_error("live slot");
    copy.reset();
    model.reset(0);
    info = Info{};
    inject = false;
    recorded = false;
  }
  void validate(bool first, size_t n) const {
    if (info.state != (first ? State::Created : State::Ready) || info.pending || copy)
      throw std::logic_error("wrong state or consumer pending");
    if (!n || n > info.capacity - info.committed)
      throw std::length_error("request capacity");
  }
  Logits run(const std::vector<int> &ids, bool first) {
    validate(first, ids.size());
    if (std::any_of(ids.begin(), ids.end(),
                    [](int id) { return id < 0 || id >= Vocab; }))
      throw std::invalid_argument("token id");
    try {
      // The producer is synchronous: P03 copies the final logits to host.
      // Publish a length only after the entire step has succeeded.
      Logits result;
      for (size_t i = 0; i < ids.size(); i += 128) {
        auto end = std::min(i + 128, ids.size());
        result =
            model.forward(std::vector<int>(ids.begin() + i, ids.begin() + end));
      }
      if (inject)
        throw std::runtime_error("injected before commit");
      if (size_t(model.length()) != info.committed + ids.size())
        throw std::logic_error("commit invariant");
      info.committed += ids.size();
      info.state = State::Ready;
      return result;
    } catch (...) {
      info.state = State::Failed;
      // Never recycle a partially written cache until the producer stopped.
      if (cudaStreamSynchronize(nullptr) != cudaSuccess)
        std::terminate();
      throw;
    }
  }
};
void terminal(Slot &s, State target) {
  auto state = s.info.state;
  if (state != State::Ready &&
      !(state == State::Created && target != State::Completed))
    throw std::logic_error("invalid terminal transition");
  s.info.state = target;
}
} // namespace
Snapshot::Snapshot(size_t n) : bytes(n) {
  check_cuda(cudaMallocHost(&data, bytes));
  host_bytes += bytes;
}
Snapshot::~Snapshot() {
  if (cudaFreeHost(data) == cudaSuccess)
    host_bytes -= bytes;
}

struct Core {
  std::shared_ptr<const Weights> weights;
  int capacity;
  std::vector<std::unique_ptr<Slot>> slots;
  Slot &get(Key key) const {
    if (key.slot_id >= slots.size())
      throw std::invalid_argument("slot id");
    auto &slot = *slots[key.slot_id];
    const auto &i = slot.info;
    if (!i.owned || i.key.request_id != key.request_id ||
        i.key.generation != key.generation)
      throw std::invalid_argument("stale request");
    return slot;
  }
  void release(Key key) noexcept {
    auto &s = get(key);
    if (s.info.state == State::Created || s.info.state == State::Ready)
      s.info.state = State::Cancelled;
    s.info.owned = false;
    s.info.state = State::Retiring;
    if (!s.info.pending)
      s.reclaim();
  }
};
void Request::release() noexcept {
  if (core_) {
    core_->release(key_);
    core_.reset();
  }
}
Request::~Request() { release(); }
Request &Request::operator=(Request &&r) noexcept {
  if (this != &r) {
    release();
    core_ = std::move(r.core_);
    key_ = r.key_;
  }
  return *this;
}

Pool::Pool(std::shared_ptr<const Weights> w, size_t slots, int cap)
    : core_(std::make_shared<Core>()) {
  if (!w || !slots || cap <= 0 || cap > MaxPosition)
    throw std::invalid_argument("pool size");
  core_->weights = std::move(w);
  core_->capacity = cap;
  for (size_t i = 0; i < slots; i++)
    core_->slots.emplace_back(std::make_unique<Slot>(*core_->weights, cap));
}
Request Pool::create(uint64_t id, int cap, int offset) {
  if (cap <= 0 || cap > core_->capacity || offset < 0 ||
      offset > MaxPosition - cap)
    throw std::invalid_argument("invalid request limits");
  collect();
  size_t index = core_->slots.size();
  for (size_t j = 0; j < core_->slots.size(); ++j) {
    auto &i = core_->slots[j]->info;
    if (i.state == State::Free)
      index = std::min(index, j);
    else if (i.key.request_id == id)
      throw std::invalid_argument("duplicate request id");
  }
  if (index == core_->slots.size())
    throw std::length_error("slots exhausted");
  auto &s = *core_->slots[index];
  Key k{id, index, fresh()};
  s.model.reset(offset);
  s.info = {k, 0, size_t(cap), State::Created, offset, true, false};
  return Request(core_, k);
}
Info Pool::inspect(Key k) const { return core_->get(k).info; }
Logits Pool::prefill(Key k, const std::vector<int> &v) {
  return core_->get(k).run(v, true);
}
Logits Pool::decode(Key k, int token) {
  return core_->get(k).run({token}, false);
}
std::vector<Reply> Pool::batch(const std::vector<Step> &steps) {
  std::set<size_t> seen;
  for (auto &x : steps) {
    core_->get(x.key).validate(false, 1);
    if (!seen.insert(x.key.slot_id).second || x.token < 0 || x.token >= Vocab)
      throw std::invalid_argument("duplicate or invalid step");
  }
  std::vector<Reply> replies;
  replies.reserve(steps.size());
  for (auto &x : steps)
    replies.push_back({x.key, decode(x.key, x.token)});
  return replies;
}
void Pool::complete(Key k) { terminal(core_->get(k), State::Completed); }
void Pool::cancel(Key k) { terminal(core_->get(k), State::Cancelled); }
void Pool::fail(Key k) { terminal(core_->get(k), State::Failed); }
void Pool::inject_after_forward(Key k) { core_->get(k).inject = true; }
void Pool::snapshot(Key k) { snapshot_for_test(k, nullptr, nullptr); }
void Pool::snapshot_for_test(Key k, cudaHostFn_t fn, void *arg) {
  auto &s = core_->get(k);
  if (s.info.state != State::Ready || s.copy)
    throw std::logic_error("snapshot state");
  s.copy = std::make_shared<Snapshot>(s.info.committed * TokenBytes);
  s.recorded = false;
  s.info.pending = true;
  try {
    if (fn)
      check_cuda(cudaLaunchHostFunc(s.reader.handle, fn, arg));
    s.model.enqueue_snapshot(s.copy->data, s.reader.handle);
    check_cuda(cudaEventRecord(s.consumed.handle, s.reader.handle));
    s.recorded = true;
  } catch (...) {
    s.info.state = State::Failed;
    s.poll(true);
    throw;
  }
}
std::shared_ptr<const Snapshot> Pool::take(Key k) {
  auto &s = core_->get(k);
  if (!s.copy || s.info.state != State::Ready)
    throw std::logic_error("no readable copy");
  s.poll(true);
  return std::move(s.copy);
}
void Pool::collect(bool wait) {
  for (auto &ptr : core_->slots) {
    auto &s = *ptr;
    if (s.poll(wait) && s.info.state == State::Retiring)
      s.reclaim();
  }
}
Stats Pool::stats() const {
  Stats r;
  r.reserved_bytes = core_->slots.size() * core_->capacity * TokenBytes;
  for (auto &ptr : core_->slots) {
    auto &i = ptr->info;
    r.owners += i.owned;
    r.retiring += i.state == State::Retiring;
    r.inflight += i.pending;
    if (i.owned) {
      r.committed_bytes += i.committed * TokenBytes;
      r.logical_bytes += i.capacity * TokenBytes;
    }
    if (ptr->copy)
      r.pinned_bytes += ptr->copy->bytes;
  }
  return r;
}
size_t Pool::streams() { return stream_count; }
size_t Pool::events() { return event_count; }
size_t Pool::pinned() { return host_bytes; }
} // namespace qwen
