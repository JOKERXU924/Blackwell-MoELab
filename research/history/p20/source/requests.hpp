#pragma once
#include "model.hpp"
#include <cstdint>
#include <utility>

namespace qwen {
constexpr size_t TokenBytes = 2ull * Layers * Kv * sizeof(float);
enum class State {
  Free,
  Created,
  Ready,
  Completed,
  Cancelled,
  Failed,
  Retiring
};
struct Key {
  uint64_t request_id;
  size_t slot_id;
  uint64_t generation;
};
struct Info {
  Key key{};
  size_t committed = 0, capacity = 0;
  State state = State::Free;
  int offset = 0;
  bool owned = false, pending = false;
};
struct Stats {
  size_t owners = 0, retiring = 0, inflight = 0, committed_bytes = 0,
         logical_bytes = 0, reserved_bytes = 0, pinned_bytes = 0;
};
struct Snapshot {
  explicit Snapshot(size_t n);
  ~Snapshot();
  Snapshot(const Snapshot &) = delete;
  Snapshot &operator=(const Snapshot &) = delete;
  float *data = nullptr;
  size_t bytes;
};
struct Core;
class Request {
  friend class Pool;
  std::shared_ptr<Core> core_;
  Key key_;
  Request(std::shared_ptr<Core> c, Key k) : core_(std::move(c)), key_(k) {}

public:
  Request(Request &&) noexcept = default;
  Request &operator=(Request &&) noexcept;
  Request(const Request &) = delete;
  ~Request();
  Key key() const { return key_; }
  void release() noexcept;
};
using Logits = std::vector<float>;
struct Step {
  Key key;
  int token;
};
struct Reply {
  Key key;
  Logits logits;
};
// Single host dispatcher. No GPU pointer is given to a request holder.
class Pool {
  std::shared_ptr<Core> core_;

public:
  Pool(std::shared_ptr<const Weights>, size_t slots, int slot_capacity);
  Pool(const Pool &) = delete;
  Pool &operator=(const Pool &) = delete;
  Request create(uint64_t request_id, int capacity, int offset = 0);
  Info inspect(Key) const;
  Logits prefill(Key, const std::vector<int> &);
  Logits decode(Key, int);
  std::vector<Reply> batch(const std::vector<Step> &);
  void complete(Key);
  void cancel(Key);
  void fail(Key);
  void snapshot(Key);
  std::shared_ptr<const Snapshot> take(Key);
  void collect(bool wait = false);
  Stats stats() const;
  static size_t streams();
  static size_t events();
  static size_t pinned();
  // Test-only hooks, never used for reference inference.
  void inject_after_forward(Key);
  void snapshot_for_test(Key, cudaHostFn_t, void *);
};
} // namespace qwen
