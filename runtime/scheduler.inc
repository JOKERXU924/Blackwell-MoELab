J status() {
  return {{"active", active.size()},
          {"waiting", pending.size()},
          {"free", free.size()},
          {"pages", pages},
          {"reserved", credit},
          {"block", block},
          {"model", moe ? "olmoe" : "qwen3"},
          {"mode", mode},
          {"w4_calls", n4},
          {"w4_fused",fused4},
          {"fp8_calls", n8}};
}
J submit(const J &j) {
  require(ids.size() < 128, "queue full");
  string id = j.at("id");
  auto prompt = j.at("tokens").get<vector<int>>();
  int cap = j.at("max_tokens"), off = j.value("offset", 0);
  require(!id.empty() && id.size() <= 128 && !ids.count(id),
          "duplicate or invalid id");
  require(cap > 0 && cap <= limit && !prompt.empty() && off >= 0 &&
              off <= limit && prompt.size() <= limit &&
              int(prompt.size()) + off + cap - 1 <= limit,
          "context");
  for (int t : prompt)
    require(t >= 0 && t < vocab, "token id");
  int need = divup(int(prompt.size()) + cap - 1);
  require(need <= pages, "page capacity");
  int draft = j.value("draft", 0);
  require(draft >= 0 && draft <= 8, "draft limit");
  uint64_t gen = next++;
  pending.push_back({id,
                     gen,
                     move(prompt),
                     {},
                     {},
                     cap,
                     0,
                     off,
                     need,
                     j.value("ignore_eos", false),
                     draft});
  ids.insert(id);
  return {{"generation", gen}, {"id", id}};
}
void release(Request &r) {
  free.insert(free.end(), r.blocks.begin(), r.blocks.end());
  credit -= r.need;
  ids.erase(r.id);
}
J cancel(const J &j) {
  string id = j.at("id");
  uint64_t g = j.at("generation");
  for (auto it = active.begin(); it != active.end(); ++it)
    if (it->id == id && it->gen == g) {
      release(*it);
      active.erase(it);
      return status();
    }
  for (auto it = pending.begin(); it != pending.end(); ++it)
    if (it->id == id && it->gen == g) {
      ids.erase(id);
      pending.erase(it);
      return status();
    }
  throw runtime_error("stale generation");
}
J tick(bool trace) {
  while (active.size() < size_t(slots) && !pending.empty() &&
         credit + pending.front().need <= pages) {
    credit += pending.front().need;
    active.push_back(move(pending.front()));
    pending.pop_front();
  }
  if (active.empty())
    return {{"events", J::array()}, {"state", status()}};
  vector<Row> rows;
  vector<int> pt(active.size() * divup(limit), -1), end;
  J events = J::array(), routes = J::array();
  for (int i = 0; i < int(active.size()); i++) {
    auto &r = active[i];
    int avail = budget - int(rows.size()) - (int(active.size()) - i - 1);
    int remaining = int(r.prompt.size()) - r.pos;
    int count = remaining > 0 ? min({remaining, chunk, avail}) : 1;
    vector<int> proposals;
    if (remaining <= 0 && r.draft > 0) {
      vector<int> history = r.prompt;
      history.insert(history.end(), r.generated.begin(), r.generated.end());
      int total = history.size();
      int allowed =
          min({avail - 1, r.draft, r.cap - int(r.generated.size()) - 1});
      for (int len = min(6, total - 1);
           len >= 1 && proposals.empty() && allowed > 0; len--) {
        for (int at = total - len - 1; at >= 0; at--) {
          if (equal(history.end() - len, history.end(), history.begin() + at)) {
            int first = at + len;
            proposals.assign(history.begin() + first,
                             history.begin() + min(total, first + allowed));
            break;
          }
        }
      }
      count += proposals.size();
    }
    while (int(r.blocks.size()) < divup(r.pos + count)) {
      require(!free.empty(), "credit invariant");
      r.blocks.push_back(free.back());
      free.pop_back();
    }
    copy(r.blocks.begin(), r.blocks.end(), pt.begin() + i * divup(limit));
    for (int j = 0; j < count; j++)
      rows.push_back({remaining > 0
                          ? r.prompt[r.pos + j]
                          : (j ? proposals[j - 1] : r.generated.back()),
                      r.pos + j, i, r.offset});
    end.push_back(rows.size());
  }
  // Synchronous logits copy fences all page writes and reads before retirement.
  auto out = forward(rows, pt, routes);
  ofstream cache;
  if (trace) {
    ofstream f("logits.f32", ios::binary);
    f.write((char *)out.data(), out.size() * 4);
    require(bool(f), "logits dump");
    cache.open("kv.f32", ios::binary);
  }
  vector<Request> keep;
  for (int i = 0; i < int(active.size()); i++) {
    auto &r = active[i];
    int n = end[i] - (i ? end[i - 1] : 0);
    J e = {{"id", r.id},
           {"generation", r.gen},
           {"phase", r.pos < int(r.prompt.size()) ? "prefill" : "decode"},
           {"count", n},
           {"pages", r.blocks}};
    bool done = false;
    int used = n;
    bool decode = r.pos >= int(r.prompt.size());
    int accepted = 0;
    if (r.pos + n >= int(r.prompt.size())) {
      J tokens = J::array();
      for (int j = decode ? 0 : n - 1; j < n; j++) {
        auto b = out.begin() + size_t(end[i] - n + j) * vocab;
        int token = max_element(b, b + vocab) - b;
        r.generated.push_back(token);
        tokens.push_back(token);
        used = j + 1;
        bool match = j + 1 < n && rows[end[i] - n + j + 1].token == token;
        if (match)
          accepted++;
        if (!r.ignore && (token == eos || (!moe && token == 151643))) {
          e["finish"] = "eos";
          done = true;
        } else if (int(r.generated.size()) == r.cap) {
          e["finish"] = "length";
          done = true;
        }
        if (done || !match)
          break;
      }
      e["tokens"] = tokens;
      e["token"] = tokens.back();
    }
    r.pos += used;
    e["committed"] = r.pos;
    e["proposed"] = decode ? n - 1 : 0;
    e["accepted"] = accepted;
    e["rollback"] = n - used;
    while (int(r.blocks.size()) > divup(r.pos)) {
      free.push_back(r.blocks.back());
      r.blocks.pop_back();
    }
    e["pages"] = r.blocks;
    if (trace) {
      dump(r, cache);
      require(bool(cache), "KV dump");
    }
    events.push_back(e);
    if (done)
      release(r);
    else
      keep.push_back(move(r));
  }
  active.swap(keep);
  if (active.size() > 1)
    rotate(active.begin(), active.begin() + 1, active.end());
  return {{"events", events},
          {"routes", routes},
          {"state", status()},
          {"rows", rows.size()}};
}
