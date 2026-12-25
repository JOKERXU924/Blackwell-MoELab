// Only for trusted offline handoff tools. The public control service does not
// expose this op.
J restore(const J &j) {
  require(active.empty() && pending.empty(), "restore needs idle worker");
  int t = j.at("first");
  require(t >= 0 && t < vocab, "first token");
  int n = j.at("tokens").size();
  require(n > 0 && n <= limit && j.at("max_tokens").get<int>() >= 2,
          "handoff limits");
  ifstream f("received.f32", ios::binary);
  require(f && fs::file_size("received.f32") ==
                   size_t(layers) * 2 * n * kv * sizeof(float),
          "KV size");
  vector<float> data(block * kv);
  J ret = submit(j);
  auto &r = pending.front();
  try {
    for (int i = 0; i < divup(n); i++) {
      r.blocks.push_back(free.back());
      free.pop_back();
    }
    for (int l = 0; l < layers; l++)
      for (float *base : {keys.p, values.p}) {
        for (int t0 = 0; t0 < n; t0 += block) {
          int count = min(block, n - t0) * kv;
          f.read((char *)data.data(), count * 4);
          require(bool(f), "truncated transfer");
          for (int i = 0; i < count; i++)
            require(isfinite(data[i]), "nonfinite transfer");
          size_t a = (size_t(l) * pages + r.blocks.at(t0 / block)) * block * kv;
          ck(cudaMemcpy(base + a, data.data(), count * 4,
                        cudaMemcpyHostToDevice));
        }
      }
    r.pos = n;
    r.generated.push_back(t);
    ret["committed"] = n;
    credit += r.need;
    active.push_back(move(r));
    pending.pop_front();
  } catch (...) {
    free.insert(free.end(), r.blocks.begin(), r.blocks.end());
    ids.erase(r.id);
    pending.pop_front();
    throw;
  }
  return ret;
}
