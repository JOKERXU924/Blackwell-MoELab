vector<float> forward(vector<Row> &rows, vector<int> &pt, J &routes) {
  int n = rows.size();
  spans.clear();
  for(int i=0;i<n;i++){
    if(!i || rows[i].seq!=rows[i-1].seq)spans.push_back(0);
    spans.back()++;
  }
  meta.put(rows.data(), n);
  table.put(pt.data(), pt.size());
  Buf<float> x(n * hidden), a(n * hidden), res(n * hidden), q(n * Q), k(n * kv),
      v(n * kv), context(n * Q), g(n * mlp), u(n * mlp), r(n * 64), tmp(hidden);
  embed<<<n, 256>>>(meta.p, weights.at("model.embed_tokens").f.p, x.p, hidden);
  for (int l = 0; l < layers; l++) {
    string p = "model.layers." + to_string(l) + ".", s = p + "self_attn.",
           m = p + "mlp.";
    norm(x.p, weights.at(p + "input_layernorm").f.p, a.p, n, hidden);
    linear(s + "q_proj", a.p, q.p, n, hidden, Q);
    linear(s + "k_proj", a.p, k.p, n, hidden, kv);
    linear(s + "v_proj", a.p, v.p, n, hidden, kv);
    norm(q.p, weights.at(s + "q_norm").f.p, q.p, moe ? n : n * H,
                                  moe ? Q : D);
    norm(k.p, weights.at(s + "k_norm").f.p, k.p, moe ? n : n * kv / D,
                                       moe ? kv : D);
    rotate<<<n * H, D / 2>>>(q.p, meta.p, freq.p, H);
    rotate<<<n * kv / D, D / 2>>>(k.p, meta.p, freq.p, kv / D);
    size_t base = size_t(l) * pages * block * kv;
    Pages page{keys.p + base, values.p + base, table.p,
               divup(limit),  block,           kv};
    commit<<<n, 256>>>(page, meta.p, k.p, v.p);
#ifdef CONSISTENT
    if(aligned){
      int first=0;
      for(int size:spans){
        auto row=rows[first];
        exact_attention(handle.h,q.p+first*Q,page.keys,page.values,context.p+first*Q,
                        pt.data()+row.seq*page.stride,block,row.pos,size);
        first+=size;
      }
    }else
#endif
    paged<<<n * H, D>>>(page, meta.p, q.p, context.p);
    linear(s + "o_proj", context.p, res.p, n, Q, hidden);
    add<<<n * hidden / 256, 256>>>(x.p, res.p, n * hidden);
    norm(x.p, weights.at(p + "post_attention_layernorm").f.p, a.p, n,
                    hidden);
    auto expert = [&](string b, float *src, float *dst, int count) {
      linear(b + "gate_proj", src, g.p, count, hidden, mlp);
      linear(b + "up_proj", src, u.p, count, hidden, mlp);
#ifdef CONSISTENT
      if(aligned)exact_silu(g.p,u.p,count,mlp);
      else
#endif
      silu<<<count * mlp / 256, 256>>>(g.p, u.p, count * mlp);
      linear(b + "down_proj", g.p, dst, count, mlp, hidden);
    };
    if (!moe)
      expert(m, a.p, res.p, n);
    else {
      linear(m + "gate", a.p, r.p, n, hidden, 64);
      auto logits = r.get(n * 64);
      ck(cudaMemsetAsync(res.p, 0, n * hidden * sizeof(float)));
      vector<int> counts(64);
      for (int j = 0; j < n; j++) {
        float *b = logits.data() + j * 64, peak = *max_element(b, b + 64),
              den = 0;
        vector<int> idx(64);
        iota(idx.begin(), idx.end(), 0);
        for (int i = 0; i < 64; i++) {
          require(isfinite(b[i]), "router nonfinite");
          b[i] = expf(b[i] - peak);
          den += b[i];
        }
        stable_sort(idx.begin(), idx.end(),
                    [&](int x, int y) { return b[x] > b[y]; });
        sort(idx.begin(), idx.begin() + 8);
        for (int h = 0; h < 8; h++) {
          int id = idx[h];
          counts[id]++;
          expert(m + "experts." + to_string(id) + ".", a.p + j * hidden, tmp.p,
                 1);
          add<<<hidden / 256, 256>>>(res.p + j * hidden, tmp.p, hidden,
                                     b[id] / den);
        }
      }
      routes.push_back(counts);
    }
    add<<<n * hidden / 256, 256>>>(x.p, res.p, n * hidden);
    ck(cudaGetLastError());
  }
  norm(x.p, weights.at("model.norm").f.p, a.p, n, hidden);
  Buf<float> out(size_t(n) * vocab);
  linear(moe ? "lm_head" : "model.embed_tokens", a.p, out.p, n, hidden, vocab);
  auto result = out.get(out.size);
  for (auto f : result)
    require(isfinite(f), "nonfinite logits");
  return result;
}
void dump(const Request &r, ofstream &f) {
  for (int l = 0; l < layers; l++)
    for (auto *base : {keys.p, values.p}) {
      vector<float> data(block * kv);
      for (int t = 0; t < r.pos; t += block) {
        int n = min(r.pos - t, block) * kv;
        size_t a = (size_t(l) * pages + r.blocks.at(t / block)) * block * kv;
        ck(cudaMemcpy(data.data(), base + a, n * 4, cudaMemcpyDeviceToHost));
        f.write((char *)data.data(), n * 4);
      }
    }
}
