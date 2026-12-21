if (backend == 2) {
  static ofstream details("fp/same_input.csv");
  static int seq = 0;
  if (!seq)
    details << "seq,id,backend,elements,absmax,outside_projection\n";
  d.invoke(h, w, x, y);
  auto it = table.find(d.id());
  if (it == table.end() || !it->second)
    return;
  int count = d.n * d.ldc;
  DeviceBuffer test(count);
  int id = it->second;
  ensure(legal(id, d, w, x) == id);
  fp(id, h, d, w, x, test.data());
  vector<float> a(count), b(count);
  CK(cudaMemcpy(a.data(), y, count * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(b.data(), test.data(), count * 4, cudaMemcpyDeviceToHost));
  double mx = 0;
  int bad = 0;
  for (int j = 0; j < count; j++) {
    double e = abs(double(a[j]) - b[j]);
    ensure(isfinite(e));
    mx = max(mx, e);
    bad += e > 5e-5 + 3e-5 * abs(a[j]);
  }
  details << ++seq << "," << d.id() << "," << names[id] << "," << count << ","
          << mx << "," << bad << "\n";
  return;
}