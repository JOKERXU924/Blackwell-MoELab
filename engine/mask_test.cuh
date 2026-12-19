#include <iostream>
void qwen::mask_test() {
  for (int past : {0, 126, 128, 253, 1022}) {
    int R = 7, S = past + R;
    std::vector<float> q(R * Query), k(S * Kv), v(S * Kv), out(q.size());
    std::vector<unsigned char> mask(S, 1);
    for (int j = 0; j < S; j++) {
      mask[j] = !(j % 11 == 2 || j == past + 3 || (past == 253 && j < 128));
      for (int a = 0; a < Kv; a++) {
        k[j * Kv + a] = float((j * 19 + a * 3) % 41 - 20) / 15 +
                        (j == 128 && past == 128 ? 30.f : 0.f);
        v[j * Kv + a] = mask[j] ? float((j * 5 + a * 7) % 53 - 26) / 20 : NAN;
      }
    }
    for (size_t a = 0; a < q.size(); a++)
      q[a] = float(int(a * 7 % 43) - 12) / 16;
    DeviceBuffer Q(q.size()), K(k.size()), V(v.size()), O(q.size()), M(S);
    auto send = [](float *p, const auto &x) {
      check_cuda(cudaMemcpy(p, x.data(), x.size() * sizeof(x[0]),
                            cudaMemcpyHostToDevice));
    };
    send(Q.data(), q);
    send(K.data(), k);
    send(V.data(), v);
    send(M.data(), mask);
    online<<<R * Heads, 128>>>(Q.data(), K.data(), V.data(), O.data(), past,
                               (unsigned char *)M.data());
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpy(out.data(), O.data(), out.size() * 4,
                          cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int r = 0; r < R; r++)
      for (int h = 0; h < Heads; h++) {
        int b = r * Query + h * Dim, g = h / 2 * Dim;
        std::vector<double> z(S, -INFINITY);
        double m = -INFINITY, l = 0, acc[Dim] = {};
        if (mask[past + r]) {
          for (int j = 0; j <= past + r; j++)
            if (mask[j]) {
              double dot = 0;
              for (int a = 0; a < Dim; a++)
                dot += double(q[b + a]) * k[j * Kv + g + a];
              z[j] = dot / sqrt(128.0);
              m = std::max(m, z[j]);
            }
          for (int j = 0; j <= past + r; j++)
            if (mask[j]) {
              double p = exp(z[j] - m);
              l += p;
              for (int a = 0; a < Dim; a++)
                acc[a] += p * v[j * Kv + g + a];
            }
        }
        for (int a = 0; a < Dim; a++) {
          double e = fabs((l ? acc[a] / l : 0) - out[b + a]);
          if (!std::isfinite(e) || e > 1e-5)
            throw std::runtime_error("mask error");
          worst = std::max(e, worst);
        }
      }
    std::cout << "past=" << past << " mask_max_abs=" << worst << std::endl;
  }
}
