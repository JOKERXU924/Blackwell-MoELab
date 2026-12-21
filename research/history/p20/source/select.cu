#define ENABLE_HALF
#include "ops.cuh"
map<string, int> table;
int backend = 0;
void load_table(string file) {
  table.clear();
  ifstream f(file);
  string id, b;
  while (f >> id >> b) {
    int n = find(names.begin(), names.end(), b) - names.begin();
    ensure(n < 10 || n == 12 || n == 13);
    ensure(table.emplace(id,n).second,"duplicate shape");
  }
  ensure(table.size() == 39);
}
void select_call(cublasHandle_t h, Call d, const float *w, const float *x,
                 float *y) {
  if (!d.trans || d.batch != 1 || !backend) {
    d.invoke(h, w, x, y);
    return;
  }
#include "shadow.inc"
  if (backend == 1 || backend == 3) {
    // Backend 3 is restricted to the negative regression. The operator
    // benchmark table alone never grants permission to run in the model.
    static const map<string,int> validated = {};
    auto it = table.find(d.id());
    int b = it == table.end() ? 0 : it->second;
    auto approved = validated.find(d.id());
    if (backend == 1 && (approved == validated.end() || approved->second != b))
      b = 0;
    if (legal(b, d, w, x) != b)
      b = 0;
    fp(b, h, d, w, x, y);
    return;
  }
  Shape s{d, "model"};
  s.bounds();
  DeviceBuffer aw((s.A + 1) / 2), ax((s.B + 1) / 2);
  auto a = (half *)aw.data(), b = (half *)ax.data();
  convert(w, a, s.A);
  convert(x, b, s.B);
  ok(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
  mixed_run(backend, h, d, a, b, y);
  ok(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));
}