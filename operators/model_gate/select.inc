#include <map>
#include "../../runtime/ordered.cuh"
int backend = 0;
int replacements = 0;
map<string, int> table;
void load_table(string path) {
  ifstream f(path);
  string id, name;
  while (f >> id >> name) {
    auto index = find(names.begin(), names.end(), name) - names.begin();
    ensure(index < 10 || index == 12 || index == 13, "unknown FP32 backend");
    ensure(table.emplace(id, index).second, "duplicate ID");
  }
  ensure(table.size() == 39, "policy size");
}

void select_call(cublasHandle_t handle, Call d, const float *w,
                 const float *x, float *y) {
  if (!d.trans || d.batch != 1 || backend == 0 || backend == 2) {
    d.invoke(handle, w, x, y);
    return;
  }
  if (backend == 3) {
    auto it=table.find(d.id());
    if (it!=table.end() && it->second && (d.n==1||d.n==7||(d.n==32&&d.m==3072&&d.k==1024))
        && d.k%256==0 && d.lda==d.k && d.ldb==d.k && d.ldc==d.m) {
      ordered_projection<<<(d.n*d.m+7)/8,256>>>(w,x,y,d.n,d.m,d.k);
      replacements++;
    } else d.invoke(handle,w,x,y);
    return;
  }
  if (backend == 1) {
    auto it = table.find(d.id());
    int id = it == table.end() ? 0 : it->second;
    if (legal(id, d, w, x) != id) id = 0;
    replacements += id != 0;
    fp(id, handle, d, w, x, y);
    return;
  }
  ensure(backend == 11, "expected WMMA diagnostic");
  Shape shape{d, "model"};
  shape.bounds();
  DeviceBuffer a((shape.A + 1) / 2), b((shape.B + 1) / 2);
  half *hw = reinterpret_cast<half *>(a.data());
  half *hx = reinterpret_cast<half *>(b.data());
  convert(w, hw, shape.A);
  convert(x, hx, shape.B);
  mixed_run(11, handle, d, hw, hx, y);
  replacements++;
}
