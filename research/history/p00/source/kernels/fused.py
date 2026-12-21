import torch as t, triton, triton.language as tl, statistics, os, json


@triton.jit
def act(a, b, out, n: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(a + i, i < n, 0.0).to(tl.float32)
    y = tl.load(b + i, i < n, 0.0)
    tl.store(out + i, (x * tl.sigmoid(x)).to(tl.bfloat16) * y, i < n)


def fused(a, b):
    assert a.is_contiguous() and b.is_contiguous() and a.shape == b.shape
    out = t.empty_like(a)
    act[(triton.cdiv(a.numel(), 256),)](a, b, out, a.numel(), 256)
    return out


if __name__ == "__main__":
    t.manual_seed(42)
    t.cuda.set_device(1)
    with open(os.environ["OUT"] + "/silu.jsonl", "x") as f:
        for m in [1, 6, 128, 1024]:
            a, b = t.randn(2, m, 1408, device=1, dtype=t.bfloat16)
            ref = lambda a, b: t.nn.functional.silu(a) * b
            diff = (fused(a, b) - ref(a, b)).abs().max().item()
            t.testing.assert_close(fused(a, b), ref(a, b), atol=0.001, rtol=0.016)
            for fn in [ref, fused]:
                vals = []
                for j in range(35):
                    start, end = t.cuda.Event(True), t.cuda.Event(True)
                    start.record()
                    for _ in range(20):
                        fn(a, b)
                    end.record()
                    end.synchronize()
                    if j >= 5:
                        vals.append(start.elapsed_time(end) * 50)
                print(m, fn.__name__, diff, statistics.median(vals))
                print(
                    json.dumps(dict(m=m, fn=fn.__name__, max_diff=diff, us=vals)),
                    file=f,
                )
