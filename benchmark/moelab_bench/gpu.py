"""Single-stream eager PyTorch matmul benchmark."""
import subprocess
from time import perf_counter_ns


def telemetry():
    fields = "index,name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu"
    try:
        return subprocess.check_output(["nvidia-smi","--query-gpu="+fields,
            "--format=csv"], text=True, timeout=8, stderr=subprocess.DEVNULL).strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def run(cfg, device, env, emit):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch required")
    torch.cuda.set_device(device)
    dtype = getattr(torch, cfg["dtype"])
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 unsupported")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    env.update(torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(), before=telemetry(), checks=[])
    generator = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    end.synchronize()
    for m,n,k in cfg["shapes"]:
        x = torch.randn(m,k,device="cuda",dtype=dtype,generator=generator)
        w = torch.randn(n,k,device="cuda",dtype=dtype,generator=generator)
        y = torch.empty(m,n,device="cuda",dtype=dtype)
        def op():
            torch.mm(x, w.T, out=y)
        op()
        if not torch.isfinite(y).all().item():
            raise ValueError("nonfinite result")
        # Check both tails and interior without a full double-precision GEMM.
        a,b = sorted({0,m//2,m-1}), sorted({0,n//2,n-1})
        gold = x[a].cpu().double() @ w[b].cpu().double().T
        got = y[a][:,b].cpu().double()
        atol,rtol = {"float32": (3e-4,1e-4), "float16": (.01,.002),
                     "bfloat16": (.05,.01)}[cfg["dtype"]]
        torch.testing.assert_close(got,gold,atol=atol,rtol=rtol)
        env["checks"].append(dict(shape=[m,n,k], entries=got.numel(),
                                  max_abs=(got-gold).abs().max().item(),atol=atol,rtol=rtol))
        for _ in range(cfg["warmup"]):
            op()
        torch.cuda.synchronize()
        for sample in range(cfg["samples"]):
            t = perf_counter_ns()
            start.record()
            for _ in range(cfg["inner"]):
                op()
            end.record()
            end.synchronize()
            wall = perf_counter_ns()-t
            emit(dict(m=m,n=n,k=k,sample=sample,inner=cfg["inner"],
                      event_us=start.elapsed_time(end)*1000/cfg["inner"],
                      wall_us=wall/1000/cfg["inner"]))
        del x,w,y
    env.update(after=telemetry(), peak_allocated_bytes=torch.cuda.max_memory_allocated())
