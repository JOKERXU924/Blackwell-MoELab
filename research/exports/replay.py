"""Re-export eight times in temporary storage and keep only measurement logs."""
from pathlib import Path
import os, shutil, subprocess, sys, tempfile
os.chdir(Path(__file__).resolve().parent)
Path("runs").mkdir(exist_ok=True)
out = Path(tempfile.mkdtemp(prefix="export-", dir=Path("runs").resolve()))
print(out, flush=True)
if shutil.disk_usage(out).free < 23 << 30:
    raise RuntimeError("Need 23 GiB free")
if not __debug__:
    raise RuntimeError("Assertions required")
for key in ("MODEL", "ANCHOR"):
    if not Path(os.environ[key]).is_absolute():
        raise ValueError(key + " must be absolute")
with tempfile.TemporaryDirectory(dir=out) as tmp:
    root = Path(tmp) / "data"
    try:
        for args in [("fixtures.py",), ("bench.py", root), ("compare.py", root, os.environ["ANCHOR"])]:
            subprocess.run([sys.executable, *args], check=True)
    finally:
        if (root / "logs").exists():
            shutil.copytree(root / "logs", out / "logs")
