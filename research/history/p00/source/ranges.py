# Public snapshot: supply a trusted revision-specific repository URL.
import os
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, os, pathlib, subprocess, time

root = pathlib.Path("models")


def download(job):
    f, a, b = job
    p = root / f["Name"]
    c = root / (p.name + ".range." + str(a))
    for k in range(30):
        if p.exists():
            return
        if c.exists() and c.stat().st_size == b - a:
            break
        url = os.environ["MOELAB_SNAPSHOT_URL"].rstrip("/") + "/" + p.name
        r = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "8",
                "--speed-limit",
                "1000000",
                "--speed-time",
                "7",
                "--max-time",
                "100",
                "-r",
                f"{a}-{b - 1}",
                url,
                "-o",
                str(c),
            ]
        )
        if not r.returncode and c.stat().st_size == b - a:
            break
        time.sleep(min(k, 5))
    else:
        raise RuntimeError(job)
    print(p, a, b, time.time(), flush=True)


def join(f):
    p = root / f["Name"]
    if p.exists():
        return
    tmp = p.with_suffix(".assembling")
    with tmp.open("wb") as out:
        for a in range(0, f["Size"], step):
            out.write((root / (p.name + ".range." + str(a))).read_bytes())
    assert hashlib.file_digest(tmp.open("rb"), "sha256").hexdigest() == f["Sha256"]
    tmp.rename(p)
    print("verified", p, flush=True)


step = 32 << 20
files = [
    f
    for f in json.load(open(root / "list.json"))["Data"]["Files"]
    if f["Name"].endswith(".safetensors")
]
with ThreadPoolExecutor(8) as pool:
    for f in [files[i] for i in map(int, os.getenv("SHARDS", "0,1,2,3").split(","))]:
        if (root / f["Name"]).exists():
            continue
        list(
            pool.map(
                download,
                [(f, a, min(a + step, f["Size"])) for a in range(0, f["Size"], step)],
            )
        )
        join(f)
