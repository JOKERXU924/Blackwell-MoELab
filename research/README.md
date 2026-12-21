# Research handoff

[中文](README.zh-CN.md) · [Offline browser](index.html) · [Scope](../RESEARCH.md) · [File digests](manifest.csv)

From the repository root, use Python 3.10+ to run `python -m unittest -v` on CPU and `python research/catalog.py` to regenerate the searchable HTML. The tests check recorded outcomes including rejected candidates.

## Fresh runs on RTX 5090 host

**Export.** Use Linux with taskset and nvidia-smi, Python 3.12.16, PyTorch 2.8.0+cu128, NumPy 2.2.6 and safetensors 0.8.0. Supply the [pinned Qwen snapshot](exports/baseline/spec.json) and a P02 reference directory with weights.bin, manifest.json and source-index.json. If needed, generate a new reference with the first Python command, which checks current implementations only. Keep 23 GiB free in addition to input and reference. Adjust CPU affinity for your host.

```bash
export MODEL=/absolute/path/Qwen3-0.6B ANCHOR=/absolute/path/new-anchor
python3 research/exports/baseline/export_weights.py --model-dir "$MODEL" --output "$ANCHOR"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
CORES=52-55 python3 research/exports/replay.py
```

Run export-jy98i_qs compared eight exports with the historical reference. All nine files matched at 2,384,284,689 bytes, including [310 physical tensors and a tied alias](exports/results/tensor_sha256.csv). Median [peak child RSS](exports/results/rss.csv) fell from 5,242.59 to 129.29 MiB for the 64 MiB path over three runs each. This includes different imports. A single import-matched run used 612.66 MiB. RSS excludes any claim about GPU savings. OS caches were not flushed. Temporary weights are discarded automatically.

**Experts.** Use a free GPU and the [locked Linux environment](history/p11/source/lock.json) with uv and uv_build >=0.13.7,<0.14. The wheel is installed in the run directory. Use the pinned allenai/OLMoE-1B-7B-0924-Instruct snapshot.

```bash
export OLMOE=/absolute/path/olmoe
sha=$(realpath research/experts/results/weights.sha256)
(cd "$OLMOE" && sha256sum -c "$sha") && DEVICE=0 bash research/experts/full.sh
```

Runs full-kb0qi8Ru and experts-qNiUEEil on GPU 1 captured native activations, checked five synthetic cases and nine real cases across layers 0, 7 and 15. Both [one layer](experts/results/one_diff.json) and [all layers](experts/results/all_diff.json) matched 32 teacher-forced positions per configuration with zero maximum absolute logit error. [Counters](experts/results/all.json) show 34 calls per layer. Six W8A16 fixtures matched explicit dequantization. This run did not repeat quantized model quality or two-GPU service benchmarks.

**Archive.** [Privacy and provenance](../RELEASE_AUDIT.md) documents request and process aliases. The history tree contains selected source snapshots and measurements. It is not a standalone execution environment. P10 projects the worker records onto registration and execution fields. P13 joins formal requests to transfer completion, decode schedules and release events by key. P24 retains negative controls. Model files, full logs, upstream installations and tensor dumps are excluded.
