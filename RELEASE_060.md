# Blackwell-MoELab v0.6.0

Native paged inference, quantization and local recovery on RTX 5090. [中文复测](runtime/FOLLOWUP.zh-CN.md) · [Setup](runtime/FOLLOWUP.md) · [Attribution](RELEASE_AUDIT.md)

- Added native Qwen3 and OLMoE execution, mixed prefill and decode, generation-checked page reuse, n-gram verification, a local dual-model console and GPU failure recovery.
- Preserved 3,388 custom projection calls across 28 layers with zero differences in 19,779 recorded tensor comparisons. The ordered replay was 15.4% slower than cuBLAS. The library remains the default.
- Verified nine same-format configurations and five short Compute Sanitizer checks. MLP-only FP8 met the experimental targets on 504 predictions. Full-projection FP8, W4 quality failures and the original PTX divergence remain documented.
- Verified the TensorRT adapter, local NCCL transfer and a five-minute recovery test. Cross-host RDMA is deferred. The study does not establish production reliability.

Run `python runtime/verify_followup.py` to review the evidence without a GPU. Use `bash runtime/reproduce.sh` after setting up the documented dependencies and local checkpoints. No weights are distributed.
