# v0.6.0 · Scope, attribution and public data

[File-by-file inventory](FILE_REVIEW.csv) · [Research map](RESEARCH.md) · [中文复测](research/README.zh-CN.md) · [Reproduce](research/README.md)

## v0.6.0 · Inference runtime

The new runtime and model-gate extensions are project code under Apache-2.0. The generated RoPE table and MIT-licensed nlohmann JSON header come from the existing engine. See NOTICE and the original header. AWQ and GPTQ are project-specific experiments in activation scaling and Hessian error feedback. No upstream quantizer source, GPU binary, model, tokenizer, SDK or environment is distributed. External dependencies retain their original terms, including PyTorch/ATen, NVIDIA CUDA, cuBLASLt, TensorRT, TensorRT-LLM, NCCL, Transformers, tokenizers, safetensors, NumPy, aiohttp and Firefox.

The public records include token IDs from project fixtures and a checked-in evaluation passage, synthetic job identifiers, numerical measurements, package versions, kernel names and sanitized error summaries. No customer conversation, host login, private network address, database or raw activation dump is needed. For scope and known negative results see [the follow-up](runtime/FOLLOWUP.md). The MoELab Bench package remains at 0.5.0. The root EP2 Python package keeps its own version.

## v0.5.0 · MoELab Bench

[Standalone benchmark](benchmark/README.md) · [测量结果](benchmark/RESULTS.md)

The CLI adapts the project's existing client timing and CUDA measurement methods in client.py, measure.py and operators/bench.cu. Its source, tests, synthetic fixtures and measurements are distributed under Apache-2.0. The standalone package uses the same LICENSE. No model, framework binary or external implementation ships in the wheel. The tested optional dependencies are external PyTorch 2.8.0 (BSD-3-Clause), aiohttp 3.14.5 (Apache-2.0 AND MIT per installed metadata) and the separate validation server vLLM 0.11.0 (Apache-2.0). Dependencies retain their own terms.

The attached moelab_bench-0.5.0-py3-none-any.whl has SHA256 `5ca6310e5125f66c034d42310ead391bded9bb4d94a5886fbd6ee43c3c26de44`. All five packaged Python files match the repository source byte for byte. The remaining entries are the Apache license and standard packaging metadata.

Both the schedule failure and repeat are included. Server logs, endpoint credentials, responses, generated IDs, system paths and model files are excluded. Raw event measurements use relative times and synthetic job indices. The public model alias and workload are reproducible. Device model, driver and clock snapshots are intentional. Hashes of arbitrary user workloads and aliases can still identify them. Review local files before redistribution.

本次按文件核对新增框架、示例、双语文档、测试和两轮原始记录。复用项目已有的计时方法，第三方框架和推理服务为外部依赖。公开包保留初测未达发送计划的证据，排除服务器日志、密钥、机器路径、请求正文日志和模型输出。示例为合成输入。逐文件摘要见上方清单。

## v0.4.0 · 发布范围

本版从 v0.3.0 的公开提交创建，未合并本地研究分支。新增固定槽位 KV 生命周期、权重转换、单卡分组专家复测和 W8A16 夹具。其余历史代码按阶段作为参考快照发布，部分依赖原环境和未分发的文件。原始计时、退化项、失败与回退说明保留。离线测试检查记录一致性，不能代替重新执行 GPU 实验。

逐文件清单列出相对路径、内容摘要、来源类别、许可依据和处理方式。除清单自身外，每个收录文件都有一行。项目自编实现和实验记录按项目 Apache-2.0 条款提供。nlohmann/json 的头文件和许可文本保留原始 MIT 声明。依赖、模型和上游代码各自的条款独立适用。该审查记录可追溯的工程证据，不构成权利归属或法律保证。

原始权重、激活、完整历史包、私有日志、环境、二进制依赖和官方代理示例均未打包。1,251 个请求标识和 20 个进程号替换为稳定别名，同一个原值在各表中保持关联。PID 列是文本别名。保留实验 run ID、相对时间及测量时钟值、硬件型号和版本。归档脚本中的主机专属路径由 MOELAB_CUDA_ROOT 指定，早期下载脚本的源由 MOELAB_SNAPSHOT_URL 指定。仅使用可信、版本固定的地址。P07 的 prefix/results/ablation.csv 是历史空文件，不提供性能证据。

## Provenance checks

- The v0.4.0 release started at the public v0.3.0 tree. Version 0.5.0 builds on that release. The full private history and its commits are excluded. [FILE_REVIEW.csv](FILE_REVIEW.csv) covers every tracked file except itself, including inherited files. Digests refer to the published bytes. The license column records distribution terms for the included material, without relicensing external dependencies.
- Historical snapshots were matched to project records by digest with line endings normalized. P10 worker projections and P13 transfer joins are derived records. The [P15 corpus](research/history/p15/source/corpus.txt) contains 16 project-written passages. Its original [plan](research/history/p15/source/plan.sha256) pins the text, token IDs and thresholds.
- The engineering review checked origin, attribution markers, dependency boundaries, embedded identifiers, endpoints and paths. A supplementary source comparison checked consecutive windows of six non-comment lines with whitespace removed and at least 110 bytes against the installed vLLM, Triton, Transformers, NIXL and Torch distributions and the upstream proxy and grouped GEMM example. No matching windows were found. Shorter fragments, other upstream versions and semantic adaptations may evade this check.
- Request IDs and process IDs are pseudonyms. The public data retain run IDs, event clock readings, durations, counts, error values and unsuccessful cases. The research host's paths and mirror URLs were removed. Historical source snapshots are for inspection. Only run documented entry points in isolated directories.
- Use `python -m unittest -v` in an unmodified checkout to validate the bundled evidence. `python verify_distribution.py` separately verifies every listed file and checks coverage in a Git checkout. This detects accidental changes. The manifest itself is covered by the release commit.

## Third-party boundaries

|Material|Origin and treatment|
|---|---|
|Project source and experiment records|[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution.|
|JSON for Modern C++|[v3.11.3 header](https://github.com/nlohmann/json/blob/v3.11.3/single_include/nlohmann/json.hpp) and [MIT license](https://github.com/nlohmann/json/blob/v3.11.3/LICENSE.MIT) match the upstream files byte for byte.|
|vLLM|[v0.11.0](https://github.com/vllm-project/vllm/tree/v0.11.0) supplies the model loader, plugin interfaces, scheduler, native experts, KV and speculation mechanisms. Local adapters, instrumentation and tests use these interfaces. The [official integration example](https://github.com/vllm-project/vllm/tree/v0.11.0/tests/v1/kv_connector/nixl_integration) is referenced externally.|
|Triton|[Grouped GEMM tutorial](https://github.com/triton-lang/triton/blob/v3.4.0/python/tutorials/08-grouped-gemm.py) informed scheduling. The tutorial carries its own NVIDIA notice, retained in NOTICE. Project kernels implement routing, expert layout, masking and accumulation.|
|External runtimes|PyTorch, Transformers, NIXL, UCX, NCCL, CUDA, cuBLAS, Nsight, OpenSSL and compiler tools remain external. See the [version record](research/history/p11/source/lock.json).|
|Models|Obtain checkpoints independently under the applicable terms. [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B), [OLMoE](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct), [MiMo](https://huggingface.co/XiaomiMiMo/MiMo-7B-Base), [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) and [Granite](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base) are separate distributions.|
