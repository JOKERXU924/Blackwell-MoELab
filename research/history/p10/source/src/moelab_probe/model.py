from vllm.model_executor.models.olmoe import OlmoeForCausalLM

class MoelabOlmoeForCausalLM(OlmoeForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if not vllm_config.model_config.enforce_eager or vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("P10 counting requires eager and PP=1")
        self.probe_calls = 0
        self.probe_rows = 0
        self.probe_handle = self.model.layers[0].mlp.experts.register_forward_hook(self._observe)

    def _observe(self, module, args, output):
        self.probe_calls += 1
        self.probe_rows += int(output.shape[0])
