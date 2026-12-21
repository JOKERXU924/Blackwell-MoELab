from pathlib import Path
p=Path("moelab_ep/model.py")
s=p.read_text().replace('self.quant_config is None and vllm_config.model_config.enforce_eager','self.quant_config is None\n        if not vllm_config.model_config.enforce_eager:\n            assert vllm_config.compilation_config.cudagraph_mode.name=="FULL_DECODE_ONLY" and os.getenv("P26_SERVICE")=="stable"')
p.write_text(s)
p=Path('stable.py')
s=p.read_text().replace(' old=GPUModelRunner._prepare_inputs',''' if os.environ.get("P31","bmm")!="bmm":
  # v0.11.0 captures by dummy runs without calling _prepare_inputs.
  dummy=GPUModelRunner._dummy_run
  def capture(self,num_tokens,*a,**kw):
   decode=kw.get("uniform_decode",False)
   if decode:assert 1<=num_tokens<=8
   key=lengths.set((1,)*num_tokens if decode else ())
   try:return dummy(self,num_tokens,*a,**kw)
   finally:lengths.reset(key)
  GPUModelRunner._dummy_run=capture
 old=GPUModelRunner._prepare_inputs''')
p.write_text(s)
