"""Standalone modular kernel check. No engine, no replacement of vLLM classes."""
import torch
import torch.nn.functional as F
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.prepare_finalize import MoEPrepareAndFinalizeNoEP
from vllm.model_executor.layers.fused_moe.fused_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEModularKernel

torch.manual_seed(5090)
torch.backends.cuda.matmul.allow_tf32=False
def rand(*shape):return (torch.randn(*shape,device='cuda')*.08).bfloat16()
kernel=FusedMoEModularKernel(MoEPrepareAndFinalizeNoEP(),TritonExperts(FUSED_MOE_UNQUANTIZED_CONFIG))
w1,w2=rand(64,256,128),rand(64,128,128)
for n in (1,17):
    x=rand(n,128)
    weights,ids=torch.randn(n,64,device='cuda').softmax(-1).topk(8)
    assert (weights.sum(-1)<1).all()
    y=kernel(x.clone(),w1,w2,weights,ids.int(),global_num_experts=64)
    g,u=torch.einsum('md,mkhd->mkh',x.float(),w1[ids].float()).chunk(2,-1)
    z=torch.einsum('mkh,mkdh->mkd',F.silu(g)*u,w2[ids].float())
    ref=(weights.unsqueeze(-1)*z).sum(1)
    torch.testing.assert_close(y.float(),ref,rtol=.02,atol=.0002)
    print('PASS',n,'max_abs',(y.float()-ref).abs().max().item())
