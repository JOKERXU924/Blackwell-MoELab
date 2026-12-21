import ast,hashlib
from pathlib import Path
from importlib.metadata import distribution
dist=distribution('vllm')
assert dist.version=='0.11.0'
root=Path(dist.locate_file('vllm')).resolve()
doc=['# vLLM 0.11.0 扩展接口图',f'源码根目录为 `{root}`。下文路径相对此目录。签名及行号由锁定源码 AST 提取，省略装饰器。稳定性为本项目的维护判断，公开入口也需随版本复测。','''```text
EngineArgs / EngineCore / WorkerWrapperBase
  → load_general_plugins → moelab_probe.register → ModelRegistry（延迟模型别名）
  → OlmoeForCausalLM 子类 → 第 0 层 OlmoeMoE → FusedMoE → 原生返回后计数
    → moe_forward → forward_impl → quant_method.apply → select_experts
      ├─ 本次 TP2 EP2 DP1 → fused_experts → Triton
      └─ 可选模块化 → prepare → experts.apply → finalize

EngineCore.step → Scheduler.schedule → GPU worker → Scheduler.update_from_output
              KV 元数据 ↓                ↓ 加载、保存、等待
           scheduler connector  ← 完成通知 ← worker connector
```''']
hashes={}
def group(name):doc.append('## '+name)
def add(path,cls,names,caller,usage,level='内部，锁版本'):
    path+='.py'
    s=(root/path).read_bytes()
    hashes[path]=hashlib.sha256(s).hexdigest()
    tree=ast.parse(s)
    for node in ([cls] if cls else []):tree=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==node)
    for name in names.split():
        f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
        sig=name+'('+ast.unparse(f.args)+')'+(' -> '+ast.unparse(f.returns) if f.returns else '')
        doc.append(f"### {cls+'.' if cls else ''}{name}\n\n`{path}:{f.lineno}` · {level}\n\n```python\n{sig}\n```\n\n调用方为 {caller}。{usage}")
public='公开扩展入口，仍需按版本测试'
group('发现与模型')
add('plugins/__init__','','load_plugins_by_group','load_general_plugins 和平台解析器','按 entry point group 枚举，VLLM_PLUGINS 是名称白名单。')
add('plugins/__init__','','load_general_plugins','engine/arg_utils.py、v1/engine/core.py 和 worker/worker_base.py','每进程执行一次 vllm.general_plugins 下的零参数函数。入口自身也要幂等。',public)
add('worker/worker_base','WorkerWrapperBase','init_worker','worker 初始化流程','构造 worker 类之前加载通用插件。')
add('platforms/__init__','','resolve_current_platform_cls_qualname','平台懒解析','vllm.platform_plugins 返回平台类路径或 None。会改变平台选择，本插件不使用。')
add('model_executor/models/registry','_ModelRegistry','register_model','本插件 register','公开单例 ModelRegistry 支持 module:class 懒加载。相同名称默认覆盖，因此插件先核对归属。',public)
add('model_executor/models/registry','_ModelRegistry','resolve_model_cls','model_executor/model_loader/utils.py 的 _get_model_architecture','按 architectures 选择类。使用 hf_overrides 选别名，保留原模型名称。')
add('model_executor/models/olmoe','OlmoeForCausalLM','__init__ forward','模型加载器及 runner','子类只在父构造后附加观察器，继承权重加载和 forward。')
add('model_executor/models/olmoe','OlmoeMoE','forward','OlmoeDecoderLayer.forward','门控输出传给 self.experts，观察此模块的返回。')
group('CustomOp 和原生 MoE')
op='model_executor/custom_op'
add(op,'CustomOp','register','layer.py 的类装饰器','按算子名声明内置实现，重复键会报错。')
add(op,'CustomOp','register_oot','外部算子子类的装饰器','__new__ 按原类名查找替代类。替换影响进程中同类实例，不是细粒度专家后端表。','显式扩展钩子，影响面大')
add(op,'CustomOp','__new__ dispatch_forward','实例构造流程','分别决定实际类与设备执行函数。CUDA 平台不会因安装 general plugin 自动转向 forward_oot。')
add(op,'CustomOp','forward','模块 __call__','委托构造时选择的 _forward_method。')
base='model_executor/layers/fused_moe/'
l=base+'layer'
add(l,'FusedMoE','forward_cuda','CustomOp.forward','该版本 CUDA 委托 forward_native。')
add(l,'FusedMoE','forward_native','forward_cuda 或 native 分派','无共享专家的 CUDA 路径调用 torch.ops.vllm.moe_forward。')
add(l,'','moe_forward','torch.ops.vllm.moe_forward','通过 forward_context 的层名找回实例。')
add(l,'FusedMoE','forward_impl','moe_forward','按配置进入分块或普通路径，并调用 quant_method。')
u='UnquantizedFusedMoEMethod'
add(l,u,'apply','FusedMoE.forward_impl 或分块实现','将路由与权重参数传给设备分派。')
add(l,u,'forward_cuda','apply 经 CustomOp.forward','选择专家，再检查 self.fused_experts 是否已组装。')
add(l,'FusedMoE','select_experts','UnquantizedFusedMoEMethod.forward_cuda','支持多种路由。本例 top-8 且 renormalize=False。')
add(base+'fused_moe','','fused_experts','UnquantizedFusedMoEMethod.forward_cuda 的默认分支','按 inplace 等参数分派，不经过模块化 prepare/finalize。')
group('模块化 MoE 的选择与执行')
b='FusedMoEMethodBase'
add(base+'config','FusedMoEParallelConfig','use_all2all_kernels','maybe_make_prepare_finalize','属性要求 dp_size > 1 且 use_ep。当前 DP1 不进入。')
add(l,b,'init_prepare_finalize','distributed/device_communicators/base_device_communicator.py 的 prepare_communication_buffer_for_model','按条件组装模块化执行器。')
add(l,b,'maybe_make_prepare_finalize','init_prepare_finalize 经具体方法','返回 None 会跳过模块组装。')
add(l,b,'_maybe_make_prepare_finalize','maybe_make_prepare_finalize','按配置直接构造 PPLX 或 DeepEP 等对象，未发现按插件名查找的公共表。')
add(l,u,'select_gemm_impl','init_prepare_finalize','按 activation_format 选择 BatchedTritonExperts 或 TritonExperts。')
mk=base+'modular_kernel'
k='FusedMoEModularKernel'
add(mk,k,'__init__','init_prepare_finalize 或独立调用者','检查准备阶段输出与专家输入的格式。')
add(mk,k,'forward','已装配的 self.fused_experts 或独立测试','编排准备、分块专家计算和归并。')
pf='FusedMoEPrepareAndFinalize'
for name in ('prepare','prepare_async','finalize','finalize_async'):
    add(mk,pf,name,k+'.forward',('准备激活、缩放因子和可选的新路由元数据。' if name.startswith('prepare') else '将专家结果按权重归并至目标输出。')+('异步实现需遵守接收回调约定。' if name.endswith('async') else '同步分支。'))
for name in ('prepare','finalize'):
    add(base+'prepare_finalize','MoEPrepareAndFinalizeNoEP',name,k+'.forward','独立单卡用例的同步实现，无跨卡调度。')
for path,cls in [(mk,'FusedMoEPermuteExpertsUnpermute'),(base+'fused_moe','TritonExperts')]:
    add(path,cls,'workspace_shapes',k+' 的分块和执行辅助函数','返回工作空间与输出布局。')
    add(path,cls,'apply',k+'._do_fused_experts','以预分配张量承载输出，遵守路由、量化和 expert_map 约定。')
    add(path,cls,'finalize_weight_and_reduce_impl',k+'.forward','说明归并是否已在专家内部完成，避免重复加权。')
group('V1 调度')
for cls,path in [('SchedulerInterface','interface'),('Scheduler','scheduler')]:
    for name in ('schedule','update_from_output'):
        add('v1/core/sched/'+path,cls,name,'v1/engine/core.py 的 EngineCore.step 和 step_with_batch_queue',
            ('生成本轮 SchedulerOutput。' if name=='schedule' else '消费模型结果并更新请求状态。')+'scheduler_cls 是整类选择，不能当作逐专家回调。','V1 内部契约，未替换')
group('KVConnector 的两个角色')
kv='distributed/kv_transfer/kv_connector/'
fac='KVConnectorFactory'
add(kv+'factory',fac,'register_connector','factory.py 模块初始化或外部插件','按名字延迟导入，重名报错。','显式工厂接口，锁版本')
add(kv+'factory',fac,'get_connector_class','create_connector','先查内置表，未命中再按 kv_connector_module_path 导入同名类。')
add(kv+'factory',fac,'create_connector','Scheduler.__init__ 及 distributed/kv_transfer/kv_transfer_state.py','分角色实例化，调度端与 worker 端不能共享对象。')
def connector(names,caller,action):
    add(kv+'v1/base','KVConnectorBase_V1',names,caller,action,'V1 扩展契约，易变')
connector('get_num_new_matched_tokens','Scheduler.schedule','查询外部匹配长度及异步状态。')
connector('update_state_after_alloc','Scheduler.schedule','接收已分配 block。')
connector('build_connector_meta','Scheduler.schedule','把传输计划放入调度输出。')
connector('request_finished','Scheduler._connector_finished','决定是否延迟释放 block。')
connector('update_connector_output','Scheduler._update_from_kv_xfer_finished','吸收 worker 传输结果。')
connector('start_load_kv','v1/worker/kv_connector_model_runner_mixin.py','在 forward 上下文发起加载。')
connector('wait_for_layer_load','attention/layer.py','在本层消费之前等待。')
connector('save_kv_layer','attention/layer.py','按层提交保存。')
connector('wait_for_save get_finished','KVConnectorModelRunnerMixin','分别等待保存及收集完成请求，不能据此省略所有权检查。')
doc.append('## 依据\n\n[插件机制](https://docs.vllm.ai/en/v0.11.0/design/plugin_system.html) · [模型注册](https://docs.vllm.ai/en/v0.11.0/contributing/model/registration.html) · [锁定源码](https://github.com/vllm-project/vllm/tree/v0.11.0/vllm) · [补丁设计](patch_design.md)')
Path('api_map.md').write_text('\n\n'.join(doc)+'\n')
Path('source.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())))
