import json,csv
from pathlib import Path
data=json.load(open('metrics.json'))
by={(r['mode'],r['c']):r for r in data}
assert len(by)==14
labels={'single':'单卡','tp2':'TP2','replica':'双副本','ep2':'EP2'}
lines=[]
for p,model in [('q','Qwen3-0.6B'),('','OLMoE-1B-7B-0924-Instruct')]:
    lines.extend(['','## '+model,'','延迟单位为 ms，两数依次为 P50 和 P95。吞吐为三轮输出 token/s 的中位数，变化相对同模型同并发单卡。','','|部署|总并发|错误/总数|TTFT|TPOT|ITL|吞吐|变化|三轮 CV|','|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for c in (1,8):
        ref=by[p+'single',c]['median_tok_s']
        for mode,label in labels.items():
            if (p+mode,c) not in by:continue
            x=by[p+mode,c]
            def fmt(k):return ' / '.join('%.2f'%x[k+'_ms'][q] for q in ('p50','p95'))
            rate=x['median_tok_s']
            lines.append(f"|{label}|{c}|{x['errors']}/{x['n']}|{fmt('ttft')}|{fmt('tpot')}|{fmt('itl')}|{rate:.2f}|{100*(rate/ref-1):+.1f}%|{x['cv_pct']:.2f}%|")
lines.extend(['','## 资源和重复性','','显存为两张卡各自的整卡峰值采样，单位 MiB。单卡测试也列出 GPU 1 的后台占用。KV 列为启动日志给出的每个引擎容量，单位 token。TP 组各 rank 的同一逻辑容量只记一次。','','|目录|GPU 0 / 1|KV|并发 1 三轮吞吐|并发 8 三轮吞吐|','|---|---:|---:|---:|---:|'])
def cat(v):return ' / '.join(map(str,v))
for x in data:
    if x['c']==1:
        mode=x['mode']
        lines.append(f"|{mode}|{cat(x['peak_MiB'])}|{cat(x['kv_tokens'])}|{cat(x['throughput'])}|{cat(by[mode,8]['throughput'])}|")
Path('tables.md').write_text('\n'.join(lines)+'\n')
gpu=list(csv.reader(open('evidence/gpu.csv'),skipinitialspace=True))[1:]
probe=json.load(open('raw/probe_ep2.json'))
a=json.load(open('raw/ep2/launch0.json'))
contract=dict(status='P09 proposed for reuse by P12',version='0.11.0',model=json.load(open('lock.json'))['revision'],
    world=2,tp=2,pp=1,dp=1,ep=2,placement='linear',policy='fcfs',max_num_seqs=8,max_num_batched_tokens=4096,
    max_model_len=4096,chunked_prefill=True,prefix_cache=False,eager=True,launch=a,
    ranks=[dict(rank=i,gpu_uuid=gpu[i][1],expert_map=r['moe']['placement']) for i,r in enumerate(probe['ranks'])])
Path('p12_contract.json').write_text(json.dumps(contract,indent=2))
