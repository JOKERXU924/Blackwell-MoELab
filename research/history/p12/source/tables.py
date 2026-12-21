import csv,json
from pathlib import Path
def rows(k):return list(csv.DictReader(open(k+'.csv')))
modes=['native','owner','reuse','merged','native_qk']
data={(x['mode'],int(x['c'])):x for x in rows('service')}
def val(m,c,k='throughput'):return float(data[m,c][k])
def gain(m,b,c):return 100*(val(m,c)/val(b,c)-1)
text=['## 服务级实测','','单位为输出 token/s，延迟为 ms。吞吐列取三轮中位数。TTFT、TPOT 与 E2E 分别为 48 个请求的 P50。延迟的 P95、各轮原始吞吐、整卡显存采样峰值和 KV 容量见 [service.csv](service.csv)。','','|部署|总并发|吞吐|相对原生|TTFT|TPOT|E2E|吞吐 CV|','|---|---:|---:|---:|---:|---:|---:|---:|']
for c in (1,8):
    for m in modes:
        text.append(f"|{m}|{c}|{val(m,c):.2f}|{gain(m,'native',c):+.2f}%|{val(m,c,'ttft_p50'):.2f}|{val(m,c,'tpot_p50'):.2f}|{val(m,c,'e2e_p50'):.2f}|{val(m,c,'cv_pct'):.2f}%|")
text+=['','## 单项消融','','正值表示候选比对照的服务吞吐高。','','|变更|候选 / 对照|并发 1|并发 8|','|---|---|---:|---:|']
for a,b,label in [('owner','native','更换专家实现'),('reuse','owner','增加分级复用'),('merged','reuse','自研专家合并 Q/K'),('native_qk','native','原生专家合并 Q/K'),('merged','native_qk','固定合并 Q/K，更换专家并复用')]:
    text.append(f'|{label}|{a} / {b}|{gain(a,b,1):+.2f}%|{gain(a,b,8):+.2f}%|')
text+=['','## 16 层前向临界耗时','','每一位置分别测量两个 rank 从首层入口到末层出口的 GPU event 区间，取两者最大值。表中为该估计值的 P50，单位 ms。每格为 12 个 prefill 或 84 个 decode 步。另计 12 次独立 generate 的 CPU 墙钟。该口径覆盖首尾层之间的执行与等待，不包含网络服务开销，也不等同于单个通信 kernel 的时间。','','|模式|输入|prefill|decode 每步|生成 8 token 墙钟|','|---|---:|---:|---:|---:|']
a={(r['mode'],int(r['prompt']),r['stage']):float(r['p50']) for r in rows('critical')}
for n in (17,128):
    for m in modes:
        text.append('|'+m+'|'+str(n)+'|'+'|'.join(f'{a[m,n,k]:.3f}' for k in ['prefill','decode','generate'])+'|')
text+=['','## 单独列示的架构对照','','下表来自 2026-12-16 的 P09 历史服务日志。模型、版本和输入方案相同，运行时间及后台显存占用不同。TP2 按专家内部矩阵切分，双副本按请求序号轮询两张卡。不同架构之间不做优化归因。','','|P09 架构|并发 1|并发 8|','|---|---:|---:|']
old={(x['mode'],int(x['c'])):float(x['median_tok_s']) for x in rows('evidence/p09')}
for m in ['tp2','replica','ep2']:text.append(f'|{m}|{old[m,1]:.2f}|{old[m,8]:.2f}|')
Path('tables.md').write_text('\n'.join(text)+'\n')
