from pathlib import Path
import csv
D=Path(__file__).resolve().parent
def read(name):
 return list(csv.DictReader((D/(name+'.csv')).open()))
arms={'bmm':'P30','graph':'仅 Decode Graph','expert':'P31 完整'}
C=read('capacity')
R=read('replay')
A=read('points')
P=[p for p in A if p['valid']=='True']
assert [c['arm'] for c in C]==list(arms) and len(R)==6
def f(p,k):return float(p[k])
def pair(p,k):return '/'.join(format(f(p,k+i),'.2f') for i in ('50','95'))
def pct(p):return format(100*f(p,'good')/f(p,'window_n'),'.1f')+'%'
def passed(p):return '通过' if p['sustainable']=='True' else '未通过'
def label(p):return arms[p['arm']]
def table(header,data):
 return ['|'+header+'|','|'+'---|'*(header.count('|')+1)]+['|'+'|'.join(str(x) for x in row)+'|' for row in data]+['']
def line(p):
 return [label(p),p['rate'],passed(p),round(f(p,'complete_rps'),3),round(f(p,'out_s'),2),pair(p,'queue'),round(f(p,'drift_ms'),2),pair(p,'ttft'),pair(p,'tpot'),round(f(p,'e2e95'),2),pct(p),round(f(p,'goodput'),3),p['run']]
def breakdown(rows):
 return table('路径|到达|持续|完成/s|输出 tok/s|排队|排队漂移|TTFT|TPOT|E2E P95|达标率|goodput|run_id',map(line,rows))
m=['# P32 · 双 RTX 5090 上的 EP2 一致性模式容量','',
'OLMoE-1B-7B-0924-Instruct BF16，固定五类请求，单机双卡，周期性 open-loop。到达率、完成率与 goodput 均按 req/s 表示。延迟单位 ms，双值为 P50/P95。见[交互曲线](curves.html)和[方法与复现](METHOD.md)。','',
'## 扫描和 300 条复测均通过的最高到达率','',
'通过要求发送准时、零失败、窗口完成数至少为计划的 95%、排队漂移不超过 100 ms。拐点取扫描中排队 P95 连续两档超过 50 ms 的首档。吞吐取容量档的长确认窗口。峰值 goodput 单独在有效扫描和补测中选择，可能发生在更低的负载。','']
m+=table('配置|可持续到达|排队拐点|实测完成/s|输出 tok/s|含输入 tok/s|容量档 goodput|扫描峰值 goodput|峰值所在到达率',([label(c),c['capacity'],c['knee'],*[format(f(c,k),'.2f') for k in ['complete_rps','out_s','total_s','goodput','peak_sweep_goodput']],c['peak_goodput_rps']] for c in C))
for i,j in [(0,1),(1,2),(0,2)]:
 a,b=C[i],C[j]
 m.append(f"- {label(a)} → {label(b)}，可持续到达率变化 {int(b['capacity'])-int(a['capacity']):+d} req/s，各自容量档输出吞吐变化 {100*(f(b,'out_s')/f(a,'out_s')-1):+.1f}%。")
m+=['','## 边界长确认','', '每档连续 300 条，窗口含 250 条计划请求。完成数按实际结束时刻，达标率按到达队列计算。吞吐平台附近即使输出速度继续增加，积压也可能持续增长。','']
m+=breakdown([p for p in P if p['phase']=='confirm'])
m+=['## 相同到达率下的扫描','', '每档连续 150 条，窗口含 100 条计划请求。goodput 只计 TTFT ≤350、TPOT ≤35 且 E2E ≤1300 ms 的成功请求。','']
scan=sorted([p for p in P if p['phase']!='confirm'],key=lambda p:int(p['rate']))
m+=breakdown(scan)
m+=['## 容量档按负载拆分','']
m+=table('配置|类型|达标/计划|TTFT P50|TPOT P50|E2E P50',([label(p),p['tag'],p['good']+'/'+p['n'],*[round(f(p,k),2) for k in ['ttft','tpot','e2e']]] for p in read('workloads') if p['run'] in {c['confirm_run'] for c in C}))
m+=['## 一致性和审计','', '逐行比较 50,304 维 logits，同调度 P30 为参考。阈值为最大绝对误差 ≤0.5、相对 L2 ≤0.02、余弦 ≥0.9998、top-1 一致。两份调度生成 token 与 P28 参考核对。','']
m+=table('重放|分叉/请求|输出 token|logits 行|最大绝对误差|最大相对 L2|最小余弦|两卡 Graph 回放',([r['tag'],r['forks']+'/'+r['requests'],r['tokens'],r['rows'],r['maxabs'],r['rel_l2'],r['cos'],r['rank0_graphs']+'/'+r['rank1_graphs']] for r in R))
m+=table('配置|有效档请求数（含头尾）|失败|生成分叉|发送超时无效档|最大有效发送滞后 ms',([label(c),c['valid_n'],c['fail'],c['diff'],c['invalid_points'],round(max(f(p,'lag_max') for p in P if p['arm']==c['arm']),3)] for c in C))
for p in A:
 if p not in P:m.append(f"- 无效档 {p['run']}，最大发送延迟 {p['lag_max']} ms，失败 {p['fail']}，分叉 {p['diff']}。")
m+=['','[原始点汇总](points.csv) · [请求](requests.csv) · [负载分类](workloads.csv) · [重放](replay.csv) · [环境](versions.txt) · [GPU](gpu.csv)','',
'每条路径仅部署一次，边界来自有限时长的整数速率扫描。测试覆盖固定请求流，无法证明全天候稳定性或其它分布下的最大容量。Graph 与完整路径的增量包含混合投影和专家执行两项变化，不能单独归因。']
if (D/'NOTES.md').exists():m+=['',(D/'NOTES.md').read_text()]
(D/'README.md').write_text(chr(10).join(m)+chr(10))
