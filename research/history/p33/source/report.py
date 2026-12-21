from pathlib import Path
import csv
D=Path(__file__).resolve().parent
def read(s):return list(csv.DictReader(open(D/(s+'.csv'))))
names={'graph':'仅 Graph','mixed':'仅加投影分组','fusion':'仅加专家融合','expert':'P31 完整','trim':'小组回退','fix':'再加分片归并','tile':'再加大批分块','local':'P31 + SHM locality 1'}
def tbl(header,rows):
 return ['|'+header+'|','|'+'---|'*(header.count('|')+1)]+['|'+'|'.join(map(str,row))+'|' for row in rows]+['']
def f(p,k):return format(float(p[k]),'.2f')
def q(p,k):return '/'.join(f(p,k+i) for i in ['50','95'])
def label(p):return names[p['arm']]
P=read('points')
C=read('capacity')
assert {r['arm'] for r in C}==set(names)
R=read('replay')
assert len(R)==16
m=['# P33 · EP2 一致性模式独立消融与高负载修复','',
'双 RTX 5090，OLMoE BF16。八条路径均保留 Decode Graph。[统计定义和复现](METHOD.md) · [全部点](points.csv) · [配对差值](effects.csv) · [逐请求](requests.csv) · [重放](replay.csv)','']
if (D/'NOTES.md').exists():m.append((D/'NOTES.md').read_text())
m+=['','## 最高可持续档','', '每个档位需 150 条扫描和 300 条长复测都通过。以下为容量档长复测，单位 req/s、输出 token/s 和 ms。不同容量档的时延请结合下方同到达率表阅读。','']
m+=tbl('开关|路径|到达|完成/s|输出/s|TPOT P50/P95|goodput|有效请求|失败|分叉|无效档',([a,label(c),c['capacity'],f(c,'complete_rps'),f(c,'out_s'),q(c,'tpot'),f(c,'goodput'),c['valid_n'],c['fail'],c['diff'],c['invalid_points']] for a in names for c in C if c['arm']==a))
for hz in [11,12]:
 m+=['## 同负载长复测 · '+str(hz)+' req/s','', '250 条窗口请求中有 100 条长输出。延迟列为 P50/P95，单位 ms。达标要求同时满足 TTFT ≤350、TPOT ≤35、E2E ≤1300 ms。','']
 m+=tbl('路径|持续判据|输出/s|排队|漂移|TTFT|TPOT|长输出 E2E|长输出达标|总达标|goodput',([label(p),'通过' if p['sustainable']=='True' else '未过',f(p,'out_s'),q(p,'queue'),f(p,'drift_ms'),q(p,'ttft'),q(p,'tpot'),q(p,'long'),p['long_good']+'/100',p['good']+'/250',f(p,'goodput')] for a in names for p in P if p['arm']==a and p['rate']==str(hz) and p['phase']=='confirm' and p['valid']=='True'))
m+=['## 更换部署顺序后的独立复测','', '先启动 local，完全退出后再启动原 P31。每档 300 条，窗口含 250 条。未与主测试混合。','']
m+=tbl('run_id|输出/s|排队 P95|TTFT P50/P95|TPOT P50/P95|长输出 E2E P95|长输出达标|总达标|goodput|分叉',([p['run'],f(p,'out_s'),f(p,'queue95'),q(p,'ttft'),q(p,'tpot'),f(p,'long95'),p['long_good']+'/100',p['good']+'/250',f(p,'goodput'),p['diff']] for p in read('paired_points') if p['valid']=='True'))
m+=['## 通信对照','', '双卡 BF16 分支 all_reduce，单位 μs，数值为合成输入结果。copy 配置触发集合通信超时，未计入有效结果。','']
net=read('network')
m+=tbl('配置|4 行|8 行|192 行|199 行|512 行|519 行',([k]+[f(p,'median_us') for p in net if p['case']==k] for k in dict.fromkeys(p['case'] for p in net)))
m+=['## 两卡归并单测','', '合成互斥分支，实测 CUDA events，双 rank 较慢侧每轮均值取中位数，单位 μs。同列的原实现和候选来自同一次进程部署。','']
m+=tbl('行数|原实现 A|整批分片|原实现 B|分块分片',([a['rows'],f(a,'allreduce_us'),f(a,'split_us'),f(b,'allreduce_us'),f(b,'split_us')] for a,b in zip(read('combine_p33fix'),read('combine_p33tile'))))
m+=['## 调度重放','']
m+=tbl('重放|分叉/请求|行数|最大绝对误差|最大相对 L2|最低余弦|两卡 Graph 次数',([r['tag'],r['forks']+'/'+r['requests'],r['rows'],r['maxabs'],r['rel_l2'],r['cos'],r['rank0_graphs']+'/'+r['rank1_graphs']] for r in R))
m+=['## 原始结果索引','', '下表保留所有扫描、确认及无效重试。各部署目录中 raw/ep.jsonl、raw/ep-P.queue 和 raw/points.jsonl 按 run_id 与请求键关联。','']
m+=tbl('run_id|有效|持续|排队 P95|TTFT P95|TPOT P95|长 E2E P95|输出/s|goodput',([p['run'],p['valid'],p['sustainable'],*[f(p,k) for k in ['queue95','ttft95','tpot95','long95','out_s','goodput']]] for p in P))
(D/'README.md').write_text(chr(10).join(m)+chr(10))
