import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from pathlib import Path
import numpy as np,csv
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':['Noto Sans CJK JP'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'text.color':'#172e45','xtick.color':'#516479','ytick.color':'#172e45'})
def read(p):return list(csv.DictReader(open(p+'.csv')))
def frame(title,sub,n=2):
 f,ax=plt.subplots(1,n,figsize=(13,5.7))
 f.subplots_adjust(left=.13,right=.97,bottom=.19,top=.72,wspace=.33)
 f.text(.055,.9,title,size=20,weight='bold')
 f.text(.055,.824,sub,size=11,color='#385269')
 return f,ax
def finish(f,name,footer):
 f.text(.055,.045,footer,size=9,color='#486580')
 f.savefig(name+'.png',dpi=160)
 plt.close(f)
def bars(ax,labels,x,title,colors):
 y=np.arange(len(x))
 ax.barh(y,x,.56,color=colors)
 ax.set_yticks(y,labels=labels);ax.invert_yaxis()
 ax.set_title(title,loc='left',fontsize=12,pad=12)
 scale=max(max(x),.1)
 ax.set_xlim(0,scale*1.25)
 ax.tick_params(length=0,pad=6)
 ax.grid(axis='x',color='#e0e9f1')
 for i,v in enumerate(x):ax.text(v+scale*.023,i,f'{v:.2f}',va='center',fontsize=10)
label={'single':'单卡','tp':'TP2','rep':'双副本','epnative':'原生 EP2','ep':'自研 EP2','pd':'1P1D'}
run=Path('id').read_text().strip()
w=[r for r in read('steady/window') if r['round']=='pool']
f,ax=frame('OLMoE   /   相同到达计划下的交付量与达标率','BF16     10 请求/秒     每轮取第 1 至 4.5 秒，合计 10.5 秒     每种部署 105 个计划到达请求')
for a,k,t,c in zip(ax,['out_s','goodput'],['实际送达的输出 token / 秒','满足全部 SLO 的请求 / 秒'],['#3068a5','#087f76']):
 bars(a,[label[r['mode']] for r in w],[float(r[k]) for r in w],t,['#8497ab' if r['mode']=='single' else c for r in w])
finish(f,'steady_service',run+'-s2    |    单卡仅作参考，其余均为两张 RTX 5090。固定流量下的观测值不代表饱和容量。')
f,ax=frame('Qwen3-0.6B   /   FP32 单请求引擎','同一份权重和 token 轨迹     GPU 1     CPU 墙钟中位数，包含传输与同步')
data=read('fp32')
for a,stage,title in zip(ax,['ttft','decode'],['首 token 延迟  /  ms','稳态 decode  /  ms 每 token']):
 for i,(k,l,c) in enumerate([('sequence','cuBLAS sequence','#3966a0'),('prefix','Prefix256','#03857c')]):
  x=np.arange(3)+(i-.5)*.34
  v=[float(r['median_ms']) for r in data if r['path']==k and r['stage']==stage]
  a.bar(x,v,.32,label=l,color=c)
  for j,q in zip(x,v):a.text(j,q+max(v)*.03,f'{q:.2f}',ha='center',size=10)
 a.set_title(title,loc='left',fontsize=12,pad=10)
 a.set_xticks(range(3),labels=['32 tokens','128 tokens','512 tokens'])
 a.set_ylim(0,max(a.get_ylim())*1.2)
 a.grid(axis='y',color='#e0e9f1')
 a.tick_params(length=0,pad=6)
ax[0].legend(loc='upper left',frameon=False,fontsize=9)
finish(f,'cuda_fp32',run+'    |    每档 9 次首 token，63 次稳态解码。逐 token 教学实现、FP16 与 Transformers 分表呈现。')
f,ax=frame('OLMoE   /   开环延迟与闭环吞吐分列','左图按每秒 12.5 个请求发送，右图保持 4 个并发。每种配置每图各 30 个请求。')
for a,kind,k,title,c in zip(ax,['open','closed'],['ttft95','out_s'],['开环 TTFT p95  /  ms','闭环输出 token / 秒'],['#a65627','#34699c']):
 D=[r for r in read('service') if r['mode'] in label and r['kind']==kind]
 bars(a,[label[r['mode']] for r in D],[float(r[k]) for r in D],title,c)
finish(f,'short_service',run+'    |    每图仅在相同负载生成方式内比较。三个短轮次，尾延迟不作稳定性承诺。')
