from tokenizers import Tokenizer
import os,json,random
t=Tokenizer.from_file(os.environ['OLMOE']+'/tokenizer.json')
r=random.Random(5090)
def text(i,n):
 x=t.encode(f'Case {i}. Analyze the following list and explain its pattern. '+ ' '.join(str(r.randrange(99999)) for _ in range(n)),add_special_tokens=False).ids
 return x[:n]
prefix=text(97,160)
jobs=[]
for i in range(10):
 tag,n,o=[('short-long',32,32),('long-short',384,8),('long-long',384,32),('shared',192,16),('unique',192,16)][i%5]
 x=text(i,n)
 if tag=='shared':x=prefix+x[160:]
 else:x[0]=1000+i
 assert len(x)==n and n+o<=1024
 jobs.append(dict(tag=tag,ids=x,n=n,out=o,at_ms=i*80))
p=dict(revision=open('../models/olmoe/REVISION.txt').read().strip(),modes=['single','tp','rep','epnative','ep','pd','apc','nochunk'],rounds=3,closed=4,open_rps=12.5,slo_ms=dict(ttft=350,tpot=35,e2e=1300),max_lag_ms=10,timeout=30,params=dict(model='olmoe',stream=True,return_token_ids=True,ignore_eos=True,temperature=0,n=1),jobs=jobs)
json.dump(p,open('plan.json','w'),indent=1)
