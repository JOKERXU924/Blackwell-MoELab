from measure import D,cfg,read,ref,plan
import hashlib,json,csv
V=D.parent
assert (D/'plan.json').read_bytes()==(V/'p17/steady/plan.json').read_bytes()
assert ref==json.load(open(V/'p28/stable_direct.json'))
for s in ('base','direct'):assert (D/(s+'.json')).read_bytes()==(V/('p31/'+s+'.json')).read_bytes()
out=[]
for arm in cfg['arms']:
 for s,n,r in [('base',5040,600),('direct',5043,627)]:
  tag=arm+'_'+s
  t=D/tag
  assert json.load(open(str(t)+'.json'))==ref
  stats=json.load(open(str(t)+'.stats'))
  assert len(stats)==2 and all(x['replay']==(0 if arm=='bmm' else r) for x in stats)
  a=list(csv.DictReader(open(str(t)+'.csv')))
  assert len(a)==n and all(float(x['absmax'])<=.5 and float(x['rel_l2'])<=.02 and float(x['cos'])>=.9998 and x['top1_diff']=='0' for x in a)
  out.append([tag,len(ref),sum(map(len,ref.values())),0,len(a),max(float(x['absmax']) for x in a),max(float(x['rel_l2']) for x in a),min(float(x['cos']) for x in a),stats[0]['replay'],stats[1]['replay']])
with (D/'replay.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['tag','requests','tokens','forks','rows','maxabs','rel_l2','cos','rank0_graphs','rank1_graphs']);w.writerows(out)
