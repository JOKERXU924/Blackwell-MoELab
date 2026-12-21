from measure import D,ref,plan
import csv,json,sys
V=D.parent
assert (D/'plan.json').read_bytes()==(V/'p17/steady/plan.json').read_bytes()
assert ref==json.load(open(V/'p28/stable_direct.json'))==json.load(open(V/'p28/stable_base.json'))
rows=[]
for arm in sys.argv[1:] or ['graph','mixed','fusion','expert','trim','fix','tile','local']:
 src=D if arm in ['graph','mixed','fusion','expert'] else V/('p33net' if arm=='local' else 'p33tile' if arm=='tile' else 'p33fix')
 assert (src/'plan.json').read_bytes()==(D/'plan.json').read_bytes()
 for s,n,g in [('base',5040,600),('direct',5043,627)]:
  assert (src/(s+'.json')).read_bytes()==(V/('p31/'+s+'.json')).read_bytes()
  tag=arm+'_'+s
  stats=json.load(open(src/(tag+'.stats')))
  assert len(stats)==2 and all(x['replay']==g for x in stats)
  assert stats[0]['steps']==json.load(open(V/('p32/bmm_'+s+'.stats')))[0]['steps']
  assert json.load(open(src/(tag+'.json')))==ref
  a=list(csv.DictReader(open(src/(tag+'.csv'))))
  assert len(a)==n and all(float(x['absmax'])<=.5 and float(x['rel_l2'])<=.02 and float(x['cos'])>=.9998 and x['top1_diff']=='0' for x in a)
  rows.append([tag,len(ref),sum(map(len,ref.values())),0,len(a),max(float(x['absmax']) for x in a),max(float(x['rel_l2']) for x in a),min(float(x['cos']) for x in a),g,g])
with open('replay.csv','w') as f:
 w=csv.writer(f);w.writerow(['tag','requests','tokens','forks','rows','maxabs','rel_l2','cos','rank0_graphs','rank1_graphs']);w.writerows(rows)
