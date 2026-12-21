from analyse import *
rows=[]
for m in ['native','group','w8','mimo']:
    name='rowmimo_mtp' if m=='mimo' else ('row'+('' if m=='native' else m)+'_ng')
    if not (R/(name+'.pt')).exists():continue
    x,y=[torch.load(R/(s+'.pt'),weights_only=True) for s in (m,name)]
    a,b=[{r['batch']['tag']:r['batch']['ys'] for r in read(mode) if 'batch' in r} for mode in (m,name)]
    for k,u in x.items():
        v=y[k]
        assert u.shape==v.shape and torch.isfinite(v).all()
        mx=(u-v).abs().amax(1)
        rel=(u-v).norm(dim=1)/u.norm(dim=1)
        cos=torch.cosine_similarity(u.double(),v.double())
        fail=(mx>.5)|(rel>.02)|(cos<.9998)
        rows.append(dict(mode=name,fixture=k,bad=int(fail.sum()),n=len(v),absmax=float(mx.max()),relL2=float(rel.max()),cos=float(cos.min())))
    print(name,sum(t['bad'] for t in rows if t['mode']==name),[k for k in b if a[k]!=b[k]])
    json.dump({k:a[k]==b[k] for k in b},open(R/(name+'.diff'),'w'))
csvout('rowcheck',rows)
timed=[]
for m,name in [('native','row_ng'),('group','rowgroup_ng'),('w8','roww8_ng'),('mimo','rowmimo_mtp')]:
    if not (R/(name+'.perf')).exists():continue
    P=perf(m)
    for key,H in perf(name).items():
        L=P.get(key)
        if not L or len(H)!=3:continue
        ok=all(u['ys']==v['ys'] for u,v in zip(L,H))
        timed.append(dict(mode=name,work=key[0],**agg(L,'0'),**agg(H,'1'),ratio=round(st.median(x['tps'] for x in H)/st.median(x['tps'] for x in L),4),equal=ok))
csvout('rowtime',timed)
for name in ('row_ng','rowgroup_ng','roww8_ng','rowmimo_mtp'):
    diagnostic(name)
csvout('cost',cost)
