import shutil,json
from pathlib import Path
D=Path("steady")
D.mkdir(exist_ok=True)
for folder in ['raw','live']:(D/folder).mkdir(exist_ok=True)
for path in ['queue17.py','run.sh','suite.sh','modes.sh','connector.py','gateway.py','lease.py']:
 shutil.copy(path,D/path)
shutil.copytree("queue17-1.dist-info",D/"queue17-1.dist-info",dirs_exist_ok=True)
(D/'env.sh').write_text(Path('env.sh').read_text().replace('../','../../'))
(D/'id').write_text(Path('id').read_text().strip()+'-s2')
s=Path('client.py').read_text()
s=s[:s.index('   for kind in (')]+"   await go(c,'open',j,P['jobs'])\nasyncio.run(main())\n"
(D/'client.py').write_text(s.replace('else 32)','else 64)'))
p=json.load(open('plan.json'))
p.update(modes=p['modes'][:6],open_rps=10,window_ms=[1000,4500],rounds=3)
old=p['jobs'];jobs=[]
for i in range(50):
 x=old[i%10]
 n,o=[(8,64),(512,8),(512,64),(192,16),(192,16)][i%5]
 a=(x['ids']*2)[:n]
 if i%5==3:a[160]=2000+i
 else:a[0]=2000+i
 assert len(a)==n and n+o<=1024
 jobs.append(dict(tag=x['tag'],ids=a,n=n,out=o,at_ms=i*100))
p['jobs']=jobs
json.dump(p,open(D/'plan.json','w'),indent=1)
