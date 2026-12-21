"""Fail closed: deadline reports incomplete drain, never issues a forced release."""
import json,time,sys
from pathlib import Path
live=Path('live')
def records(f):
    p=Path('raw')/f
    return list(map(json.loads,p.read_text().splitlines())) if p.exists() else []
def audit():
    flow=records('gateway.jsonl')
    def keys(rows,name,field='event'):
        return {x['key'] for x in rows if x.get(field)==name}
    queue=keys(flow,'queued','state')
    ok=keys(flow,'completed','state') & keys(flow,'decoding','state')
    p,d=records('P.jsonl'),records('D.jsonl')
    result={'pending':len(queue-keys(flow,'drained','state')),'grants':len(list(live.glob('*.grant'))),'acked':(live/'idle').exists()}
    for role in 'PD':
        a=[x for x in records('pd-'+role+'.queue') if 'free_blocks' in x]
        result[role+'_free']=a[-1]['free_blocks'] if a else None
        result[role+'_missing']=len(ok-{x['key'] for x in a})
    result['incomplete']=len(ok-(keys(p,'notification')&keys(p,'release')&keys(d,'DONE')))
    result['completed_pd']=len(ok)
    return result
if __name__=='__main__':
    (live/'drain').touch()
    deadline=time.monotonic()+float(sys.argv[1] if len(sys.argv)>1 else 45)
    while time.monotonic()<deadline:
        try:r=audit()
        except json.JSONDecodeError:
            time.sleep(.1);continue
        if r['acked'] and not any(r[k] for k in ('pending','grants','incomplete','P_missing','D_missing')) and r['P_free']==r['D_free']==255:
            # Retire only completed transfers after both allocators and peer
            # acknowledgments have been checked. Keep used-ID tombstones.
            from lease import path,guard
            with guard():
                for ev in records('gateway.jsonl'):
                    if ev['state']=='completed':
                        for suffix in ('pin','done','plan','first'):
                            path(ev['key'],suffix).unlink(missing_ok=True)
            print('DRAINED',r,flush=True);break
        time.sleep(.2)
    else:raise SystemExit('DRAIN TIMEOUT '+str(audit()))
