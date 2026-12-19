"""Offline checks using only the standard library."""
import csv
import json
import unittest
from pathlib import Path
from measure import jobs, plan, ref, cfg, evaluate

def rows(name):
    with Path('results',name+'.csv').open() as f:
        return list(csv.DictReader(f))

class Release(unittest.TestCase):
    def test_trace(self):
        self.assertEqual(plan['slo_ms'],dict(ttft=350,tpot=35,e2e=1300))
        self.assertEqual(len(ref),150)
        for schedule,n in [('base',750),('direct',768)]:
            steps=json.loads(Path(schedule+'.json').read_text())
            self.assertEqual(len(steps),n)
            counts={}
            for added,outputs in steps:
                for k in added:
                    self.assertNotIn(k,counts)
                    counts[k]=0
                for k,i in outputs.items():
                    self.assertEqual(i,counts[k])
                    counts[k]+=1
            self.assertEqual(counts,{k:len(v) for k,v in ref.items()})
            self.assertEqual(sum(counts.values()),5040)
            for k,v in counts.items():
                self.assertEqual(v,jobs[int(k)%50]['out'])

    def test_capacity(self):
        data=rows('points')
        for arm,limit in [('expert',11),('local',15)]:
            selected=[r for r in data if r['arm']==arm and r['valid']=='True']
            for rate,passed in [(limit,True),(limit+1,False)]:
                sample=[r for r in selected if int(r['rate'])==rate]
                self.assertEqual(sorted(int(r['n']) for r in sample),[150,300])
                for r in sample:
                    self.assertEqual(r['sustainable']=='True',passed)
                    self.assertAlmostEqual(float(r['goodput']),int(r['good'])/float(r['duration']))
        for r in rows('replay'):
            self.assertEqual(int(r['forks']),0)
            self.assertLessEqual(float(r['maxabs']),.5)
            self.assertLessEqual(float(r['rel_l2']),.02)
            self.assertGreaterEqual(float(r['cos']),.9998)

    def test_timing_gate(self):
        n=len(jobs)*cfg['cycles']
        items=[]
        for i in range(n):
            t=i*100000000
            items.append(dict(i=i,start=0,plan=t,send=t,lag=0,tag=jobs[i%50]['tag'],
                              status='reject',run_id='dummy',concurrent=1))
        def run():
            return evaluate(Path('ep-test-run'),'dummy',10,'sweep',0,items,{})
        self.assertEqual(run()['goodput'],0)
        self.assertFalse(run()['sustainable'])
        self.assertTrue(run()['valid'])
        items[-1].update(send=items[-1]['plan']+11000000,lag=11)
        self.assertFalse(run()['valid'])

if __name__=='__main__':
    unittest.main()
