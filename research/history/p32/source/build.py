from pathlib import Path
p=Path('../p17/steady/client.py').read_text().split('async def main():')[0]
p=p.replace('j,jobs):','j,jobs,hz,attempt):').replace("{kind}-{j}'","{kind}-{j}-{hz}-{attempt}'")
p=p.replace("P['closed'] if kind=='closed' else 64","len(jobs)")
p=p.replace("start+x['at_ms']*1000000","start+round(i*1e9/hz)").replace('await asyncio.sleep(max(0,(plan-clock())/1e9))','while clock()<plan:await asyncio.sleep(max(0,(plan-clock())/1e9))')
p=p.replace('await asyncio.sleep(.2)','await asyncio.sleep(.5)\n return results')
Path('client.py').write_text(p+Path('driver.inc').read_text())
