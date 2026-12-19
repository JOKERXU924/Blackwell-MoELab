"""Project Nsight Compute detail CSVs onto numeric counters only."""
import csv
import sys
from pathlib import Path

backends = ['blas','naive','shared16','reg16x2','reg32x2','tile64x8x2',
            'warp','vec4','gemv','small4','halfblas','wmma','tile32x4','tile64x4']
metrics = ['DRAM Throughput','Compute (SM) Throughput','L2 Hit Rate',
           'Achieved Occupancy','Registers Per Thread']
dest = csv.writer(sys.stdout, lineterminator='\n')
dest.writerow(['M','N','K','backend','dram_pct','sm_pct','l2_hit_pct','occupancy_pct','regs_per_thread'])
files = sorted(Path(sys.argv[1]).glob('m*_b*.csv'))
if len(files) != 10:
    raise ValueError('expected 10 separate captures')
for path in files:
    m, index = path.stem[1:].split('_b')
    with path.open() as f:
        data = csv.DictReader(line for line in f if not line.startswith('=='))
        values = {r['Metric Name']:float(r['Metric Value'].replace(',',''))
                  for r in data if r['Metric Name'] in metrics}
    dest.writerow([m,2048,1024,backends[int(index)],*(values[k] for k in metrics)])
