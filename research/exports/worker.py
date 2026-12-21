"""One fresh process. The P02 exporter is imported unmodified."""
import sys, time, resource, json
from pathlib import Path
mode = sys.argv.pop(1)
sys.path.insert(0, str(Path(__file__).parent / 'baseline'))
if mode in ('original','matched'):
    import export_weights as exporter
if mode != 'original':
    import stream_export as exporter
before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t=time.perf_counter()
exporter.main()
print(json.dumps(dict(main_s=time.perf_counter()-t,post_import_hwm_kib=before)))
