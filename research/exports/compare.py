"""Independent P02 reader and byte-for-byte comparisons, outside RSS timing."""
import csv
import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from baseline.weight_reader import read_manifest

def check(root, anchor):
    log = root/"logs"
    plan = json.loads((log/"plan.json").read_text())
    names = ['p02_saved']+[x[0] for x in plan]
    dirs = [anchor]+[root/n for n in names[1:]]
    for filename in ['manifest.json','source-index.json']:
        gold = (anchor/filename).read_bytes()
        if not all((d/filename).read_bytes()==gold for d in dirs):
            raise ValueError(filename)
    with ExitStack() as stack:
        streams = [stack.enter_context((d/'weights.bin').open('rb')) for d in dirs]
        manifest = read_manifest(streams[0])
        for s in streams:
            if read_manifest(s)!=manifest:raise ValueError("different manifest")
            s.seek(0)
        full = [hashlib.sha256() for _ in streams]
        out = csv.writer(stack.enter_context((log/'tensor_sha256.csv').open('w')))
        out.writerow(['tensor','target','nbytes','blocks_64','tail_bytes_64',*names])
        def compare_region(length, section=None):
            while length:
                n = min(4<<20, length)
                ref = streams[0].read(n)
                if len(ref)!=n:raise EOFError("truncated reference")
                for j, s in enumerate(streams):
                    payload = s.read(n) if j else ref
                    if ref!=payload:raise ValueError(f"{names[j]} at {s.tell()-n}")
                    full[j].update(payload)
                    if section:section[j].update(payload)
                length-=n
        def row(key, target, values):
            n=manifest['tensors'][target]['nbytes']
            out.writerow([key,target,n,(n+(64<<20)-1)//(64<<20),n%(64<<20),*values])
        hashes={}
        for key,e in manifest['tensors'].items():
            compare_region(e['offset']-streams[0].tell())
            parts=[hashlib.sha256() for _ in streams]
            compare_region(e['nbytes'],parts)
            hashes[key]=[h.hexdigest() for h in parts]
            if set(hashes[key])!={e['sha256']}:raise ValueError(key)
            row(key,key,hashes[key])
        for alias,target in manifest['aliases'].items():
            row(alias,target,hashes[target])
        total=(anchor/'weights.bin').stat().st_size
        compare_region(total-streams[0].tell())
        if any(s.read(1) for s in streams):raise ValueError("trailing bytes")
        fileout=csv.writer(stack.enter_context((log/'file_sha256.csv').open('w')))
        fileout.writerow(['name','bytes','sha256','manifest_sha256','source_index_sha256','identical'])
        for label,d,h in zip(names,dirs,full):
            digest=h.hexdigest()
            if digest!='843f712d5e052361026f7e13f59f498b6a964bd715ad52d688f5610928b40e74':
                raise ValueError(label)
            fileout.writerow([label,total,digest,*[hashlib.sha256((d/f).read_bytes()).hexdigest() for f in ['manifest.json','source-index.json']],True])
        print('PASS',len(names),'files',total,'bytes each',len(hashes),'physical tensors',manifest['aliases'])
if __name__=='__main__':
    check(Path(sys.argv[1]),Path(sys.argv[2]))
