from pathlib import Path
import sys, tempfile, contextlib, io
sys.path.insert(0,str(Path(__file__).parent/'baseline'))
import export_weights as old
import stream_export as new
import torch
from safetensors.torch import save_file

def run():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        shard=root/'example.safetensors'
        x=torch.tensor([0,-32768,1,0x3f80,-16512,0x7f7f,-129,42,13,21,10,11,12,15,19,20,27],dtype=torch.int16).view(torch.bfloat16)
        alias={'head':'matrix'}
        shapes={'matrix':[17],'other':[3]}
        def export(fn,d,*args):
            with contextlib.redirect_stdout(io.StringIO()):
                fn(shard,root/d,{'fixture':True},alias,shapes,*args)
        for present in (False,True):
            tensors={'matrix':x,'other':x[:3].clone()}
            if present:tensors['head']=x.clone()
            save_file(tensors,shard)
            ref='ref'+str(present)
            export(old.export,ref)
            for limit in [4,8,16,64,96]:
                dst=ref+'-'+str(limit)
                export(new.export,dst,limit)
                for key in ('weights.bin','manifest.json','source-index.json'):
                    assert (root/ref/key).read_bytes()==(root/dst/key).read_bytes()
                try:export(new.export,dst,limit)
                except FileExistsError:pass
                else:raise AssertionError("overwrite")
        print('PASS reference, signed zero, subnormal, extreme finite, alignment, absent/present alias, 10 block cases, overwrite')
        def reject(reason,tensors,limit=16):
            save_file(tensors,shard)
            try:export(new.export,'reject',limit)
            except ValueError:pass
            else:raise AssertionError(reason)
            assert not (root/'reject').exists()
            print('PASS rejected',reason)
        y=x.clone(); y[-1]=0
        reject('alias-last-partial',{**tensors,'head':y})
        for value in [float('inf'),float('nan')]:
            y=x.clone();y[-1]=value
            reject(str(value),{**tensors,'matrix':y,'head':y.clone()})
        reject('dtype',{**tensors,'other':x[:3].float()})
        reject('shape',{**tensors,'other':x[:2].clone()})
        reject('block',tensors,6)
        shard.write_bytes(shard.read_bytes()[:-1])
        try:export(new.export,'reject',12)
        except Exception as e:
            assert type(e).__name__=='SafetensorError'
        else:raise AssertionError('truncated')
        assert not (root/'reject').exists() and not list(root.glob('.p08-*'))
        print('PASS truncated and no partial output')
if __name__=='__main__':run()
