from pathlib import Path
p=Path('moelab_ep/owner.py')
s=p.read_text()
s='import os\nfrom .indexed import indexed\nfused=os.getenv("P31")=="expert"\n'+s
s=s.replace('    inv=torch.empty_like',"""    if fused and not debug:
        if not getattr(arena,'seen_index',False):
            print('P31 fused',rank,t,flush=True)
            arena.seen_index=True
        return indexed(x,perm,weights,w13,w2,offsets,ends)
    inv=torch.empty_like""")
p.write_text(s)
