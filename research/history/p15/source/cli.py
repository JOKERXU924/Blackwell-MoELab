import argparse,json
from engine import *
p=argparse.ArgumentParser(description='Start a fresh single-GPU OLMoE process with the requested weight representation')
p.add_argument('--weights',choices=['bf16','fp8-g64','fp8-g16'],required=True)
p.add_argument('--prompt',required=True)
p.add_argument('--tokens',type=int,default=16)
a=p.parse_args()
g={'bf16':0,'fp8-g64':64,'fp8-g16':16}[a.weights]
llm,r=start(g)
try:
    t=llm.get_tokenizer()
    ids=t.encode(a.prompt,add_special_tokens=False)
    if not ids or a.tokens<1 or len(ids)+a.tokens>1024:raise ValueError('empty prompt or length outside 1024')
    y=generate(llm,ids,a.tokens)
    print(json.dumps(dict(mode=a.weights,tokens=y,text=t.decode(y),ignore_eos=True),ensure_ascii=False))
finally:close(llm)
