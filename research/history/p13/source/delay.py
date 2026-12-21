from check import *
g=uuid.uuid4().hex
k='cmpl-'+g+'-0'
b=dict(model='olmoe',prompt=json.load(open('olmoe.json'))[0][:17],temperature=0,max_tokens=1,return_token_ids=True,ignore_eos=True)
p=call(18751,dict(b,kv_transfer_params=dict(do_remote_decode=True,do_remote_prefill=False)),g)
kv=p['kv_transfer_params']
try:
 claim(k,dict(kv,remote_engine_id='old'))
 raise AssertionError
except ValueError:pass
claim(k,kv)
try:
 claim(k,kv)
 raise AssertionError
except FileExistsError:pass
path(k,'stall').touch()
t=time.monotonic()
first=p['choices'][0]['token_ids']
d=call(18752,dict(b,max_tokens=7,prompt=b['prompt']+first,kv_transfer_params=dict(kv,carry_first=True)),g)
assert first+d['choices'][0]['token_ids']==json.loads(open('raw/check.jsonl').readline())['m']['choices'][0]['token_ids']
for _ in range(80):
 if not path(k,'grant').exists():break
 time.sleep(.1)
trace=[x for x in map(json.loads,open('raw/P.jsonl')) if x['key']==k]
print(json.dumps(dict(id=k,wall=time.monotonic()-t,trace=trace,read=json.loads(path(k,'done').read_text()),invalid_engine_rejected=True,replay_rejected=True)))
assert {'renew','notification','release'}<={x['event'] for x in trace} and not path(k,'grant').exists()
