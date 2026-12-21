from vllm.distributed.kv_transfer.kv_connector.v1.nixl_connector import NixlConnectorWorker
from types import SimpleNamespace
from collections import Counter
def poll(*messages):
 w.nixl_wrapper=SimpleNamespace(get_new_notifs=lambda:{'test':messages})
 return NixlConnectorWorker._get_new_notifs(w)
w=SimpleNamespace(_reqs_to_send={'new':123},_reqs_to_process={'new'},consumer_notification_counts_by_req=Counter())
assert not poll(b'old:1')
assert w._reqs_to_send=={'new':123} and w._reqs_to_process=={'new'}
assert poll(b'new:1')=={'new'}
assert not poll(b'new:1') and not w._reqs_to_send
print('PASS stale and duplicate notifications, simulated input to installed worker parser')
