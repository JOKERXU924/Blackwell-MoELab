import sys, json, statistics

data = {}
for r in map(json.loads, open(sys.argv[1])):
    data.setdefault(r["m"], {})[r["route"]] = statistics.median(r["samples_ms"])
json.dump(data, sys.stdout, indent=2)
