import hashlib, json, pathlib, sys

root = pathlib.Path("models")
for f in json.load(open(root / "list.json"))["Data"]["Files"]:
    p = root / f["Name"]
    if p.suffix == ".py" or p.name.startswith("."):
        continue
    assert p.stat().st_size == f["Size"], p
    if "--sizes" not in sys.argv:
        assert hashlib.file_digest(p.open("rb"), "sha256").hexdigest() == f["Sha256"], p
    print(p, f["Size"], f["Sha256"], flush=True)
