"""BNqMark-20 exporter for v0.15a; official dataset contains executable pickles.
Run only if you trust the publisher and pinned dataset revision.
"""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

REV = "aa3e8d5920e6d702013026f99056e03ffff04cf7"
DATASET = "ferjorosa/bnqmark-20"

def convert_network(model, name):
    states = {}
    factors = []
    for cpd in model.get_cpds():
        v = list(cpd.variables)
        child = cpd.variable
        for node in v:
            s = list(cpd.state_names[node])
            if node in states and states[node] != s:
                raise ValueError(f"inconsistent state order: {node}")
            states[node] = s
        order = list(range(1, len(v))) + [0]
        a = cpd.values.transpose(order).reshape(-1).tolist()
        factors.append({"v": v[1:] + [child], "child": child, "a": a})
    if set(states) != set(model.nodes()):
        raise ValueError("incomplete network")
    return {"name": name, "states": states, "factors": factors}

def convert_query(row, network):
    def mapping(field):
        raw = row[field]
        if isinstance(raw, str):
            raw = json.loads(raw)
        return {v: network["states"][v].index(s) for v, s in raw.items()}
    t, e = mapping("target"), mapping("evidence")
    if set(t) & set(e):
        raise ValueError("overlapping evidence and target")
    p = float(row["probability"])
    if not 0 <= p <= 1:
        raise ValueError("invalid reference probability")
    return {"id": row["query_uuid"], "target": t, "evidence": e, "reference": p}

def self_test():
    import numpy as np
    from types import SimpleNamespace
    a = SimpleNamespace(variables=["A"], variable="A", state_names={"A":["a0","a1"]}, values=np.array([.3,.7]))
    b = SimpleNamespace(variables=["B","A"], variable="B", state_names={"A":["a0","a1"],"B":["b0","b1"]}, values=np.array([[.2,.9],[.8,.1]]))
    model = SimpleNamespace(get_cpds=lambda:[a,b],nodes=lambda:["A","B"])
    n = convert_network(model,"test")
    assert n["factors"][1]["v"] == ["A","B"]
    assert n["factors"][1]["a"] == [.2,.8,.9,.1]
    q = convert_query({"query_uuid":"q","target":'{"B":"b1"}',"evidence":'{"A":"a0"}',"probability":.8},n)
    assert q == {"id":"q","target":{"B":1},"evidence":{"A":0},"reference":.8}
    print("EXPORTER SELF-TEST PASS",flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--trust-pickle", action="store_true", help="explicitly trust executable pickle data at pinned official revision")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    if not args.trust_pickle:
        parser.error("Dataset uses pickle; review source and pass --trust-pickle only if trusted.")
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    import pgmpy
    start = time.monotonic()
    files = {}
    for config in ("bns","queries"):
        print(f"Downloading {config} at {REV}",flush=True)
        path = Path(hf_hub_download(DATASET, f"data/{config}/train.parquet", repo_type="dataset", revision=REV))
        files[config] = {"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"path":path}
    bns = pq.read_table(files["bns"]["path"],columns=["bn_uuid","bn_pickle"]).to_pylist()
    qs = pq.read_table(files["queries"]["path"],columns=["bn_uuid","query_uuid","target","evidence","probability"]).to_pylist()
    if len(bns)!=78 or len(qs)!=434:
        raise ValueError(f"Unexpected dataset counts: {len(bns)}/{len(qs)}")
    nets = {}
    for row in bns:
        name = row["bn_uuid"]
        nets[name] = convert_network(pickle.loads(row["bn_pickle"]),name)
        print(f"Exported {len(nets)}/78 elapsed={time.monotonic()-start:.1f}s",flush=True)
    if len(nets)!=78:
        raise ValueError("Duplicate network UUID")
    query_map = {name:[] for name in nets}
    for row in qs:
        name = row["bn_uuid"]
        query_map[name].append(convert_query(row,nets[name]))
    out = {"networks":list(nets.values()),"queries":query_map,"provenance":{"revision":REV,"dataset":DATASET,"pgmpy":pgmpy.__version__,"files":{k:v["sha256"] for k,v in files.items()}}}
    dest = Path("bnqmark_input.json")
    dest.write_text(json.dumps(out,allow_nan=False),encoding="utf-8")
    print(f"Exported {len(nets)} networks, {len(qs)} queries in {time.monotonic()-start:.1f}s: {dest.resolve()}",flush=True)
if __name__ == "__main__":
    main()
