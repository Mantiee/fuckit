#!/usr/bin/env python
"""Read-only comparison of local Crafter PPO optbench checkpoints and reports."""
import argparse
import json
from pathlib import Path


def load(path):
    import torch
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=True)


def tensor_delta(a, b):
    import torch
    a = a.detach().cpu()
    b = b.detach().cpu()
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "equal": False}
    if not (a.is_floating_point() or a.is_complex()):
        return {"equal": torch.equal(a, b), "dtype": str(a.dtype)}
    x, y = a.to(torch.float64), b.to(torch.float64)
    d = (x - y).abs()
    scale = torch.maximum(x.abs(), y.abs()).clamp_min(1e-12)
    return {
        "equal": torch.equal(a, b),
        "max_abs": float(d.max()) if d.numel() else 0.0,
        "mean_abs": float(d.mean()) if d.numel() else 0.0,
        "max_rel": float((d / scale).max()) if d.numel() else 0.0,
        "changed_elements": int(torch.count_nonzero(d)),
        "elements": d.numel(),
    }


def compare_mapping(a, b):
    import torch
    rows = []
    def walk(x, y, path):
        if torch.is_tensor(x) and torch.is_tensor(y):
            d = tensor_delta(x, y)
            if not d.get("equal", False):
                rows.append({"key": path, **d})
            return
        if isinstance(x, dict) and isinstance(y, dict):
            if set(x) != set(y):
                rows.append({"key": path, "same_keys": False,
                    "only_a": sorted(map(str, set(x)-set(y))),
                    "only_b": sorted(map(str, set(y)-set(x)))})
            for k in sorted(set(x) & set(y), key=str):
                walk(x[k], y[k], path + "." + str(k))
            return
        if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            if len(x) != len(y):
                rows.append({"key": path, "length_a": len(x), "length_b": len(y)})
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, path + "[" + str(i) + "]")
            return
        if x != y:
            rows.append({"key": path, "value_a": str(x), "value_b": str(y)})
    walk(a, b, "optimizer")
    return {"different_entries": rows[:100], "different_count": len(rows)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("crafter_ppo_runs"))
    p.add_argument("--seed", type=int, default=2701)
    p.add_argument("--a-dir", type=Path, help="First run directory; defaults to optbench_v027_baseline")
    p.add_argument("--b-dir", type=Path, help="Second run directory; defaults to optbench_v027_fast")
    args = p.parse_args()
    import torch
    base = args.a_dir or (args.root / "optbench_v027_baseline")
    fast = args.b_dir or (args.root / "optbench_v027_fast")
    graph_report = args.root / "optbench_v027_graph" / "report.json"
    a = load(base / f"seed{args.seed}.pt")
    b = load(fast / f"seed{args.seed}.pt")
    ar, br = a["record"], b["record"]

    params = []
    for name in sorted(set(a["model"]) | set(b["model"])):
        if name not in a["model"] or name not in b["model"]:
            params.append({"name": name, "missing": True})
            continue
        d = tensor_delta(a["model"][name], b["model"][name])
        if not d.get("equal", False):
            params.append({"name": name, **d})
    params.sort(key=lambda x: x.get("max_abs", 0.0), reverse=True)

    snapshots_a, snapshots_b = a.get("snapshot", []), b.get("snapshot", [])
    snapshot_rows = []
    for i, (x, y) in enumerate(zip(snapshots_a, snapshots_b)):
        snapshot_rows.append({
            "worker": i,
            "seed_equal": x.get("seed") == y.get("seed"),
            "episode_equal": x.get("episode") == y.get("episode"),
            "actions_equal": x.get("actions") == y.get("actions"),
            "actions_a": len(x.get("actions", [])),
            "actions_b": len(y.get("actions", [])),
            "first_action_difference": next((j for j, (u, v) in enumerate(zip(x.get("actions", []), y.get("actions", []))) if u != v), None),
            "first_action_difference_scope": "offset within the saved current-episode action history, not a global training timestep",
            "reward_equal": x.get("reward") == y.get("reward"),
            "frame_equal": x.get("frame_sha") == y.get("frame_sha"),
        })

    graph = None
    if graph_report.is_file():
        gr = json.loads(graph_report.read_text(encoding="utf-8"))
        graph = {
            "status": gr.get("status"),
            "inference_parity": gr.get("inference_parity"),
            "error": gr.get("error"),
        }

    result = {
        "source_checkpoint_sha256_equal": None,
        "model": {
            "all_exact": not params,
            "different_tensor_count": len(params),
            "top_parameter_differences": params[:12],
        },
        "optimizer": compare_mapping(a.get("optimizer", {}), b.get("optimizer", {})),
        "rng": {
            "torch_cpu_equal": torch.equal(a["torch_rng"], b["torch_rng"]),
            "torch_cuda_equal": torch.equal(a["cuda_rng"], b["cuda_rng"]),
        },
        "trajectory": {
            "physical_steps_a": ar.get("physical_steps"),
            "physical_steps_b": br.get("physical_steps"),
            "episodes_equal": ar.get("episodes") == br.get("episodes"),
            "episode_count_a": len(ar.get("episodes", [])),
            "episode_count_b": len(br.get("episodes", [])),
            "snapshot_worker_count_a": len(snapshots_a),
            "snapshot_worker_count_b": len(snapshots_b),
            "snapshot_workers": snapshot_rows,
            "record_hash_a": ar.get("trajectory_sha256"),
            "record_hash_b": br.get("trajectory_sha256"),
        },
        "benchmark": {
            "baseline_update_only_steps_per_s": json.loads((base / "report.json").read_text()).get("benchmark_update_only_steps_per_s"),
            "fast_update_only_steps_per_s": json.loads((fast / "report.json").read_text()).get("benchmark_update_only_steps_per_s"),
            "baseline_all_in_steps_per_s": json.loads((base / "report.json").read_text()).get("benchmark_allin_steps_per_s"),
            "fast_all_in_steps_per_s": json.loads((fast / "report.json").read_text()).get("benchmark_allin_steps_per_s"),
        },
        "graph": graph,
    }
    ra = json.loads((base / "report.json").read_text(encoding="utf-8"))
    rb = json.loads((fast / "report.json").read_text(encoding="utf-8"))
    result["source_checkpoint_sha256_equal"] = ra.get("source_checkpoint_sha256") == rb.get("source_checkpoint_sha256")
    fields=("cudnn_deterministic","deterministic_algorithms","cublas_workspace_config")
    result["configuration"] = {
        "a": {"mode":ra.get("mode"),"deterministic":ra.get("deterministic",False),
              "flags":{k:ra.get("fingerprint",{}).get(k,False if k!="cublas_workspace_config" else None) for k in fields}},
        "b": {"mode":rb.get("mode"),"deterministic":rb.get("deterministic",False),
              "flags":{k:rb.get("fingerprint",{}).get(k,False if k!="cublas_workspace_config" else None) for k in fields}},
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
