"""PSRN 0.1.3 native Windows technical qualification, NOT an AGI benchmark."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

OPS = ["Add", "Mul", "Sub", "Identity", "Exp", "Neg"]
LIMIT = 600
VRAM = 22000
SEED = 901


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def gpu():
    try:
        p = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=True)
        a = p.stdout.strip().split(",")
        return {"util": float(a[0]), "used_mib": float(a[1]), "total_mib": float(a[2]),
                "temp": a[3].strip(), "watts": a[4].strip()}
    except Exception:
        return None


def worker(out, mode):
    start = time.perf_counter()
    import numpy as np
    import sympy as sp
    import torch
    import psrn
    from psrn.model.regressor import PSRN_Regressor
    assert md.version("psrn") == "0.1.3", "Unexpected PSRN version"
    assert torch.cuda.is_available(), "CUDA unavailable"
    assert "3090" in torch.cuda.get_device_name(0), "Expected RTX 3090"
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., VRAM * 1048576 / total), 0)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    data = Path(psrn.__file__).parent / "data" / "custom_data.csv"
    raw = data.read_bytes()
    a = np.loadtxt(data, delimiter=",")
    x, y = a[:, :1], a[:, 1:2]
    assert a.shape == (20, 2) and np.allclose(y[:, 0], np.sinh(x[:, 0]), atol=1e-12, rtol=1e-12), "Unexpected upstream fixture"
    # Same training samples for both runs; no target expression passed to PSE.
    mask = out / "mask"
    mask.mkdir(exist_ok=True)
    before = sorted(p.name for p in mask.glob("*.npy"))
    t0 = time.perf_counter()
    reg = PSRN_Regressor(variables=["x0"], operators=OPS, n_symbol_layers=3,
        n_inputs=2, n_sample_variables=1, use_dr_mask=True,
        dr_mask_dir=str(mask), use_const=True, device="cuda",
        token_generator_config={"base": {"has_const": True, "tokens": OPS}},
        stage_config={"default": {"operators": OPS, "time_limit": 150,
                                  "n_psrn_inputs": 2, "n_sample_variables": 1},
                      "stages": [{}]})
    torch.cuda.synchronize()
    init_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    flag, frontier = reg.fit(x, y, n_down_sample=20, top_k=10, use_threshold=True,
                             threshold=1e-8, probe=None, real_time_display=False)
    torch.cuda.synchronize()
    fit_s = time.perf_counter() - t0
    assert frontier, "No expression returned"
    # Rank by independently recomputed training MSE only; do not select on test.
    z = sp.Symbol("x0")
    def evaluate(expr, values):
        f = sp.lambdify(z, expr, modules="numpy")
        with np.errstate(all="ignore"):
            pred = np.asarray(f(values))
        if np.iscomplexobj(pred) or not np.all(np.isfinite(pred)):
            raise ValueError("Nonfinite/complex prediction")
        return np.broadcast_to(pred, values.shape).astype(np.float64)
    candidates = []
    for row in frontier:
        try:
            expr = sp.sympify(str(row[0]))
            if expr.free_symbols - {z}:
                continue
            mse = float(np.mean((evaluate(expr, x[:, 0])-y[:, 0])**2))
            if np.isfinite(mse):
                candidates.append((mse, int(sp.count_ops(expr)), str(expr), expr))
        except Exception:
            continue
    assert candidates, "No valid numerical expression"
    train_mse, _, expression, expr = min(candidates, key=lambda a: a[:3])
    id_x = (x[:-1, 0] + x[1:, 0]) / 2
    ood_x = np.r_[np.linspace(-2, -1.05, 32), np.linspace(1.05, 2, 32)]
    def error(v):
        try:
            d = evaluate(expr, v) - np.sinh(v)
            e = float(np.mean(d*d))
            return e if np.isfinite(e) else None
        except Exception:
            return None
    id_mse, ood_mse = error(id_x), error(ood_x)
    # Strong fixed exponential-basis control; not blind equation discovery.
    t0 = time.perf_counter()
    def features(v):
        return np.column_stack((np.exp(v), np.exp(-v), np.ones(len(v))))
    w = np.linalg.lstsq(features(x[:, 0]), y[:, 0], rcond=None)[0]
    base = {k: float(np.mean((features(v)@w-np.sinh(v))**2))
            for k, v in (("train", x[:, 0]), ("id", id_x), ("ood", ood_x))}
    base["seconds"] = time.perf_counter() - t0
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in mask.glob("*.npy")}
    peak = torch.cuda.max_memory_reserved() / 1048576
    passed = (train_mse <= 1e-6 and id_mse is not None and id_mse <= 1e-6
              and ood_mse is not None and ood_mse <= 1e-4 and peak <= VRAM
              and bool(after) and (mode != "cold" or not before)
              and (mode != "warm" or set(before) == set(after)))
    record = dict(mode=mode, status="complete", passed=bool(passed), expression=expression,
        upstream_flag=bool(flag), train_mse=train_mse, id_mse=id_mse, ood_mse=ood_mse,
        initialization_seconds=init_s, fit_seconds=fit_s, worker_seconds=time.perf_counter()-start,
        torch_peak_reserved_mib=peak, torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/1048576,
        data_sha256=hashlib.sha256(raw).hexdigest(), masks_before=before, masks_after=after,
        versions={k: md.version(k) for k in ("psrn","torch","numpy","sympy","symengine","deap","scipy")},
        python=sys.version.split()[0], device=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
        seed=SEED, operators=OPS, layers=3, inputs=2, baseline_fixed_exponential_basis=base)
    dump(out / (mode + ".json"), record)
    print(json.dumps(record, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["cold", "warm"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.out.resolve(), args.worker)
        return
    start = time.monotonic()
    out = Path("fuckit_pse_runs") / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    out = out.resolve()
    try:
        import psutil
        psutil.cpu_percent()
    except ImportError:
        psutil = None
    results = []
    reason = None
    for mode in ("cold", "warm"):
        initial = gpu()
        if initial is None or initial["used_mib"] >= VRAM:
            reason = "GPU telemetry unavailable or GPU already above guard"
            break
        peak_gpu = initial["used_mib"]
        mode_start = time.monotonic()
        print("Starting", mode, "with", LIMIT-(mode_start-start), "seconds remaining", flush=True)
        with (out / (mode + ".log")).open("w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                "--worker", mode, "--out", str(out)], stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED":"1", "PYTHONUTF8":"1"})
            last = -5.
            try:
                while proc.poll() is None:
                    elapsed = time.monotonic()-start
                    if elapsed >= LIMIT:
                        reason = "600s total wall limit"
                        break
                    g = gpu()
                    if g is None:
                        reason = "GPU telemetry unavailable"
                        break
                    peak_gpu = max(peak_gpu, g["used_mib"])
                    if g["used_mib"] >= VRAM:
                        reason = "22000 MiB whole-device guard"
                        break
                    if elapsed-last >= 5:
                        cpu = psutil.cpu_percent() if psutil else None
                        ram = psutil.virtual_memory().percent if psutil else None
                        print(f"{mode} elapsed={elapsed:.1f}s remaining_budget={max(0,LIMIT-elapsed):.1f}s CPU={cpu}% RAM={ram}% GPU={g}", flush=True)
                        last = elapsed
                    time.sleep(.5)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
        report = out / (mode + ".json")
        result = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
        result.update(returncode=proc.returncode, parent_wall_seconds=time.monotonic()-mode_start,
                      sampled_peak_whole_gpu_mib=peak_gpu)
        results.append(result)
        if reason or proc.returncode != 0 or result.get("status") != "complete":
            reason = reason or f"{mode} worker failed; inspect {mode}.log"
            print((out / (mode + ".log")).read_text(encoding="utf-8", errors="replace")[-5000:], flush=True)
            break
        print(mode, "expression:", result["expression"], "ID/OOD MSE:", result["id_mse"], result["ood_mse"], flush=True)
    passed = (not reason and len(results)==2 and all(r.get("passed") for r in results)
              and results[0]["masks_after"] == results[1]["masks_after"])
    summary = dict(status="QUALIFIED_TECHNICAL_ONLY" if passed else "NOT_QUALIFIED",
                   wall_seconds=time.monotonic()-start, reason=reason, runs=results)
    dump(out / "report.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print("Report:", out / "report.json", flush=True)


if __name__ == "__main__":
    main()
