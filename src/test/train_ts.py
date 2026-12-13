"""Single-GPU trainer for the financial time-series example (no Megatron launcher needed).

Reproduces examples/financial_timeseries/pretrain_ts.py (Megatron-LM fd8330e):
  * same tensors (train.pt / val.pt / test.pt / meta.pt from megatron_ts/preprocessing.py)
  * same target mask: isfinite(return) & isfinite(volume), NaNs zero-filled
  * same loss: masked (1-l1)*MSE + l1*MAE on return + lambda_v * volume, SUM over supervised
    elements divided by the global supervised count (== --calculate-per-token-loss)
  * optional per-horizon weights, AdamW + linear warmup + cosine decay to min-lr, bf16 autocast
Additions (all train-split-only, so no leakage):
  * --target-norm meta: standardise targets with meta["target_stats"] (the README says target
    scaling is the model's job; unscaled log-returns ~1e-3 are swamped by the volume term)
  * input standardisation per feature from a train sample
  * evaluation: masked MSE, R^2 vs. predicting the train mean, and per-horizon IC (Pearson)

    python train_ts.py --data D:/ffm_data/tensors --model mlp --iters 2000
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from megatron_ts.model import MODELS

KEYS = ["patches", "inst_id", "patch_tod", "target_return", "target_volshare"]


def load_split(path: Path, device: torch.device):
    if not path.exists():
        return None
    blob = torch.load(path, map_location="cpu", mmap=True)
    nbytes = sum(blob[k].numel() * blob[k].element_size() for k in KEYS)
    dev = device if nbytes < 3 * 1024**3 else torch.device("cpu")  # small enough -> keep on GPU
    return {k: blob[k].to(dev) for k in KEYS}


def make_batch(split, idx, device, in_mean, in_std, tgt_mean, tgt_std):
    b = {k: v[idx].to(device, non_blocking=True) for k, v in split.items()}
    tr, tv = b["target_return"], b["target_volshare"]
    mask = torch.isfinite(tr) & torch.isfinite(tv)
    tr, tv = torch.nan_to_num(tr), torch.nan_to_num(tv)
    if tgt_mean is not None:
        tr = (tr - tgt_mean[0]) / tgt_std[0]
        tv = (tv - tgt_mean[1]) / tgt_std[1]
    patches = (b["patches"] - in_mean) / in_std
    return patches, b["inst_id"], b["patch_tod"], tr, tv, mask


def loss_fn(out, tr, tv, mask, args, hw):
    m = mask.to(out["return"].dtype)
    if hw is not None:
        m = m * hw
    def reg(pred, tgt):
        d = pred.float() - tgt
        return (1 - args.l1) * d.pow(2) + args.l1 * d.abs()
    se_r = (reg(out["return"], tr) * m).sum()
    se_v = (reg(out["volshare"], tv) * m).sum()
    n = mask.sum().clamp_min(1)
    return (se_r + args.lambda_volume * se_v) / n, se_r / n, se_v / n


@torch.no_grad()
def evaluate(model, split, args, device, norm, max_batches=None):
    """Masked metrics in the ORIGINAL target units (de-normalised)."""
    model.eval()
    in_mean, in_std, tgt_mean, tgt_std = norm
    H = split["target_return"].shape[-1]
    acc = {k: torch.zeros(2, H, dtype=torch.float64, device=device)
           for k in ["n", "sx", "sy", "sxx", "syy", "sxy", "se"]}
    N = split["inst_id"].shape[0]
    bs = args.eval_batch
    for bi, s in enumerate(range(0, N, bs)):
        if max_batches and bi >= max_batches:
            break
        idx = torch.arange(s, min(s + bs, N), device=split["inst_id"].device)
        p, i, t, tr, tv, mask = make_batch(split, idx, device, in_mean, in_std, tgt_mean, tgt_std)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            out = model(p, i, t)
        preds = torch.stack([out["return"].float(), out["volshare"].float()])   # (2,B,L,H)
        tgts = torch.stack([tr, tv])
        if tgt_mean is not None:  # back to raw units
            preds = preds * tgt_std.view(2, 1, 1, H) + tgt_mean.view(2, 1, 1, H)
            tgts = tgts * tgt_std.view(2, 1, 1, H) + tgt_mean.view(2, 1, 1, H)
        m = mask.unsqueeze(0).expand_as(preds).double()
        x, y = preds.double() * m, tgts.double() * m
        red = lambda z: z.sum(dim=(1, 2))  # -> (2, H)
        acc["n"] += red(m); acc["sx"] += red(x); acc["sy"] += red(y)
        acc["sxx"] += red(x * x); acc["syy"] += red(y * y); acc["sxy"] += red(x * y)
        acc["se"] += red((x - y) ** 2)
    model.train()
    n = acc["n"].clamp_min(1)
    cov = acc["sxy"] / n - acc["sx"] / n * acc["sy"] / n
    vx = acc["sxx"] / n - (acc["sx"] / n) ** 2
    vy = acc["syy"] / n - (acc["sy"] / n) ** 2
    ic = cov / (vx.sqrt() * vy.sqrt()).clamp_min(1e-30)
    mse = acc["se"] / n
    # R^2 vs a constant forecast equal to the TRAIN mean (out-of-sample R^2)
    base = acc["syy"] / n - 2 * tgt_mean.double() * acc["sy"] / n + tgt_mean.double() ** 2 \
        if tgt_mean is not None else acc["syy"] / n
    r2 = 1 - mse / base.clamp_min(1e-30)
    return {"ic_return": ic[0].tolist(), "ic_volume": ic[1].tolist(),
            "r2_return": r2[0].tolist(), "r2_volume": r2[1].tolist(),
            "mse_return": mse[0].tolist(), "mse_volume": mse[1].tolist(),
            "n": acc["n"][0].long().tolist()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="dir with train/val/test/meta.pt")
    p.add_argument("--out", type=Path, default=None, help="run dir (default <data>/../runs/<name>)")
    p.add_argument("--model", choices=sorted(MODELS), default="mlp")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--eval-batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lambda-volume", type=float, default=1.0)
    p.add_argument("--l1", type=float, default=0.0, help="L1 fraction of the regression loss")
    p.add_argument("--horizon-weights", type=float, nargs="+", default=None)
    p.add_argument("--target-norm", choices=["meta", "none"], default="meta")
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=20, help="val batches per periodic eval")
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.bf16 = args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    meta = torch.load(args.data / "meta.pt", map_location="cpu", weights_only=False)
    H = len(meta["horizons"])
    print(f"[meta] instruments={meta['n_instruments']} F={len(meta['features'])} "
          f"P={meta['patch_len']} L={meta['context_len']} horizons={meta['horizons']} "
          f"windows={meta['window_counts']}")
    if device.type == "cuda":
        print(f"[device] {torch.cuda.get_device_name(0)}  bf16={args.bf16}  torch={torch.__version__}")

    t0 = time.perf_counter()
    splits = {n: load_split(args.data / f"{n}.pt", device) for n in ("train", "val", "test")}
    train = splits["train"]
    assert train is not None, "train.pt missing"
    N = train["inst_id"].shape[0]
    print(f"[data] loaded in {time.perf_counter() - t0:.1f}s: "
          + ", ".join(f"{k}={v['inst_id'].shape[0] if v else 0}" for k, v in splits.items())
          + f"  (train on {train['inst_id'].device})")

    # train-only normalisation stats
    sample = train["patches"][torch.randperm(N, device=train["patches"].device)[:4096]].float()
    F_ = sample.shape[-1]
    in_mean = sample.reshape(-1, F_).mean(0).to(device)
    in_std = sample.reshape(-1, F_).std(0).clamp_min(1e-8).to(device)
    if args.target_norm == "meta" and meta.get("target_stats"):
        st = meta["target_stats"]
        tgt_mean = torch.stack([st["return_mean"], st["volume_mean"]]).float().to(device)
        tgt_std = torch.stack([st["return_std"], st["volume_std"]]).float().clamp_min(1e-12).to(device)
    else:
        tgt_mean = tgt_std = None
    norm = (in_mean, in_std, tgt_mean, tgt_std)
    hw = None
    if args.horizon_weights:
        assert len(args.horizon_weights) == H, f"need {H} horizon weights"
        hw = torch.tensor(args.horizon_weights, device=device)

    model = MODELS[args.model](
        hidden=args.hidden, num_layers=args.layers, num_heads=args.heads,
        n_instruments=meta["n_instruments"], n_features=len(meta["features"]),
        patch_len=meta["patch_len"], context_len=meta["context_len"], n_horizons=H,
        n_tod=meta.get("num_tod_buckets", meta["patches_per_day"]),
    ).to(device)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[model] {args.model}  params={n_params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_at(it):
        if it < args.warmup:
            return args.lr * (it + 1) / args.warmup
        prog = min(1.0, (it - args.warmup) / max(1, args.iters - args.warmup))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))

    run_name = f"{args.model}_h{args.hidden}_l{args.layers}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = args.out or args.data.parent / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "log.jsonl", "w", encoding="utf-8")

    model.train()
    t0 = time.perf_counter()
    run = {"loss": 0.0, "ret": 0.0, "vol": 0.0, "k": 0}
    for it in range(args.iters):
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        idx = torch.randint(0, N, (args.batch,), device=train["inst_id"].device)
        pt, ii, tod, tr, tv, mask = make_batch(train, idx, device, *norm)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            out = model(pt, ii, tod)
        loss, lr_, lv_ = loss_fn(out, tr, tv, mask, args, hw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run["loss"] += loss.item(); run["ret"] += lr_.item(); run["vol"] += lv_.item(); run["k"] += 1
        if (it + 1) % args.log_interval == 0:
            k = run["k"]
            el = time.perf_counter() - t0
            rec = {"iter": it + 1, "lr": lr_at(it), "loss": run["loss"] / k,
                   "return_mse": run["ret"] / k, "volume_mse": run["vol"] / k,
                   "it_per_s": (it + 1) / el}
            mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
            print(f"iter {it + 1:6d} | lr {rec['lr']:.2e} | loss {rec['loss']:.4f} | "
                  f"ret {rec['return_mse']:.4f} | vol {rec['volume_mse']:.4f} | "
                  f"{rec['it_per_s']:.1f} it/s | mem {mem:.0f}MB", flush=True)
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            run = {"loss": 0.0, "ret": 0.0, "vol": 0.0, "k": 0}
        if splits["val"] is not None and (it + 1) % args.eval_interval == 0:
            ev = evaluate(model, splits["val"], args, device, norm, max_batches=args.eval_iters)
            print(f"  [val@{it + 1}] IC_ret {fmt(ev['ic_return'])} | R2_ret {fmt(ev['r2_return'])}"
                  f" | IC_vol {fmt(ev['ic_volume'])}")
            log_f.write(json.dumps({"iter": it + 1, "val": ev}) + "\n"); log_f.flush()

    train_time = time.perf_counter() - t0
    final = {"args": {k: str(v) for k, v in vars(args).items()}, "params": n_params,
             "train_seconds": train_time, "horizons": meta["horizons"]}
    for name in ("val", "test"):
        if splits[name] is not None:
            ev = evaluate(model, splits[name], args, device, norm)
            final[name] = ev
            print(f"[{name}] horizons {meta['horizons']}")
            for k in ("ic_return", "r2_return", "ic_volume", "r2_volume"):
                print(f"  {k:10s} {fmt(ev[k])}")
    torch.save({"model": model.state_dict(), "args": vars(args), "norm": [x if x is None else x.cpu() for x in norm]},
               out_dir / "model.pt")
    (out_dir / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[done] {args.iters} iters in {train_time:.1f}s -> {out_dir}")


def fmt(xs):
    return "[" + ", ".join(f"{x:+.4f}" for x in xs) + "]"


if __name__ == "__main__":
    main()
