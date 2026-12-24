"""Train and evaluate runs described in configs/experiments.yaml.

    python -m src.train --all                 # every run that has no result yet
    python -m src.train --run ft_effb0_s0     # one run
    python -m src.train --run X --smoke       # 20 steps, nothing saved

Each run writes results/runs/<name>.json (config, curves, metrics) and
results/preds/<name>.npz (logits for every evaluation set). Hyper-parameters are fixed
in advance; test sets are only read once, after the last epoch.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score

from src.data.gpu import Source, augment, normalize
from src.models.zoo import create

ROOT = Path(__file__).resolve().parents[1]
CKPT, RUNS, PREDS = ROOT / "checkpoints", ROOT / "results/runs", ROOT / "results/preds"


def expand(cfg_path: Path) -> dict[str, dict]:
    """Merge defaults into every run and expand `seeds` and `fractions` lists."""
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    runs = {}
    for name, spec in raw["runs"].items():
        spec = {**raw["defaults"], **(spec or {})}
        seeds, fractions = spec.pop("seeds"), spec.pop("fractions", [None])
        for frac in fractions:
            for s in seeds:
                full = name + (f"_f{int(frac * 100)}" if frac else "") + f"_s{s}"
                runs[full] = {**spec, "seed": s, "fraction": frac}
    return runs


@torch.no_grad()
def predict(model, src: Source, idx, view: str = "full", bs: int = 128) -> np.ndarray:
    """view: full | leaf (background blacked out) | background (leaf blacked out)."""
    model.eval()
    out = []
    for x, m, _ in src.batches(idx, bs, with_mask=view != "full"):
        if view != "full":
            x = x * (m if view == "leaf" else 1 - m)
        with torch.autocast("cuda"):
            out.append(model(normalize(x)).float().cpu())
    return torch.cat(out).numpy()


def scores(logits, y, allowed=None) -> dict:
    if allowed is not None:
        keep = np.full(logits.shape[1], -np.inf)
        keep[allowed] = 0
        logits = logits + keep
    top = np.argsort(-logits, 1)[:, :3]
    return {"acc": float((top[:, 0] == y).mean()), "top3": float((top == y[:, None]).any(1).mean()),
            "macro_f1": float(f1_score(y, top[:, 0], labels=np.unique(y), average="macro",
                                       zero_division=0))}


def stratified_fraction(idx, y, frac, rng):
    return np.concatenate([rng.permutation(idx[y[idx] == c])[: max(1, round(frac * (y[idx] == c).sum()))]
                           for c in np.unique(y[idx])])


def run_one(name: str, cfg: dict, data: dict, smoke: bool = False) -> None:
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    pv, pdoc = data["plantvillage"], data["plantdoc"]
    train_src = data[cfg["train_on"]]
    column = "random_split" if cfg["random_split"] else "split"
    idx = train_src.index("train", column)
    if cfg["fraction"]:
        idx = stratified_fraction(idx, train_src.labels, cfg["fraction"], rng)

    model = create(cfg["model"], pretrained=cfg["init"] == "imagenet", depth=cfg["depth"]).cuda()
    if cfg["init"] not in ("imagenet", "random"):
        model.load_state_dict(torch.load(CKPT / f"{cfg['init']}_s{cfg['seed']}.pt", weights_only=True))
    if cfg["probe"]:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg["optimizer"] == "adamw":
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    else:
        opt = torch.optim.SGD(params, lr=cfg["lr"], momentum=0.9, nesterov=True,
                              weight_decay=cfg["weight_decay"])
    bs = cfg["batch_size"]
    total = max(1, len(idx) // bs) * cfg["epochs"]
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.5 * (1 + np.cos(np.pi * min(1, s / total))) + 1e-3))
    scaler = torch.amp.GradScaler("cuda")
    use_mask = cfg["bg_prob"] > 0

    curves, t0, seen = [], time.time(), 0
    for epoch in range(cfg["epochs"]):
        model.train(not cfg["probe"])  # a linear probe keeps BatchNorm statistics frozen
        tot = torch.zeros(3, device="cuda")
        for step, (x, m, y) in enumerate(train_src.batches(idx, bs, True, rng, True, use_mask)):
            x = augment(x, m, cfg["aug"], cfg["bg_prob"], cfg["zoom_out"])
            with torch.autocast("cuda"):
                out = model(x)
                loss = F.cross_entropy(out, y, label_smoothing=cfg["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += torch.stack([loss.detach() * len(y), (out.argmax(1) == y).sum().float(),
                                torch.tensor(float(len(y)), device="cuda")])
            seen += len(y)
            if smoke and step == 20:
                torch.cuda.synchronize()
                print(f"{name}: smoke ok, {seen / (time.time() - t0):.0f} img/s, "
                      f"loss {loss.item():.2f}, VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f}")
                torch.cuda.reset_peak_memory_stats()
                return
        rec = {"epoch": epoch + 1, "train_loss": (tot[0] / tot[2]).item(), "train_acc": (tot[1] / tot[2]).item()}
        if cfg["train_on"] == "plantvillage":
            v = pv.index("val", column)
            rec["val_acc"] = scores(predict(model, pv, v), pv.labels[v])["acc"]
        curves.append(rec)
    train_time = time.time() - t0

    test, dt, da = pv.index("test", column), pdoc.index("test"), pdoc.index("all")
    shared = np.unique(pdoc.labels)
    preds = {"pv_test": predict(model, pv, test), "pd_all": predict(model, pdoc, da)}
    metrics = {"pv_test": scores(preds["pv_test"], pv.labels[test])}
    is_test = np.isin(da, dt)
    metrics["pd_test"] = scores(preds["pd_all"][is_test], pdoc.labels[dt])
    metrics["pd_test_27way"] = scores(preds["pd_all"][is_test], pdoc.labels[dt], shared)
    if cfg["train_on"] == "plantvillage":  # PlantDoc-train is unseen, so all of it is a fair test
        metrics["pd_all"] = scores(preds["pd_all"], pdoc.labels)
        metrics["pd_all_27way"] = scores(preds["pd_all"], pdoc.labels, shared)
        for view in ("leaf", "background"):
            preds[f"pv_test_{view}"] = predict(model, pv, test, view)
            metrics[f"pv_test_{view}"] = scores(preds[f"pv_test_{view}"], pv.labels[test])
    for d in (CKPT, RUNS, PREDS):
        d.mkdir(parents=True, exist_ok=True)
    if cfg["save"]:
        torch.save(model.state_dict(), CKPT / f"{name}.pt")
    np.savez_compressed(PREDS / f"{name}.npz", **{k: v.astype(np.float16) for k, v in preds.items()})
    n_params = sum(p.numel() for p in model.parameters())
    (RUNS / f"{name}.json").write_text(json.dumps(
        {"name": name, "config": cfg, "n_train": len(idx), "params": n_params,
         "train_seconds": round(train_time), "curves": curves, "metrics": metrics}, indent=1))
    print(f"{name:<26} {train_time / 60:5.1f} min  PV {metrics['pv_test']['acc']:.4f}  "
          f"PlantDoc-test {metrics['pd_test']['acc']:.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    runs = expand(ROOT / "configs/experiments.yaml")
    todo = list(runs) if args.all else args.run
    data = {k: Source(k) for k in ("plantvillage", "plantdoc")}
    for name in todo:
        if (RUNS / f"{name}.json").exists() and not args.smoke:
            continue
        try:
            run_one(name, runs[name], data, args.smoke)
        except Exception:
            print(f"FAILED {name}\n{traceback.format_exc()}", flush=True)
        torch.cuda.empty_cache()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
