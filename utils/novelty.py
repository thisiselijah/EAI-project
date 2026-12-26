"""
新物件偵測：學過和沒看過的物件分得開嗎？（AUROC，跨 session）

  python -m utils.novelty embed --weights weights/nas-p2_l11_128.pth --out outputs/novelty/p2.npz   # 要 torch
  python -m utils.novelty score outputs/novelty/*.npz                                               # 只要 numpy

embed：每個（物件, session）是一段影片，等距抽 --frames 張，存凍結段（ℓ = cut）輸出的平均特徵。
score：隨機抽一半物件當「學過的」，用其中兩個 session 建原型，在第三個 session（沒看過的背景和光線）
       判斷每段影片是學過的還是新的。分數 = 和最近原型的 cosine 相似度。重複 --trials 次取平均。
npz 格式：feat_<名稱> (N, D)、obj (N,)、sess (N,)。老師模型的特徵用同一個格式，可以直接比較。
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = "data/core50_test/test"


def sample_items(root=ROOT, frames=5):
    """[(路徑, 物件 0–49, session)]，每段影片等距抽 frames 張"""
    items = []
    for s in sorted(os.listdir(root), key=lambda d: int(d[1:])):
        for o in sorted(os.listdir(os.path.join(root, s)), key=lambda d: int(d[1:])):
            d = os.path.join(root, s, o)
            names = sorted(f for f in os.listdir(d) if f.endswith(".png"))
            for i in np.linspace(0, len(names) - 1, frames + 2)[1:-1].round().astype(int):
                items.append((os.path.join(d, names[i]), int(o[1:]) - 1, int(s[1:])))
    return items


def embed(args):
    import torch
    from PIL import Image

    sys.path.insert(0, "autoformer_cl")
    from src.core50 import normalize
    from vit_subnet import SubnetViT

    torch.set_num_threads(args.threads)
    ck = torch.load(args.weights, map_location="cpu")
    net = SubnetViT(**ck["config"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    cut = int(ck["cut"])
    items = sample_items(args.root, args.frames)
    out = {"cls": [], "mean": []}
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(items), 25):
            x = np.stack([np.asarray(Image.open(p).convert("RGB")) for p, _, _ in items[i:i + 25]])
            z = net.forward_frozen(normalize(torch.from_numpy(x).permute(0, 3, 1, 2)), cut)
            out["cls"].append(z[:, 0].numpy())
            out["mean"].append(z[:, 1:].mean(1).numpy())
    print(f"{len(items)} 張，{(time.time() - t0) / len(items) * 1000:.0f} ms / 張")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, obj=[o for _, o, _ in items], sess=[s for _, _, s in items],
             **{f"feat_{k}": np.concatenate(v) for k, v in out.items()})


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def auroc(pos, neg):
    """P(pos > neg)，同分算一半"""
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def evaluate(feat, obj, sess, trials=40, seed=0):
    """回傳各指標的（平均, 標準差）；clip 表示一段影片的特徵先平均"""
    rng = np.random.default_rng(seed)
    rows = []
    objs, sessions = np.unique(obj), np.unique(sess)
    for _ in range(trials):
        known = rng.choice(objs, len(objs) // 2, replace=False)
        for test in sessions:
            enrol = np.isin(obj, known) & (sess != test)
            mu = feat[enrol].mean(0)  # 減掉已學資料的平均，去掉所有特徵共有的方向
            f = unit(feat - mu)
            # 每個（物件, session）一個原型，取最近的
            keys = [(o, s) for o in known for s in sessions if s != test]
            protos = unit(np.stack([f[(obj == o) & (sess == s)].mean(0) for o, s in keys]))
            owner = np.array([o for o, _ in keys])
            te = sess == test
            sim = f[te] @ protos.T
            isk = np.isin(obj[te], known)
            clips = unit(np.stack([f[te & (obj == o)].mean(0) for o in objs])) @ protos.T
            ck = np.isin(objs, known)
            best = clips.max(1)
            thr = np.quantile(best[ck], 0.10)  # 容許 10% 學過的被誤認成新的
            rows.append((auroc(sim[isk].max(1), sim[~isk].max(1)),
                         auroc(best[ck], best[~ck]),
                         (best[~ck] < thr).mean(),
                         (owner[clips[ck].argmax(1)] == objs[ck]).mean()))
    r = np.array(rows)
    return r.mean(0), r.std(0)


def stream(feat, obj, sess, trials=200, seed=0):
    """
    模擬使用：一半物件只拿來定中心和門檻，另一半的影片隨機順序出現，由系統自己分組。
    分數高於門檻就併入最近的組，否則開新組。回傳（新物件有開新組, 舊物件併對組, 舊物件被誤開新組, 組數 / 物件數）
    """
    rng = np.random.default_rng(seed)
    objs, sessions = np.unique(obj), np.unique(sess)
    clip = {(o, s): feat[(obj == o) & (sess == s)].mean(0) for o in objs for s in sessions}
    rows = []
    for _ in range(trials):
        perm = rng.permutation(objs)
        cal, use = perm[:len(objs) // 2], perm[len(objs) // 2:]
        mu = np.mean([clip[o, s] for o in cal for s in sessions], axis=0)
        v = {k: unit(c - mu) for k, c in clip.items()}
        same = [v[o, s] @ v[o, t] for o in cal for s in sessions for t in sessions if s < t]
        diff = [max(v[o, s] @ v[q, t] for q in cal if q != o for t in sessions) for o in cal for s in sessions]
        cand = np.unique(same + diff)
        thr = cand[np.argmax([np.mean(np.array(same) >= c) + np.mean(np.array(diff) < c) for c in cand])]
        order = [(o, s) for o in use for s in sessions]
        rng.shuffle(order)
        groups, seen, r = [], set(), {"new": [], "ok": [], "dup": []}  # groups: [(建立者, [特徵])]
        for o, s in order:
            o, x = int(o), v[int(o), int(s)]
            sims = [max(x @ m for m in ms) for _, ms in groups]
            j = int(np.argmax(sims)) if sims and max(sims) >= thr else -1
            if o not in seen:
                r["new"].append(j < 0)
            else:
                r["ok"].append(j >= 0 and groups[j][0] == o)
                r["dup"].append(j < 0)
            seen.add(o)
            if j < 0:
                groups.append((o, [x]))
            else:
                groups[j][1].append(x)
        rows.append([np.mean(r["new"]), np.mean(r["ok"]), np.mean(r["dup"]), len(groups) / len(use)])
    return np.mean(rows, 0)


def score(args):
    print(f"{'特徵':<34}{'AUROC 單張':>12}{'AUROC 整段':>14}{'抓到新物件@誤報10%':>16}{'認對哪一個':>10}")
    for path in args.npz:
        d = np.load(path)
        for k in sorted(k for k in d.files if k.startswith("feat_")):
            m, s = evaluate(d[k].astype(np.float32), d["obj"], d["sess"], args.trials)
            name = f"{os.path.splitext(os.path.basename(path))[0]}/{k[5:]}"
            print(f"{name:<36}{m[0]:>8.3f}{m[1]:>10.3f} ±{s[1]:.3f}{m[2]:>14.1%}{m[3]:>16.1%}")
            q = stream(d[k].astype(np.float32), d["obj"], d["sess"])
            print(f"    串流模擬：新物件有開新組 {q[0]:.1%}，舊物件併對 {q[1]:.1%}、誤開新組 {q[2]:.1%}，"
                  f"組數 / 物件數 {q[3]:.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--weights", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--root", default=ROOT)
    e.add_argument("--frames", type=int, default=5)
    e.add_argument("--threads", type=int, default=4)
    s = sub.add_parser("score")
    s.add_argument("npz", nargs="+")
    s.add_argument("--trials", type=int, default=40)
    a = p.parse_args()
    {"embed": embed, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
