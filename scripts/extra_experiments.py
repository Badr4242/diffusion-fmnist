"""Expériences complémentaires : variance due à la graine, latence pour une image, animation du débruitage."""
import os, sys, time
sys.path.insert(0, "src")
import numpy as np, pandas as pd, torch, imageio.v2 as imageio
from diffusion_fm.utils import load_config, load_trained
from diffusion_fm.evaluate import get_classifier, score
from diffusion_fm.metrics import features, diversity

cfg = load_config("configs/base.yaml"); torch.set_num_threads(2)
model, diff = load_trained(cfg)
net, _, (xt, yt) = get_classifier(cfg)
rf = features(net, xt); rdiv = diversity(rf, yt.numpy())
labels = torch.arange(5).repeat_interleave(100)

# 1) variance selon la graine (3 graines) pour deux configurations clés
rows = []
for sampler, steps in [("dpmpp2m", 10), ("ddim", 10), ("ddim", 50)]:
    for seed in [1, 2, 3]:
        x = diff.sample(model, labels, sampler=sampler, n_steps=steps, w=3.0, seed=seed)
        rows.append({"sampler": sampler, "steps": steps, "seed": seed, **score(net, rf, x, labels, rdiv)})
        print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv("results/tables/variance_graines.csv", index=False)
print(df.groupby(["sampler", "steps"])[["fid_fm", "class_acc", "diversity"]].agg(["mean", "std"]).round(3))

# 2) latence pour UNE image (cas de la démo)
lat = []
for sampler, steps in [("dpmpp2m", 10), ("ddim", 20), ("ddim", 50), ("ddpm", 1000)]:
    y = torch.tensor([0]); diff.sample(model, y, sampler=sampler, n_steps=2, w=3.0, seed=0)
    ts = []
    for r in range(3 if steps < 1000 else 1):
        t0 = time.perf_counter(); diff.sample(model, y, sampler=sampler, n_steps=steps, w=3.0, seed=r); ts.append(time.perf_counter() - t0)
    lat.append({"sampler": sampler, "steps": steps, "latence_s_1_image": round(float(np.median(ts)), 3)})
pd.DataFrame(lat).to_csv("results/tables/latence_1_image.csv", index=False); print(pd.DataFrame(lat))

# 3) animation du débruitage pour la démo
_, traj = diff.sample(model, torch.arange(5), sampler="ddim", n_steps=50, w=3.0, seed=11, return_traj=True)
frames = []
for x in traj + [traj[-1]] * 12:
    a = ((x.clamp(-1, 1) + 1) * 127.5).byte()[:, 0].numpy()
    row = np.concatenate([np.pad(np.kron(im, np.ones((5, 5), np.uint8)), 4) for im in a], 1)
    frames.append(row)
os.makedirs("demo", exist_ok=True)
imageio.mimsave("demo/debruitage.gif", frames, duration=0.08, loop=0)
print("GIF ok")
