"""Isolate the cause of (a,b) non-recovery: paraphrase mismatch vs encoding degeneracy.

Run two modes:
  - paraphrase: queries are the paraphrased query text (as before)
  - self: queries are the STORY context, transformed and noised
If self-mode recovers (a,b), then paraphrase position-mismatch is the cause.
If self-mode also fails, the encoding itself is degenerate under affine search.
"""
import numpy as np, re, pandas as pd, math
from sklearn.preprocessing import normalize

N = 257; DIM = 128; K_SPARSE = 8; TRIALS = 10
pos = np.arange(N)
KERNEL = [(0, 1.0), (-1, .75), (1, .75), (-2, .4), (2, .4), (-3, .15), (3, .15)]

stories = {
"quest": ("map tower roads winds birds brother lantern marsh bread knife whistle village reeds heron spiral mud staircase",""),
"betrayal": ("council Rowan ledgers famine ration grain carts river granary rain chapel seals contracts coins guard",""),
"rescue": ("storm mountain pass caravan Lena bell observatory father bridge mule trail rope ladder astronomers apprentice telescope lightning cliff ice",""),
"rivalry": ("autumn glassmakers clockmakers harbor festival Tovin losing cousin Sera glass animals judges device sing tide gears moonrise birds wind workshops",""),
"mystery": ("library book Friday page rewritten Jun archivist students mice pipes handwriting pages event sunrise window ring fire stacks questions footnotes warnings",""),
"heist": ("museum emperor mask alarms cameras Niko crew label cipher train vault dancer locksmith gardener opera singer gala champagne ambassador slip",""),
}
queries = {
"quest":"morning copper chart bell tower springs gusts bird names missing brother pale lantern wetlands bread blade silver whistle village reeds heron spiral mud steps",
"betrayal":"Rowan quiet accounts shortage ration council Elian grain wagons river district rain chapel forged seals sales papers Rowan coins soldiers",
"rescue":"blizzard observatory pass caravan lamps Lena alarm bell father bridge broken animal route rope ladder apprentice telescope lightning cliff path ice",
"rivalry":"fall quay glassmakers clockmakers harbor fair Tovin cousin Sera glass creatures judges machine sang tide moon gears wind birds shops",
"mystery":"Friday rare book library page changed Jun archivist students pipes writing predicted dawn cracked pane ring smoke shelves questions footnotes warnings",
"heist":"gala emperor crimson mask alarms cameras Niko team plaque relic inscription vanished train vault dancer locksmith gardener opera singer words champagne ambassador fall"
}
syn = {"chart":"map","copper":"brass","pale":"blue","wetlands":"marsh","blade":"knife","springs":"wells","gusts":"winds",
"wagons":"carts","shortage":"famine","sales":"contracts","soldiers":"guard","forged":"seals",
"blizzard":"storm","alarm":"bell","route":"trail","animal":"mule","crimson":"red","plaque":"label","inscription":"cipher","vanished":"lost",
"fair":"festival","fall":"autumn","sang":"sing","creatures":"animals","shops":"workshops","changed":"rewritten","dawn":"sunrise","pane":"window","smoke":"fire"}

def tok(t): return [syn.get(w, w) for w in re.findall(r"[a-z]+", t.lower())]
_c = {}
def tv(w):
    if w in _c: return _c[w]
    r = np.random.default_rng(abs(hash(w)) % (2**31))
    v = np.zeros(DIM, np.float32)
    idx = r.choice(DIM, K_SPARSE, replace=False)
    v[idx] = r.choice([-1.0, 1.0], K_SPARSE).astype(np.float32)
    _c[w] = v / math.sqrt(K_SPARSE); return _c[w]

def make_block(text):
    words = tok(text); chunks = [words[i:i+5] for i in range(0, len(words), 5)]
    B = np.zeros((N, DIM), np.float32)
    for j, ch in enumerate(chunks):
        c = round(j*(N-1)/max(1, len(chunks)-1))
        v = sum((tv(w) for w in ch), np.zeros(DIM, np.float32))
        n = np.linalg.norm(v); v = v/n if n > 0 else v
        for off, wt in KERNEL: B[(c+off) % N] += wt*v
    return normalize(B).astype(np.float32)

def transform(B, a, b):
    out = np.empty_like(B); out[(a*pos+b) % N] = B; return out

ctx_blocks = {k: make_block(v[0]) for k, v in stories.items()}
para_blocks = {k: make_block(v) for k, v in queries.items()}
labels = list(stories.keys())
M = len(labels)

# precompute FFT table for full bank
fft_table = np.zeros((M, N-1, N//2+1, DIM), dtype=np.complex64)
for mi, k in enumerate(labels):
    C = ctx_blocks[k]
    for ai, a in enumerate(range(1, N)):
        fft_table[mi, ai] = np.fft.rfft(C[(a*pos) % N], axis=0).astype(np.complex64)

def search(q):
    Q = np.fft.rfft(q, axis=0).astype(np.complex64)
    prod = np.conj(Q)[None, None, :, :] * fft_table
    corr = np.fft.irfft(prod, n=N, axis=2).sum(axis=3)
    scores = 1 - corr / N  # (M, N-1, N)
    flat = scores.reshape(-1)
    order_idx = np.argsort(flat)
    best = order_idx[0]
    mi_b, a_b, b_b = np.unravel_index(best, scores.shape)
    second_score = None
    for fi in order_idx[1:]:
        mi2, _, _ = np.unravel_index(fi, scores.shape)
        if mi2 != mi_b: second_score = float(flat[fi]); break
    return mi_b, a_b + 1, int(b_b), float(flat[best]), second_score

rng = np.random.default_rng(11)
rows = []
for mode in ["paraphrase", "self"]:
    for lab in labels:
        for t in range(TRIALS):
            true_a = int(rng.integers(1, N))
            true_b = int(rng.integers(N))
            base = para_blocks[lab] if mode == "paraphrase" else ctx_blocks[lab]
            q = transform(base, true_a, true_b)
            mask = rng.random(N) < 0.04
            q = q.copy(); q[mask] = rng.normal(size=(mask.sum(), DIM))
            q = normalize(q).astype(np.float32)
            mi, ea, eb, bs, ss = search(q)
            db = min(abs(eb - true_b), N - abs(eb - true_b))
            rows.append(dict(
                mode=mode, query=lab, trial=t,
                correct=(labels[mi] == lab),
                a_correct=(ea == true_a),
                b_correct=(eb == true_b),
                ab_correct=(ea == true_a and eb == true_b),
                b_dist=db,
                margin=ss - bs,
                best=bs,
            ))

df = pd.DataFrame(rows)
print("\n== paraphrase vs self-query (full bank, 60 trials each) ==")
agg = df.groupby("mode").agg(
    acc=("correct", "mean"),
    margin=("margin", "mean"),
    best=("best", "mean"),
    a_recov=("a_correct", "mean"),
    b_recov=("b_correct", "mean"),
    ab_recov=("ab_correct", "mean"),
    b_dist_median=("b_dist", "median"),
).round(4)
print(agg.to_string())

print("\n== b_dist quantiles per mode ==")
for m in ["paraphrase", "self"]:
    d = df[df["mode"] == m].b_dist
    print(f"  {m:11s} q25={d.quantile(.25):.1f}  median={d.median():.1f}  q75={d.quantile(.75):.1f}  exact={int((d==0).sum())}/60")