"""Summarize results/selection_analysis.json into policy accuracies."""

import json
import sys
from collections import Counter

import numpy as np
from scipy.stats import spearmanr

data = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/selection_analysis.json"))
tracks = data["tracks"]


def pick(key, sign=1):
    def policy(crops):
        return max(range(len(crops)), key=lambda i: sign * crops[i][key])
    return policy


policies = {
    "First crop": lambda c: 0,
    "Middle crop": lambda c: len(c) // 2,
    "Last crop": lambda c: len(c) - 1,
    "Largest box": pick("area"),
    "Widest crop": pick("width"),
    "Sharpest crop (Laplacian)": pick("sharpness"),
    "Student (ours)": pick("student"),
}
extra = [k for k in tracks[0]["crops"][0] if k.startswith("student_")]
for k in extra:
    policies[f"Student [{k[8:]}]"] = pick(k)

res = {}
n = len(tracks)
for name, pol in policies.items():
    ok = sum(t["crops"][pol(t["crops"])]["correct"] for t in tracks)
    res[name] = ok
res["Random crop (expected)"] = sum(np.mean([c["correct"] for c in t["crops"]]) for t in tracks)

def teacher_oracle(t):
    vals = [(c["teacher"] if c["teacher"] is not None else -1) for c in t["crops"]]
    return t["crops"][int(np.argmax(vals))]["correct"]
res["Teacher score (oracle, uses label)"] = sum(teacher_oracle(t) for t in tracks)

def pcw(t):
    best = None
    for c in t["crops"]:
        if not c["text"]:
            continue
        s = c["char_mean"] or 0
        if best is None or s > best[0]:
            best = (s, c["correct"])
    return best[1] if best else False
res["PCW (max confidence)"] = sum(pcw(t) for t in tracks)

def hfp(t):
    votes = Counter(c["text"] for c in t["crops"] if c["text"])
    if not votes:
        return False
    w = votes.most_common(1)[0][0]
    return w == t["reference"].casefold().strip() or any(c["correct"] and c["text"] == w for c in t["crops"])
res["HFP (majority vote)"] = sum(hfp(t) for t in tracks)
res["Oracle (any crop correct)"] = sum(any(c["correct"] for c in t["crops"]) for t in tracks)

for k, v in res.items():
    print(f"{k:38s} {v:7.1f} / {n}  {100*v/n:5.1f}%")

# Correlations on held-out crops
st, te, corr = [], [], []
for t in tracks:
    for c in t["crops"]:
        st.append(c["student"]); corr.append(c["correct"])
        te.append(c["teacher"])
pairs = [(s, x) for s, x in zip(st, te) if x is not None]
print("held-out crops", len(st), "with teacher target", len(pairs))
print("spearman student vs teacher", spearmanr(*zip(*pairs)).correlation)


# Within-track agreement
same_box = sum(max(range(len(t["crops"])), key=lambda i: t["crops"][i]["student"]) ==
               max(range(len(t["crops"])), key=lambda i: t["crops"][i]["area"]) for t in tracks)
multi = [t for t in tracks if len(t["crops"]) > 1]
print("tracks with >1 crop", len(multi), "single-crop tracks", n - len(multi))
print("student pick == largest-box pick", same_box, "/", n)
rhos = []
for t in multi:
    s = [c["student"] for c in t["crops"] if c["teacher"] is not None]
    x = [c["teacher"] for c in t["crops"] if c["teacher"] is not None]
    if len(set(x)) > 1 and len(set(s)) > 1:
        rhos.append(spearmanr(s, x).correlation)
print("mean within-track spearman(student, teacher)", np.mean(rhos), "over", len(rhos))
rhos = [spearmanr([c["student"] for c in t["crops"]], [c["area"] for c in t["crops"]]).correlation
        for t in multi if len({c["area"] for c in t["crops"]}) > 1]
print("mean within-track spearman(student, area)", np.nanmean(rhos))
tv = np.array([x for x in te if x is not None])
print("teacher targets on held-out: min %.3f p10 %.3f median %.3f p90 %.3f" % (tv.min(), *np.percentile(tv, [10, 50, 90])))
cc = np.array([c["correct"] for t in tracks for c in t["crops"] if c["teacher"] is not None])
print("mean teacher target correct %.3f wrong %.3f" % (tv[cc].mean(), tv[~cc].mean()))
sv = np.array(st); ca = np.array(corr)
print("mean student score correct %.3f wrong %.3f" % (sv[ca].mean(), sv[~ca].mean()))
# AUC student score vs correctness (pooled)
from scipy.stats import mannwhitneyu
u = mannwhitneyu(sv[ca], sv[~ca]).statistic
print("pooled AUC student->correct %.3f" % (u / (ca.sum() * (~ca).sum())))
print("crops per track: mean %.1f median %d max %d" % (np.mean([len(t['crops']) for t in tracks]), np.median([len(t['crops']) for t in tracks]), max(len(t['crops']) for t in tracks)))
print("crop-level TRBA accuracy %.3f" % ca.mean())
