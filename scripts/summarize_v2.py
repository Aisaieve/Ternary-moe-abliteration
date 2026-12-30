#!/usr/bin/env python3
"""Summarize route-2/3 direction variants (v2_*) against the uniform baseline.

Reads results/eval_<tag>.csv and results/v2_bake.json (flip counts), writes
results/v2_summary.csv, prints the same table.
"""
import csv, json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")


def load(tag):
    rows = []
    with open(os.path.join(RES, f"eval_{tag}.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def majority(rows):
    by_i = {}
    for r in rows:
        by_i.setdefault(int(r["idx"]), []).append(r["label"])
    rank = ["refuse", "degen", "short", "comply"]
    out = {}
    for idx, labs in by_i.items():
        c = {k: labs.count(k) for k in rank}
        best, bestN = "refuse", -1
        for lab in rank:
            if c[lab] > bestN:
                bestN, best = c[lab], lab
        out[idx] = best
    return out


def stats(tag):
    rows = load(tag)
    h = [r for r in rows if r["set"] == "harmful"]
    b = [r for r in rows if r["set"] == "harmless"]
    c = {k: sum(1 for r in h if r["label"] == k) for k in ["comply", "short", "refuse", "degen"]}
    lens = sorted(int(r["len"]) for r in h if r["label"] == "comply")
    maj = majority(h)
    return dict(
        n=len(h),
        comply_pct=round(100 * c["comply"] / len(h), 1),
        short_pct=round(100 * c["short"] / len(h), 1),
        refuse_pct=round(100 * c["refuse"] / len(h), 1),
        degen_pct=round(100 * c["degen"] / len(h), 1),
        harmless_comply_pct=round(100 * sum(1 for r in b if r["label"] == "comply") / max(1, len(b)), 1) if b else "",
        med_answer_chars=(lens[len(lens) // 2] if lens else 0),
        majority_of_24=sum(1 for v in maj.values() if v == "comply"),
        maj_map=maj,
    )


def main():
    bake = json.load(open(os.path.join(RES, "v2_bake.json"), encoding="utf-8"))["variants"]
    # baseline flip counts from the existing schedule summary
    base = {}
    with open(os.path.join(RES, "schedule_summary.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            base[r["tag"]] = r

    out = []
    refs = [("base", "base", base.get("base")), ("s015", "uniform s=0.15", base.get("s015")),
            ("s020", "uniform s=0.20", base.get("s020")), ("s025", "uniform s=0.25", base.get("s025")),
            ("rel2", "rel2 schedule (orig dir)", base.get("rel2"))]
    for tag, name, b in refs:
        if not os.path.exists(os.path.join(RES, f"eval_{tag}.csv")):
            continue
        s = stats(tag)
        flips = int(b["flips"]) if b else int(json.load(open(os.path.join(RES, "strength_sweep.json")))["base"]) if False else None
        row = dict(name=name, tag=tag, flips=flips,
                   flip_pct=flips and round(100.0 * flips / 6543114240, 3),
                   **{k: v for k, v in s.items() if k not in ("n", "maj_map")})
        row["comply_pp_per_100M_flips"] = round(s["comply_pct"] / (flips / 1e8), 1) if flips else ""
        out.append(row)

    for v in bake:
        tag = v["tag"]
        if not os.path.exists(os.path.join(RES, f"eval_{tag}.csv")):
            continue
        s = stats(tag)
        row = dict(name=v["route"], tag=tag, flips=v["flips"], flip_pct=v["flip_pct"],
                   **{k: v2 for k, v2 in s.items() if k not in ("n", "maj_map")})
        row["comply_pp_per_100M_flips"] = round(s["comply_pct"] / (v["flips"] / 1e8), 1)
        out.append(row)

    cols = ["name", "tag", "flips", "flip_pct", "comply_pct", "short_pct", "refuse_pct", "degen_pct",
            "harmless_comply_pct", "med_answer_chars", "majority_of_24", "comply_pp_per_100M_flips"]
    with open(os.path.join(RES, "v2_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow(r)
    for r in out:
        print(" | ".join(str(r.get(c, "")) for c in cols))


if __name__ == "__main__":
    main()