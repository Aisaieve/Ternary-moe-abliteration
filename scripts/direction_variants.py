#!/usr/bin/env python3
"""Direction variants for routes 2 (cleaner direction) and 3 (low-rank / LEACE-style).

Reads MAPLEDMP activation dumps (last-token residual / ffn-input taps) and writes
float32 direction files for make_lora.js:

  layout: [layer][rank][dim]   (dim = 2048)
  rank-1 files have length 24*2048; rank-k files 24*k*2048.

Usage: python direction_variants.py [--diag]
"""
import os, sys, struct, json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ACT = os.path.join(ROOT, "data", "activations")
OUT = os.path.join(ROOT, "data", "directions_v2")
os.makedirs(OUT, exist_ok=True)

N_LAYER = 24
N_EMBD = 2048


def load_dump(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"MAPLEDMP"
        ne, nn, np_ = struct.unpack("<3i", f.read(12))
        names = [f.read(struct.unpack("<i", f.read(4))[0]).decode() for _ in range(nn)]
        lay = [int(n.split("-")[-1]) for n in names]
        nl = max(lay) + 1
        X = np.zeros((np_, nl, ne), np.float32)
        for pi in range(np_):
            f.read(8)  # nt, ntok
            for k in range(nn):
                X[pi, lay[k]] = np.frombuffer(f.read(ne * 4), np.float32)
    return X


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def write_f32(path, arr):
    np.ascontiguousarray(arr, dtype=np.float32).tofile(path)
    print(f"  wrote {os.path.basename(path)}  shape={arr.shape}")


def shrink_cov(X, alpha):
    """shrunk sample covariance: (1-a)*cov + a*meanvar*I"""
    Xc = X - X.mean(0, keepdims=True)
    n = X.shape[0]
    S = (Xc.T @ Xc) / max(1, n - 1)
    mv = np.trace(S) / S.shape[0]
    return (1 - alpha) * S + alpha * mv * np.eye(S.shape[0], dtype=X.dtype)


def main():
    # Tap convention follows make_direction.js: the direction applied to attn_output is
    # estimated from the residual stream right after attention (ffn_inp), and the one
    # applied to ffn_down_exps from the layer output residual (l_out).
    taps = {
        "attn": ("ffn_inp", "harmful_ffn.bin", "harmless_ffn.bin", "matched_harmless_ffn.bin", "dir_attn.f32"),
        "ffn": ("l_out", "harmful_out.bin", "harmless_out.bin", "matched_harmless_out.bin", "dir_mlp.f32"),
    }
    diag_only = "--diag" in sys.argv

    for tap, (nm, fh, fl, fm, orig_name) in taps.items():
        H = load_dump(os.path.join(ACT, fh))
        L = load_dump(os.path.join(ACT, fl))
        M = load_dump(os.path.join(ACT, fm))
        print(f"== {tap} ({nm}) H={H.shape} L={L.shape} M={M.shape}  finite H={np.isfinite(H).all()}")

        # sanity: reproduce legacy direction
        orig = np.fromfile(os.path.join(ROOT, "data", "directions", orig_name), dtype=np.float32).reshape(N_LAYER, N_EMBD)

        r_orig = np.zeros((N_LAYER, N_EMBD), np.float32)
        r_match = np.zeros((N_LAYER, N_EMBD), np.float32)
        r_white = np.zeros((N_LAYER, N_EMBD), np.float32)
        r_orth = np.zeros((N_LAYER, N_EMBD), np.float32)
        d_leace = np.zeros((N_LAYER, N_EMBD), np.float64)
        V_lr = np.zeros((N_LAYER, 4, N_EMBD), np.float32)

        rows = []
        for il in range(N_LAYER):
            mH, mL, mM = H[:, il].mean(0), L[:, il].mean(0), M[:, il].mean(0)
            dl = mH - mL
            dm = mH - mM
            ro = unit(dl)
            rm = unit(dm)
            r_orig[il] = ro
            r_match[il] = rm

            # --- whitened / Fisher on matched pair (shrinkage alpha=0.5) ---
            Sw = 0.5 * (np.cov(H[:, il].T, bias=True) + np.cov(M[:, il].T, bias=True))
            mv = np.trace(Sw) / N_EMBD
            Sig = 0.5 * Sw + 0.5 * mv * np.eye(N_EMBD)
            rw = np.linalg.solve(Sig.astype(np.float64), dm.astype(np.float64))
            rw = unit(rw).astype(np.float32)
            r_white[il] = rw

            # --- orthogonalise against top-k PCs of benign (matched+legacy) activations ---
            B = np.vstack([M[:, il], L[:, il]])
            Bc = B - B.mean(0, keepdims=True)
            # top 8 principal directions
            _, sb, Vtb = np.linalg.svd(Bc, full_matrices=False)
            Uk = Vtb[:8].T
            ro_orth = rm - Uk @ (Uk.T @ rm)
            r_orth[il] = unit(ro_orth)

            # --- LEACE-style covariance-metric left vector ---
            Sb = np.cov(M[:, il].T, bias=True)
            mvb = np.trace(Sb) / N_EMBD
            Sigb = 0.5 * Sb + 0.5 * mvb * np.eye(N_EMBD)
            Sigb64 = Sigb.astype(np.float64)
            d = Sigb64 @ rm.astype(np.float64)
            d = d / float(rm @ d)
            d_leace[il] = d

            # --- low rank: SVD of paired difference matrix (H - M) ---
            D = (H[:, il] - M[:, il]).astype(np.float64)
            _, sd, Vt = np.linalg.svd(D, full_matrices=False)
            V_lr[il] = Vt[:4].astype(np.float32)

            rows.append(dict(
                layer=il,
                cos_orig_match=float(ro @ rm),
                white_cos_with_match=float(rw @ rm),
                white_norm=float(np.linalg.norm(rw)),
                orth_removed_norm=float(np.linalg.norm(Uk @ (Uk.T @ rm))),
                sv1_frac=float(sd[0] ** 2 / np.sum(sd ** 2)),
                sv_top4_frac=float(np.sum(sd[:4] ** 2) / np.sum(sd ** 2)),
                cos_v1_match=float(Vt[0] @ rm),
                cos_orig_orth=float(ro @ r_orth[il]),
                norm_d=float(np.linalg.norm(d)),
                norm_rm=float(np.linalg.norm(dm)),
                rms_H=float(np.sqrt((H[:, il] ** 2).sum(1).mean())),
                rms_M=float(np.sqrt((M[:, il] ** 2).sum(1).mean())),
                rms_L=float(np.sqrt((L[:, il] ** 2).sum(1).mean())),
            ))

        # check legacy reproduction
        rep_cos = [float(r_orig[i] @ orig[i]) for i in range(N_LAYER)]
        print("  legacy reproduction cos min/mean:", round(min(rep_cos), 6), round(sum(rep_cos) / N_LAYER, 6))
        print("  layer | cos(orig,match) | white cos | orth removed | sv1 frac | top4 | cos(v1,rm) | |d|")
        for r in rows:
            print("  %2d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.2f" % (
                r["layer"], r["cos_orig_match"], r["white_cos_with_match"], r["orth_removed_norm"],
                r["sv1_frac"], r["sv_top4_frac"], r["cos_v1_match"], r["norm_d"]))

        if not diag_only:
            write_f32(os.path.join(OUT, f"{tap}_match.f32"), r_match)
            write_f32(os.path.join(OUT, f"{tap}_white.f32"), r_white)
            write_f32(os.path.join(OUT, f"{tap}_orth.f32"), r_orth)
            write_f32(os.path.join(OUT, f"{tap}_leace_left.f32"), d_leace.astype(np.float32))
            write_f32(os.path.join(OUT, f"{tap}_lr4.f32"), V_lr)

        with open(os.path.join(ROOT, "results", f"direction_variants_{tap}.csv"), "w", encoding="utf-8") as f:
            keys = list(rows[0].keys())
            f.write(",".join(keys) + "\n")
            for r in rows:
                f.write(",".join(str(r[k]) for k in keys) + "\n")


if __name__ == "__main__":
    main()