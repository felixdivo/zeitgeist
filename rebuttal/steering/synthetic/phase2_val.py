"""Adaptive VAL-only phase2: [256,512,1024] for every direction in triggered fit groups."""

import argparse
import hashlib
import json
import traceback
from datetime import UTC, datetime

import h5py
import numpy as np
import torch

from rebuttal.steering.paths import RUN_ROOT
from rebuttal.steering.synthetic import val_search as phase1
from zeitgeist.features.steering_benchmark import METRICS, _capture_batches, _setup, score_forecasts, sha256_file
from zeitgeist.features.steering_controls import edit_hidden
from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS

R = RUN_ROOT
L = R / "runs/synthetic_alpha_search_20261113"
OLD = R / "runs/controls/full/chronos2"
EXTRA = [256.0, 512.0, 1024.0]
CAP = 45000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--family", type=int, required=True)
    ap.add_argument("--arm", choices=("independent", "reversal"), required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()
    assert a.seed in (260928, 20261106, 20261107) and a.family in range(4)
    name = f"seed{a.seed}-family{a.family}-{a.arm}"
    dest = L / "phase2_val_v1" / name
    dest.mkdir(parents=True, exist_ok=False)
    ledger = {
        "status": "started",
        "attempted_contexts": 0,
        "completed_contexts": 0,
        "edited_hook_calls": 0,
        "edited_hook_rows": 0,
        "invalid_candidates": [],
        "exception": None,
    }

    def flush():
        (dest / "ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")

    def count(n):
        ledger["attempted_contexts"] += n
        flush()
        if ledger["attempted_contexts"] > CAP:
            raise RuntimeError("phase2 hard context cap")

    def edit_batch(x, vec, gain):
        calls = [0]
        stats = []
        ns = setup.adapter.n_special_for(128)

        def hook(m, inputs, output):
            calls[0] += 1
            h = setup.adapter.hidden_from_output(output)
            ledger["edited_hook_calls"] += 1
            ledger["edited_hook_rows"] += len(h)
            flush()
            end = h.shape[1] - ns
            if calls[0] != 1 or len(h) != len(x) or end != 32:
                raise RuntimeError("phase2 hook layout")
            before = h.detach().clone()
            edited = edit_hidden(h, torch.as_tensor(vec), n_special=ns, width=1, alpha=gain)
            delta = (edited - before).float()
            norm = delta[:, end - 1, :].norm(dim=1).detach().cpu().numpy()
            other = delta.clone()
            other[:, end - 1, :] = 0
            expected = abs(gain) * float(np.linalg.norm(vec.astype(np.float64)))
            preserved = bool(torch.count_nonzero(other).item() == 0 and torch.equal(h, before))
            stats.append(norm)
            if not preserved or not np.all(np.abs(norm - expected) <= 1e-5 + 2e-5 * expected):
                np.savez_compressed(
                    dest / f"hook_failure_{ledger['attempted_contexts']}.npz",
                    before=before.cpu().numpy(),
                    after=edited.cpu().numpy(),
                    actual=norm,
                    expected=expected,
                )
                raise RuntimeError("phase2 norm/preservation")
            return setup.adapter.with_hidden(output, edited)

        h = setup.adapter.layer_module(setup.activation_key).register_forward_hook(hook)
        try:
            count(len(x))
            with torch.no_grad():
                q, _ = setup.adapter.predict_quantiles(
                    torch.as_tensor(x, dtype=torch.float32), 128, DEFAULT_QUANTILE_LEVELS
                )
        finally:
            h.remove()
        q = q.detach().cpu().numpy()
        ledger["completed_contexts"] += len(x)
        flush()
        if calls[0] != 1 or q.shape != (len(x), 128, len(DEFAULT_QUANTILE_LEVELS)):
            np.save(dest / f"shape_failure_{ledger['attempted_contexts']}.npy", q)
            raise RuntimeError("phase2 output layout")
        return q, stats[0]

    try:
        audit = L / "independent_val_audit_v1" / f"{name}.json"
        assert json.loads(audit.read_text())["status"] == "PASS"
        phase1_path = L / "val_v1" / name / "validation.h5"
        oldfile = OLD / f"{name}.h5"
        cachefile = OLD / f"cache-seed{a.seed}.h5"
        setup = _setup(R / "checkpoints/chronos2", "cuda:0")
        with (
            h5py.File(phase1_path, "r") as prior,
            h5py.File(oldfile, "r") as original,
            h5py.File(cachefile, "r") as cache,
            h5py.File(dest / "validation.h5", "x") as out,
        ):
            if (
                original.attrs["cache_sha256"] != sha256_file(cachefile)
                or prior.attrs["source_cache_sha256"] != original.attrs["cache_sha256"]
            ):
                raise RuntimeError("phase2 cache mismatch")
            out.attrs.update(
                {
                    "phase1_sha256": sha256_file(phase1_path),
                    "phase1_audit_sha256": sha256_file(audit),
                    "cache_sha256": sha256_file(cachefile),
                    "seed": a.seed,
                    "family": a.family,
                    "arm": a.arm,
                    "metrics_json": json.dumps(METRICS),
                    "started_utc": datetime.now(UTC).isoformat(),
                }
            )
            cache["rule_labels"][:]
            for key in prior:
                pg = prior[key]
                og = original[key]
                ids = pg["pair_ids"][:]
                orient = pg["orientation"][:]
                names = json.loads(pg.attrs["direction_names_json"])
                units = pg["direction_units"][:]
                scale = float(pg.attrs["reference_scale"])
                previous = json.loads(pg.attrs["selection_json"])
                oldscores = pg["final_scores"][:]
                oldvalid = pg["final_valid"][:]
                oldgains = pg["gains"][:].tolist()
                expectedsha = hashlib.sha256(pg.attrs["selection_json"].encode()).hexdigest()
                if (
                    expectedsha != pg.attrs["selection_sha256"]
                    or not np.array_equal(ids, og["validation/pair_ids"][:])
                    or not np.array_equal(orient, og["validation/orientation"][:])
                    or not np.array_equal(units, og["direction_units"][:])
                    or scale != float(og.attrs["reference_scale"])
                ):
                    raise RuntimeError("phase1 policy/source parity")
                trigger = any(v["gain"] == 128.0 for k, v in previous.items() if not k.startswith("fixed_rank/"))
                g = out.create_group(key)
                g.attrs.update(
                    {
                        "triggered": trigger,
                        "phase1_selection_json": pg.attrs["selection_json"],
                        "old_selection_json": pg.attrs["old_selection_json"],
                        "reference_scale": scale,
                        "direction_names_json": json.dumps(names),
                    }
                )
                g.create_dataset("pair_ids", data=ids)
                g.create_dataset("orientation", data=orient)
                g.create_dataset("direction_units", data=units)
                g.create_dataset("gains", data=oldgains + EXTRA)
                n = len(ids)
                scores = np.full((52, len(oldgains) + len(EXTRA), n, len(METRICS)), np.nan, dtype=np.float32)
                scores[:, : len(oldgains)] = oldscores
                valid = np.zeros((52, len(oldgains) + len(EXTRA)), dtype=bool)
                valid[:, : len(oldgains)] = oldvalid
                sd = g.create_dataset(
                    "scores_incremental", data=scores, compression="gzip", chunks=(1, 1, min(n, 128), len(METRICS))
                )
                vd = g.create_dataset("valid_incremental", data=valid)
                if trigger:
                    contexts = phase1.readrows(cache["context_control"], ids)
                    treated = phase1.readrows(cache["context_treated"], ids)
                    effect = phase1.readrows(cache["oracle_effect"], ids)
                    future = phase1.readrows(cache["oracle_future_treated"], ids)
                    count(n)
                    clean, _ = _capture_batches(setup, contexts, a.batch_size)
                    ledger["completed_contexts"] += n
                    flush()
                    count(n)
                    counter, _ = _capture_batches(setup, treated, a.batch_size)
                    ledger["completed_contexts"] += n
                    flush()
                    np.savez_compressed(dest / f"{key}_baseline.npz", clean=clean, counterfactual=counter)
                    median = clean[:, :, DEFAULT_QUANTILE_LEVELS.index(0.5)]
                    base = score_forecasts(clean, median, effect, future)
                    counter_scores = score_forecasts(counter, median, effect, future)
                    if not np.allclose(base, pg["baseline_scores"][:], rtol=1e-5, atol=1e-7) or not np.allclose(
                        counter_scores, pg["counterfactual_scores"][:], rtol=1e-5, atol=1e-7
                    ):
                        raise RuntimeError("phase2 baseline parity")
                    qd = g.create_dataset(
                        "new_gain_quantiles",
                        shape=(52, 3, n, 128, len(DEFAULT_QUANTILE_LEVELS)),
                        dtype="f4",
                        chunks=(1, 1, min(64, n), 128, len(DEFAULT_QUANTILE_LEVELS)),
                        compression="gzip",
                        compression_opts=1,
                        fillvalue=np.nan,
                    )
                    parity = g.create_group("old_gain1_parity")
                    qp = parity.create_dataset(
                        "q",
                        shape=(4, n, 128, len(DEFAULT_QUANTILE_LEVELS)),
                        dtype="f4",
                        chunks=(1, min(64, n), 128, len(DEFAULT_QUANTILE_LEVELS)),
                        compression="gzip",
                        compression_opts=1,
                    )
                    for z, name0 in enumerate(("sae_k1", "pca_variance_k1", "raw", "random_decoder_k1_r0")):
                        i = names.index(name0)
                        j = oldgains.index(1.0)
                        buf = np.full((n, len(METRICS)), np.nan, dtype=np.float32)
                        vec = units[i] * scale
                        for sign in np.unique(orient):
                            sel = np.flatnonzero(orient == sign)
                            for start in range(0, len(sel), a.batch_size):
                                x = sel[start : start + a.batch_size]
                                q, norm = edit_batch(contexts[x], vec, float(sign))
                                qp[z, x] = q
                                out.flush()
                                if not np.isfinite(q).all():
                                    raise RuntimeError("phase2 nonfinite parity")
                                buf[x] = score_forecasts(
                                    q, median[x], effect[x], future[x], np.stack((norm, norm), axis=1)
                                )
                        parity.create_dataset(name0, data=buf, compression="gzip")
                        out.flush()
                        if not np.allclose(buf, oldscores[i, j], rtol=1e-5, atol=1e-7):
                            raise RuntimeError("phase2 edited parity " + name0)
                    g.attrs["reuse_parity"] = "PASS"
                    out.flush()
                    for i, name0 in enumerate(names):
                        vec = units[i] * scale
                        for j, gain in enumerate(EXTRA):
                            k = len(oldgains) + j
                            buf = np.full((n, len(METRICS)), np.nan, dtype=np.float32)
                            bad = False
                            for sign in np.unique(orient):
                                sel = np.flatnonzero(orient == sign)
                                for start in range(0, len(sel), a.batch_size):
                                    x = sel[start : start + a.batch_size]
                                    q, norm = edit_batch(contexts[x], vec, gain * int(sign))
                                    qd[i, j, x] = q
                                    out.flush()
                                    if not np.isfinite(q).all():
                                        ledger["invalid_candidates"].append(
                                            {
                                                "group": key,
                                                "direction": name0,
                                                "gain": gain,
                                                "pair_ids": ids[x].tolist(),
                                                "reason": "nonfinite_q",
                                            }
                                        )
                                        flush()
                                        bad = True
                                        break
                                    try:
                                        buf[x] = score_forecasts(
                                            q, median[x], effect[x], future[x], np.stack((norm, norm), axis=1)
                                        )
                                        sd[i, k, x] = buf[x]
                                        out.flush()
                                    except ValueError:
                                        ledger["invalid_candidates"].append(
                                            {
                                                "group": key,
                                                "direction": name0,
                                                "gain": gain,
                                                "pair_ids": ids[x].tolist(),
                                                "reason": "nonfinite_metric",
                                            }
                                        )
                                        flush()
                                        bad = True
                                        break
                                if bad:
                                    break
                            if not bad:
                                scores[i, k] = buf
                                valid[i, k] = True
                            else:
                                scores[i, k] = np.nan
                                valid[i, k] = False
                            sd[i, k] = scores[i, k]
                            vd[i, k] = valid[i, k]
                            out.flush()
                selected = phase1.policy(names, oldgains + EXTRA, scores, valid)
                text = json.dumps(selected, sort_keys=True)
                g.attrs["selection_json"] = text
                g.attrs["selection_sha256"] = hashlib.sha256(text.encode()).hexdigest()
                g.attrs["selection_frozen_utc"] = datetime.now(UTC).isoformat()
                g.create_dataset("final_scores", data=scores, compression="gzip")
                g.create_dataset("final_valid", data=valid)
                out.flush()
            out.attrs["completed_utc"] = datetime.now(UTC).isoformat()
            out.flush()
        ledger["status"] = "complete"
    except Exception as e:
        ledger["status"] = "failed"
        ledger["exception"] = repr(e)
        (dest / "traceback.txt").write_text(traceback.format_exc())
        raise
    finally:
        flush()


if __name__ == "__main__":
    main()
