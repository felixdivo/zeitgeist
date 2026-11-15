"""Expanded synthetic VAL only, original TRAIN fits, no TEST inference."""

import argparse
import hashlib
import json
import traceback
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import torch

from rebuttal.steering.paths import RUN_ROOT
from zeitgeist.features.steering_benchmark import (
    METRICS,
    _capture_batches,
    _setup,
    policy_groups,
    score_forecasts,
    sha256_file,
)
from zeitgeist.features.steering_controls import edit_hidden, fit_directions
from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS

ROOT = RUN_ROOT
OUT = ROOT / "runs/synthetic_alpha_search_20261113"
OLD = ROOT / "runs/controls/full/chronos2"
SAE = ROOT / "checkpoints/chronos2"
OLDGAINS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
BASE = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0]
EXTRA = [64.0, 128.0]
ALL = BASE + EXTRA
CAP = 125000


def policy(names, gains, scores, valid):
    groups = policy_groups(names)
    result = {}
    for group, candidates in groups.items():
        choices = [
            (float(scores[names.index(n), j, :, 0].mean()), n, float(g))
            for n in candidates
            for j, g in enumerate(gains)
            if valid[names.index(n), j]
        ]
        if not choices:
            raise RuntimeError("all candidates invalid: " + group)
        v, n, g = min(choices, key=lambda x: (x[0], x[2], x[1]))
        result[group] = {"direction": n, "gain": g, "validation_error": v, "candidate_count": len(choices)}
    for i, n in enumerate(names):
        choices = [(float(scores[i, j, :, 0].mean()), float(g)) for j, g in enumerate(gains) if valid[i, j]]
        if not choices:
            raise RuntimeError("all candidates invalid: " + n)
        v, g = min(choices, key=lambda x: (x[0], x[1]))
        result["fixed_rank/" + n] = {"direction": n, "gain": g, "validation_error": v, "candidate_count": len(choices)}
    return result


def readrows(ds, ids):
    order = np.argsort(ids)
    inverse = np.argsort(order)
    return ds[ids[order]][inverse]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--family", type=int, required=True)
    ap.add_argument("--arm", choices=("independent", "reversal"), required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()
    name = f"seed{a.seed}-family{a.family}-{a.arm}"
    dest = OUT / "val_v1" / name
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
    trace = []

    def flush():
        (dest / "ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")

    def count(n):
        ledger["attempted_contexts"] += n
        flush()
        if ledger["attempted_contexts"] > CAP:
            raise RuntimeError("hard forecast-context cap")

    def edited_batch(x, vec, gain):
        calls = [0]
        diagnostics = []
        ns = setup.adapter.n_special_for(128)

        def hook(mod, inputs, output):
            calls[0] += 1
            h = setup.adapter.hidden_from_output(output)
            ledger["edited_hook_calls"] += 1
            ledger["edited_hook_rows"] += len(h)
            flush()
            end = h.shape[1] - ns
            if calls[0] != 1 or len(h) != len(x) or end != 32:
                raise RuntimeError("unexpected hook batch/layout")
            before = h.detach().clone()
            edited = edit_hidden(h, torch.as_tensor(vec), n_special=ns, width=1, alpha=gain)
            diff = (edited - h).float()
            observed = diff[:, end - 1, :].norm(dim=1).detach().cpu().numpy()
            other = diff.clone()
            other[:, end - 1, :] = 0
            preserved = bool(torch.count_nonzero(other).item() == 0 and torch.equal(h, before))
            expected = abs(gain) * float(np.linalg.norm(vec.astype(np.float64)))
            diagnostics.append((observed, expected, preserved))
            if not preserved or not np.all(np.abs(observed - expected) <= 1e-5 + 2e-5 * expected):
                np.savez_compressed(
                    dest / f"hook_failure_{ledger['attempted_contexts']}.npz",
                    before=h.detach().cpu().numpy(),
                    after=edited.detach().cpu().numpy(),
                    observed=observed,
                    expected=expected,
                )
                raise RuntimeError("actual norm/untouched-state failure")
            return setup.adapter.with_hidden(output, edited)

        hook_handle = setup.adapter.layer_module(setup.activation_key).register_forward_hook(hook)
        try:
            count(len(x))
            with torch.no_grad():
                q, _ = setup.adapter.predict_quantiles(
                    torch.as_tensor(x, dtype=torch.float32), 128, DEFAULT_QUANTILE_LEVELS
                )
        finally:
            hook_handle.remove()
        q = q.detach().cpu().numpy()
        ledger["completed_contexts"] += len(x)
        flush()
        if calls[0] != 1 or q.shape != (len(x), 128, len(DEFAULT_QUANTILE_LEVELS)):
            np.save(dest / f"shape_failure_{ledger['attempted_contexts']}.npy", q)
            raise RuntimeError("unexpected forecast shape/call count")
        return q, diagnostics[0]

    try:
        assert a.seed in (260928, 20261106, 20261107) and a.family in range(4)
        oldfile = OLD / f"{name}.h5"
        cachefile = OLD / f"cache-seed{a.seed}.h5"
        setup = _setup(SAE, "cuda:0")
        cachehash = sha256_file(cachefile)
        with (
            h5py.File(cachefile, "r") as cache,
            h5py.File(oldfile, "r") as old,
            h5py.File(dest / "validation.h5", "x") as out,
        ):
            if (
                old.attrs["cache_sha256"] != cachehash
                or int(cache.attrs["seed"]) != a.seed
                or old.attrs["manifest_sha256"]
                not in {
                    "d3915aea92440ed3e1f9768b2c89b29427bd6fbc770d427b9fa9090967d6e59a",
                    sha256_file(Path(__file__).with_name("baseline.json")),
                }
                or old.attrs["manifest_sha256"] != cache.attrs["manifest_sha256"]
            ):
                raise RuntimeError("cache provenance mismatch")
            if json.loads(old.attrs["provenance_json"])["sae_hashes"] != {
                p.name: sha256_file(p) for p in sorted(SAE.iterdir()) if p.is_file()
            }:
                raise RuntimeError("SAE hash mismatch")
            out.attrs.update(
                {
                    "source_cache_sha256": cachehash,
                    "source_old_h5_sha256": sha256_file(oldfile),
                    "seed": a.seed,
                    "family": a.family,
                    "arm": a.arm,
                    "started_utc": datetime.now(UTC).isoformat(),
                    "metrics_json": json.dumps(METRICS),
                }
            )
            train = cache["train_ids"][:]
            val = cache["val_ids"][:]
            train_control = cache["train_control_hidden"][:]
            train_treated = cache["train_treated_hidden"][:]
            basis = cache["pca_basis"][:]
            singular = cache["pca_singular_values"][:]
            labels = cache["rule_labels"][:]
            groups = []
            pos = 2 * a.family
            for rule in (pos,) if a.arm == "reversal" else (pos, pos + 1):
                oldgroup = old["family" if a.arm == "reversal" else f"rule_{rule}"]
                which = (pos, pos + 1) if a.arm == "reversal" else (rule,)
                ids = np.concatenate([val[r] for r in which])
                orientation = (
                    np.where(labels[ids] % 2 == 0, 1, -1).astype(np.int8)
                    if a.arm == "reversal"
                    else np.ones(len(ids), dtype=np.int8)
                )
                original = oldgroup["validation"]
                if not np.array_equal(original["gains"][:], OLDGAINS) or json.loads(
                    oldgroup.attrs["metrics_json"]
                ) != list(METRICS):
                    raise RuntimeError("old grid/metric mismatch")
                if (
                    not np.array_equal(ids, original["pair_ids"][:])
                    or not np.array_equal(orientation, original["orientation"][:])
                    or not np.array_equal(train[rule], oldgroup["train_fit_ids"][:])
                ):
                    raise RuntimeError("original split/orientation mismatch")
                directions, scale = fit_directions(
                    train_control[rule],
                    train_treated[rule],
                    setup.sae,
                    ks=(1, 3, 5),
                    seed=a.seed + 10000 * (a.arm == "reversal") + rule,
                    random_repeats=10,
                    isotropic_repeats=10,
                    pca_basis=basis,
                    pca_singular_values=singular,
                )
                names = list(directions)
                oldnames = json.loads(oldgroup.attrs["direction_names_json"])
                units = np.stack([directions[n].unit for n in names])
                oldunits = oldgroup["direction_units"][:]
                if (
                    names != oldnames
                    or not np.allclose(units, oldunits, rtol=1e-6, atol=1e-7)
                    or not np.isclose(scale, oldgroup.attrs["reference_scale"], rtol=1e-7, atol=1e-8)
                ):
                    raise RuntimeError("direction/reference mismatch")
                contexts = readrows(cache["context_control"], ids)
                treated = readrows(cache["context_treated"], ids)
                effect = readrows(cache["oracle_effect"], ids)
                future = readrows(cache["oracle_future_treated"], ids)
                count(len(ids))
                clean, _ = _capture_batches(setup, contexts, a.batch_size)
                ledger["completed_contexts"] += len(ids)
                flush()
                count(len(ids))
                counter, _ = _capture_batches(setup, treated, a.batch_size)
                ledger["completed_contexts"] += len(ids)
                flush()
                np.savez_compressed(dest / f"{oldgroup.name[1:]}_baseline.npz", clean=clean, counterfactual=counter)
                median = clean[:, :, DEFAULT_QUANTILE_LEVELS.index(0.5)]
                base = score_forecasts(clean, median, effect, future)
                counter_score = score_forecasts(counter, median, effect, future)
                if not np.allclose(base, original["no_edit_scores"][:], rtol=1e-5, atol=1e-7) or not np.allclose(
                    counter_score, original["input_counterfactual_scores"][:], rtol=1e-5, atol=1e-7
                ):
                    raise RuntimeError("VAL native baseline mismatch")
                g = out.create_group(oldgroup.name[1:])
                g.create_dataset("pair_ids", data=ids)
                g.create_dataset("orientation", data=orientation)
                g.create_dataset("direction_units", data=oldunits)
                g.create_dataset("recomputed_direction_units", data=units)
                g.create_dataset("gains", data=ALL)
                g.attrs["direction_names_json"] = json.dumps(names)
                g.attrs["directions_json"] = oldgroup.attrs["directions_json"]
                g.attrs["reference_scale"] = float(oldgroup.attrs["reference_scale"])
                g.attrs["recomputed_reference_scale"] = float(scale)
                g.attrs["old_selection_json"] = oldgroup.attrs["selection_json"]
                g.create_dataset("baseline_scores", data=base)
                g.create_dataset("counterfactual_scores", data=counter_score)
                scores = np.full((len(names), len(ALL), len(ids), len(METRICS)), np.nan, dtype=np.float32)
                valid = np.zeros((len(names), len(ALL)), dtype=bool)
                oldvals = original["scores"][:]
                for j, gain in enumerate(OLDGAINS):
                    target = ALL.index(gain)
                    scores[:, target] = oldvals[:, j]
                    valid[:, target] = np.isfinite(oldvals[:, j]).all(axis=(1, 2))
                score_store = g.create_dataset(
                    "scores_incremental",
                    data=scores,
                    compression="gzip",
                    chunks=(1, 1, min(128, len(ids)), len(METRICS)),
                )
                valid_store = g.create_dataset("valid_incremental", data=valid)
                q_store = g.create_dataset(
                    "new_gain_quantiles",
                    shape=(len(names), len(ALL), len(ids), 128, len(DEFAULT_QUANTILE_LEVELS)),
                    dtype="f4",
                    chunks=(1, 1, min(64, len(ids)), 128, len(DEFAULT_QUANTILE_LEVELS)),
                    compression="gzip",
                    compression_opts=1,
                    fillvalue=np.nan,
                )
                out.flush()
                groups.append(
                    dict(
                        group=g,
                        ids=ids,
                        orientation=orientation,
                        contexts=contexts,
                        effect=effect,
                        future=future,
                        median=median,
                        directions=directions,
                        scale=float(oldgroup.attrs["reference_scale"]),
                        vectors=oldunits,
                        names=names,
                        scores=scores,
                        valid=valid,
                        score_store=score_store,
                        valid_store=valid_store,
                        q_store=q_store,
                    )
                )
            # Reproduce one old nonzero gain for four fixed representative method families.
            for state in groups:
                parity = state["group"].create_group("old_gain1_parity")
                for n in ("sae_k1", "pca_variance_k1", "raw", "random_decoder_k1_r0"):
                    i = state["names"].index(n)
                    j = ALL.index(1.0)
                    vec = state["vectors"][i] * state["scale"]
                    buffer = np.full((len(state["ids"]), len(METRICS)), np.nan, dtype=np.float32)
                    for sign in np.unique(state["orientation"]):
                        idx = np.flatnonzero(state["orientation"] == sign)
                        for start in range(0, len(idx), a.batch_size):
                            posids = idx[start : start + a.batch_size]
                            q, diag = edited_batch(state["contexts"][posids], vec, float(sign))
                            state["q_store"][i, j, posids] = q
                            out.flush()
                            if not np.isfinite(q).all():
                                fail = dest / f"parity_nonfinite_{state['group'].name[1:]}_{i}_{int(sign)}_{start}.npz"
                                np.savez_compressed(fail, q=q, pair_ids=state["ids"][posids])
                                raise RuntimeError("nonfinite old-gain parity forecast")
                            norm, _, _ = diag
                            buffer[posids] = score_forecasts(
                                q,
                                state["median"][posids],
                                state["effect"][posids],
                                state["future"][posids],
                                np.stack((norm, norm), axis=1),
                            )
                    expected = state["scores"][i, j]
                    parity.create_dataset(n, data=buffer, compression="gzip")
                    parity[n].attrs["max_abs_difference"] = float(
                        np.max(np.abs(buffer.astype(np.float64) - expected.astype(np.float64)))
                    )
                    out.flush()
                    if not np.allclose(buffer, expected, rtol=1e-5, atol=1e-7):
                        raise RuntimeError("edited old-gain VAL parity failed: " + n)
            out.attrs["reuse_parity_passed_utc"] = datetime.now(UTC).isoformat()
            out.flush()
            ledger["reuse_parity"] = "PASS"
            flush()

            def stage(gains):
                for state in groups:
                    for i, n in enumerate(state["names"]):
                        for gain in gains:
                            j = ALL.index(gain)
                            vec = state["vectors"][i] * state["scale"]
                            buffer = np.full((len(state["ids"]), len(METRICS)), np.nan, dtype=np.float32)
                            invalid = False
                            for sign in np.unique(state["orientation"]):
                                idx = np.flatnonzero(state["orientation"] == sign)
                                for start in range(0, len(idx), a.batch_size):
                                    posids = idx[start : start + a.batch_size]
                                    q, diag = edited_batch(state["contexts"][posids], vec, gain * int(sign))
                                    norm, _, _ = diag
                                    state["q_store"][i, j, posids] = q
                                    out.flush()
                                    if not np.isfinite(q).all():
                                        fail = (
                                            dest
                                            / f"nonfinite_{state['group'].name[1:]}_{i}_{j}_{int(sign)}_{start}.npz"
                                        )
                                        np.savez_compressed(fail, q=q, pair_ids=state["ids"][posids])
                                        ledger["invalid_candidates"].append(
                                            {
                                                "group": state["group"].name,
                                                "direction": n,
                                                "gain": gain,
                                                "file": fail.name,
                                            }
                                        )
                                        flush()
                                        invalid = True
                                        break
                                    norms = np.stack((norm, norm), axis=1)
                                    try:
                                        buffer[posids] = score_forecasts(
                                            q,
                                            state["median"][posids],
                                            state["effect"][posids],
                                            state["future"][posids],
                                            norms,
                                        )
                                        state["score_store"][i, j, posids] = buffer[posids]
                                        out.flush()
                                    except ValueError:
                                        fail = (
                                            dest
                                            / f"nonfinite_metric_{state['group'].name[1:]}_{i}_{j}_{int(sign)}_{start}.npz"
                                        )
                                        np.savez_compressed(fail, q=q, pair_ids=state["ids"][posids])
                                        ledger["invalid_candidates"].append(
                                            {
                                                "group": state["group"].name,
                                                "direction": n,
                                                "gain": gain,
                                                "file": fail.name,
                                            }
                                        )
                                        flush()
                                        invalid = True
                                        break
                                if invalid:
                                    break
                            if not invalid:
                                state["scores"][i, j] = buffer
                                state["valid"][i, j] = True
                            else:
                                state["scores"][i, j] = np.nan
                                state["valid"][i, j] = False
                            state["score_store"][i, j] = state["scores"][i, j]
                            state["valid_store"][i, j] = state["valid"][i, j]
                            out.flush()
                            trace.append(
                                {"group": state["group"].name, "direction": n, "gain": gain, "valid": not invalid}
                            )
                            (dest / "progress.json").write_text(json.dumps(trace) + "\n")
                    state["group"].create_dataset(
                        "scores_after_" + str(int(max(gains))), data=state["scores"], compression="gzip"
                    )
                    state["group"].create_dataset("valid_after_" + str(int(max(gains))), data=state["valid"])
                    out.flush()

            stage([3.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0])
            provisional = [
                policy(st["names"], BASE, st["scores"][:, : len(BASE)], st["valid"][:, : len(BASE)]) for st in groups
            ]
            extend = any(any(v["gain"] == 32.0 for v in sel.values()) for sel in provisional)
            out.attrs["extended_all_groups_64_128"] = extend
            if extend:
                stage(EXTRA)
            for st in groups:
                selected = policy(st["names"], ALL, st["scores"], st["valid"])
                text = json.dumps(selected, sort_keys=True)
                st["group"].attrs["selection_json"] = text
                st["group"].attrs["selection_sha256"] = hashlib.sha256(text.encode()).hexdigest()
                st["group"].attrs["selection_frozen_utc"] = datetime.now(UTC).isoformat()
                st["group"].create_dataset("final_scores", data=st["scores"], compression="gzip")
                st["group"].create_dataset("final_valid", data=st["valid"])
            out.attrs["completed_utc"] = datetime.now(UTC).isoformat()
            out.flush()
        ledger["status"] = "complete"
        ledger["extended_all_groups_64_128"] = extend
    except Exception as exc:
        ledger["status"] = "failed"
        ledger["exception"] = repr(exc)
        (dest / "traceback.txt").write_text(traceback.format_exc())
        raise
    finally:
        flush()


if __name__ == "__main__":
    main()
