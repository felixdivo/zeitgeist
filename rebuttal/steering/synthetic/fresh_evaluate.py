"""Evaluate initial and expanded validation policies on held-out pairs."""

import argparse
import hashlib
import json
import traceback
from pathlib import Path

import h5py
import numpy as np
import torch

from rebuttal.steering.paths import RUN_ROOT
from zeitgeist.features.steering_benchmark import METRICS, _setup, score_forecasts, sha256_file
from zeitgeist.features.steering_controls import edit_hidden, forecast_capture
from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS

R = RUN_ROOT
L = R / "runs/synthetic_alpha_search_20261113"
MAP = {260928: 20261113, 20261106: 20261116, 20261107: 20261118}
CAP = 60000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--family", type=int, required=True)
    ap.add_argument("--arm", choices=("independent", "reversal"), required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()
    assert a.seed in MAP and a.family in range(4)
    name = f"seed{a.seed}-family{a.family}-{a.arm}"
    dest = L / "fresh_results_v1" / name
    dest.mkdir(parents=True, exist_ok=False)
    ledger = {
        "status": "started",
        "attempted_contexts": 0,
        "completed_contexts": 0,
        "edited_hook_calls": 0,
        "edited_hook_rows": 0,
        "invalid_policy_actions": [],
        "exception": None,
    }

    def flush():
        (dest / "ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")

    def count(n):
        ledger["attempted_contexts"] += n
        flush()
        if ledger["attempted_contexts"] > CAP:
            raise RuntimeError("fresh hard context cap")

    def capture_full(contexts, group, label, retain_hidden):
        qs = []
        states = []
        qd = None
        hd = None
        for start in range(0, len(contexts), a.batch_size):
            batch = contexts[start : start + a.batch_size]
            count(len(batch))
            q, h = forecast_capture(setup.adapter, batch, activation_key=setup.activation_key, horizon=128)
            ledger["completed_contexts"] += len(batch)
            flush()
            if qd is None:
                qd = group.create_dataset(
                    label + "_q",
                    shape=(len(contexts), *q.shape[1:]),
                    dtype=q.dtype,
                    chunks=(min(64, len(contexts)), *q.shape[1:]),
                    compression="gzip",
                    compression_opts=1,
                )
                if retain_hidden:
                    hd = group.create_dataset(
                        label + "_hidden",
                        shape=(len(contexts), *h.shape[1:]),
                        dtype=h.dtype,
                        chunks=(min(64, len(contexts)), *h.shape[1:]),
                        compression="gzip",
                        compression_opts=1,
                    )
            qd[start : start + len(batch)] = q
            if retain_hidden:
                hd[start : start + len(batch)] = h
            out.flush()
            qs.append(q)
            if retain_hidden:
                states.append(h)
        return np.concatenate(qs), np.concatenate(states) if retain_hidden else None

    def run_edit(x, vec, alpha, expected_hidden):
        calls = [0]
        stats = []
        ns = setup.adapter.n_special_for(128)

        def hook(m, inputs, out):
            calls[0] += 1
            h = setup.adapter.hidden_from_output(out)
            ledger["edited_hook_calls"] += 1
            ledger["edited_hook_rows"] += len(h)
            flush()
            end = h.shape[1] - ns
            if calls[0] != 1 or len(h) != len(x) or end != 32:
                raise RuntimeError("fresh hook layout/call")
            before = h.detach().clone()
            if not np.array_equal(before.cpu().numpy(), expected_hidden):
                np.save(dest / f"preimage_failure_{ledger['attempted_contexts']}.npy", before.cpu().numpy())
                raise RuntimeError("fresh native preimage mismatch")
            edited = edit_hidden(h, torch.as_tensor(vec), n_special=ns, width=1, alpha=alpha)
            diff = (edited - before).float()
            norm = diff[:, end - 1, :].norm(dim=1).detach().cpu().numpy()
            other = diff.clone()
            other[:, end - 1, :] = 0
            requested = abs(alpha) * float(np.linalg.norm(vec.astype(np.float64)))
            preserved = bool(torch.count_nonzero(other).item() == 0 and torch.equal(h, before))
            stats.append(norm)
            if not preserved or not np.all(np.abs(norm - requested) <= 1e-5 + 2e-5 * requested):
                np.savez_compressed(
                    dest / f"hook_failure_{ledger['attempted_contexts']}.npz",
                    before=before.cpu().numpy(),
                    after=edited.cpu().numpy(),
                    actual=norm,
                    requested=requested,
                )
                raise RuntimeError("fresh hook norm/preservation")
            return setup.adapter.with_hidden(out, edited)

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
            raise RuntimeError("fresh q layout/call")
        return q, stats[0]

    try:
        setup = _setup(R / "checkpoints/chronos2", "cuda:0")
        fresh_path = L / "fresh_data_v1" / f"fresh_seed{MAP[a.seed]}.npz"
        plan = json.loads((L / "phase2_plan.v1.json").read_text())
        entry = next(v for v in plan["tasks"] if v["name"] == name)
        phase2 = L / "phase2_val_v1" / name / "validation.h5"
        source_path = phase2 if entry["triggered_groups"] else L / "val_v1" / name / "validation.h5"
        original_path = R / "runs/controls/full/chronos2" / f"{name}.h5"
        frozen = {
            Path(path): digest
            for digest, path in (
                line.split("  ", 1) for line in (L / "fresh_frozen_inputs.v1.sha256").read_text().splitlines()
            )
        }
        for source in (fresh_path, source_path, original_path):
            if sha256_file(source) != frozen.get(source):
                raise RuntimeError(f"Frozen evaluation input mismatch: {source}")
        with np.load(fresh_path) as z:
            data = {k: z[k].copy() for k in z.files}
        with (
            h5py.File(source_path, "r") as val,
            h5py.File(original_path, "r") as original,
            h5py.File(dest / "fresh.h5", "x") as out,
        ):
            out.attrs.update(
                {
                    "old_fit_seed": a.seed,
                    "fresh_seed": MAP[a.seed],
                    "family": a.family,
                    "arm": a.arm,
                    "fresh_data_sha256": sha256_file(fresh_path),
                    "frozen_val_sha256": sha256_file(source_path),
                    "metrics_json": json.dumps(METRICS),
                }
            )
            if set(val.keys()) != set(original.keys()):
                raise RuntimeError("frozen group set differs from original")
            for key in val:
                g = val[key]
                if entry["triggered_groups"] and bool(g.attrs["triggered"]) != (key in entry["triggered_groups"]):
                    raise RuntimeError("phase2 trigger/group mismatch")
                rule = int(key.split("_")[1]) if key.startswith("rule_") else None
                labels = data["rule_labels"]
                mask = np.isin(labels, [2 * a.family, 2 * a.family + 1]) if rule is None else labels == rule
                ix = np.flatnonzero(mask)
                x = data["context_control"][ix]
                treated = data["context_treated"][ix]
                effect = data["oracle_effect"][ix]
                future = data["oracle_future_treated"][ix]
                ids = data["pair_ids"][ix]
                orient = (
                    np.where(labels[ix] % 2 == 0, 1, -1).astype(np.int8)
                    if a.arm == "reversal"
                    else np.ones(len(ix), dtype=np.int8)
                )
                n = len(ix)
                if n != (512 if a.arm == "reversal" else 256):
                    raise RuntimeError("fresh test group size")
                score_str = g.attrs["selection_json"]
                assert hashlib.sha256(score_str.encode()).hexdigest() == g.attrs["selection_sha256"]
                new = json.loads(score_str)
                old_str = g.attrs["old_selection_json"]
                assert (
                    old_str == original[key].attrs["selection_json"]
                    and hashlib.sha256(old_str.encode()).hexdigest() == original[key].attrs["selection_sha256"]
                )
                old = json.loads(old_str)
                families = sorted(k for k in new if not k.startswith("fixed_rank/"))
                assert len(families) == 26 and set(families) == {k for k in old if not k.startswith("fixed_rank/")}
                names = json.loads(g.attrs["direction_names_json"])
                units = g["direction_units"][:]
                scale = float(g.attrs["reference_scale"])
                group = out.create_group(key)
                group.create_dataset("pair_ids", data=ids)
                group.create_dataset("orientation", data=orient)
                group.attrs.update(
                    {
                        "old_selection_json": json.dumps(old, sort_keys=True),
                        "new_selection_json": score_str,
                        "reference_scale": scale,
                    }
                )
                clean, clean_hidden = capture_full(x, group, "native_control", True)
                native_treated, _ = capture_full(treated, group, "native_treated", False)
                zero = group.create_dataset(
                    "zero_hook_q",
                    shape=clean.shape,
                    dtype="f4",
                    chunks=(min(64, n), 128, len(DEFAULT_QUANTILE_LEVELS)),
                    compression="gzip",
                    compression_opts=1,
                )
                for start in range(0, n, a.batch_size):
                    stop = min(n, start + a.batch_size)
                    q0, _ = run_edit(x[start:stop], np.zeros(units.shape[1]), 0.0, clean_hidden[start:stop])
                    zero[start:stop] = q0
                    out.flush()
                    if not np.array_equal(q0, clean[start:stop]):
                        raise RuntimeError("fresh native/zero mismatch")
                median = clean[:, :, DEFAULT_QUANTILE_LEVELS.index(0.5)]
                group.create_dataset("no_edit_scores", data=score_forecasts(clean, median, effect, future))
                group.create_dataset(
                    "input_counterfactual_scores", data=score_forecasts(native_treated, median, effect, future)
                )
                actions = {}
                policy_map = {}
                cache = group.create_group("actions")
                for version, pol in (("old", old), ("expanded", new)):
                    for family in families:
                        choice = pol[family]
                        direction = choice["direction"]
                        gain = float(choice["gain"])
                        assert direction in names and gain >= 0
                        for sign in (1, -1):
                            # Reuse same prediction for identical direction/gain/sign, including global zero.
                            action = ("zero", 0.0, 1) if gain == 0 else (direction, gain, sign)
                            action_key = json.dumps(action, separators=(",", ":"))
                            if action_key not in actions:
                                tag = f"action_{len(actions):03d}"
                                ag = cache.create_group(tag)
                                ag.attrs["action_json"] = action_key
                                qd = ag.create_dataset(
                                    "q",
                                    shape=(n, 128, len(DEFAULT_QUANTILE_LEVELS)),
                                    dtype="f4",
                                    chunks=(min(64, n), 128, len(DEFAULT_QUANTILE_LEVELS)),
                                    compression="gzip",
                                    compression_opts=1,
                                )
                                sc = ag.create_dataset(
                                    "scores",
                                    shape=(n, len(METRICS)),
                                    dtype="f4",
                                    chunks=(min(128, n), len(METRICS)),
                                    compression="gzip",
                                    fillvalue=np.nan,
                                )
                                valid = True
                                if gain == 0:
                                    qd[:] = clean
                                    sc[:] = group["no_edit_scores"][:]
                                else:
                                    vec = units[names.index(direction)] * scale
                                    for o in np.unique(orient):
                                        positions = np.flatnonzero(orient == o)
                                        for start in range(0, len(positions), a.batch_size):
                                            p = positions[start : start + a.batch_size]
                                            q, norm = run_edit(x[p], vec, gain * int(o) * sign, clean_hidden[p])
                                            qd[p] = q
                                            out.flush()
                                            if not np.isfinite(q).all():
                                                valid = False
                                                ledger["invalid_policy_actions"].append(
                                                    {
                                                        "group": key,
                                                        "action": action_key,
                                                        "pair_ids": ids[p].tolist(),
                                                        "reason": "nonfinite_q",
                                                    }
                                                )
                                                flush()
                                                continue
                                            try:
                                                sc[p] = score_forecasts(
                                                    q, median[p], effect[p], future[p], np.stack((norm, norm), axis=1)
                                                )
                                            except ValueError:
                                                valid = False
                                                ledger["invalid_policy_actions"].append(
                                                    {
                                                        "group": key,
                                                        "action": action_key,
                                                        "pair_ids": ids[p].tolist(),
                                                        "reason": "nonfinite_score",
                                                    }
                                                )
                                                flush()
                                ag.attrs["valid_all_cases"] = valid
                                out.flush()
                                actions[action_key] = tag
                            policy_map[f"{version}/{family}/{'correct' if sign == 1 else 'wrong'}"] = actions[
                                action_key
                            ]
                group.attrs["policy_map_json"] = json.dumps(policy_map, sort_keys=True)
                group.attrs["action_count"] = len(actions)
                out.flush()
        ledger["status"] = "complete" if not ledger["invalid_policy_actions"] else "complete_with_invalid_actions"
    except Exception as e:
        ledger["status"] = "failed"
        ledger["exception"] = repr(e)
        (dest / "traceback.txt").write_text(traceback.format_exc())
        raise
    finally:
        flush()


if __name__ == "__main__":
    main()
