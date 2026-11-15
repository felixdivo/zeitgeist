"""Exploratory fixed-grid steering from already-observed ERCOT context differences."""

import argparse
import csv
import json
import traceback
from pathlib import Path

import numpy as np
import torch

from rebuttal.steering.paths import RUN_ROOT
from zeitgeist.features.steering_controls import decode_delta, fit_directions, normalized_direction
from zeitgeist.gift_eval.forecasting import setup_model

R = RUN_ROOT
F = R / "runs/real_event_feature_search_20261108/ercot_context_v1"
H = 48
MAX = 1280
GAINS = (-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0)
PREFIXES = (6, 12, 24, 48)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("chronos2", "timesfm3"), required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    output_dir = a.output
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "raw").mkdir()
    ledger = {"target_contexts": 0, "internal_rows": 0, "status": "started", "exception": None}
    events = []

    def event(**x):
        events.append(x)
        (output_dir / "events.json").write_text(json.dumps(events, indent=2) + "\n")

    try:
        with np.load(F / "data_v1/observed_inputs.npz") as z:
            ids = z["ids"].copy()
            prior = z["prior"].copy()
            current = z["current"].copy()
            replay = z["replay"].copy()
            ts = z["future_timestamp"].copy()
        assert (
            prior.shape == current.shape == (8, 512)
            and replay.shape == (8, H)
            and np.isfinite(prior).all()
            and np.isfinite(current).all()
        )
        np.savez_compressed(
            output_dir / "observed_inputs.npz", ids=ids, prior=prior, current=current, replay=replay, timestamp=ts
        )
        torch.cuda.set_device("cuda:0")
        setup = setup_model(sae_path=R / "checkpoints" / a.model, model_device="cuda:0", sae_device="cuda:0")
        adapter = setup.adapter.eval()
        sae = setup.sae
        assert adapter.name == a.model
        levels = np.array(
            [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
            if a.model == "chronos2"
            else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        )
        token = 512 // adapter.patch_size - 1
        assert token == (31 if a.model == "chronos2" else 15)
        captured = {}

        def run(label, context, direction=None, gain=0, capture=False):
            n = len(context)
            assert n == 8
            if ledger["target_contexts"] + n > MAX:
                raise RuntimeError("target cap")
            ledger["target_contexts"] += n
            (output_dir / "ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")
            calls = [0]

            def hook(module, inputs, output):
                h = adapter.hidden_from_output(output)
                calls[0] += 1
                ledger["internal_rows"] += len(h)
                before = h.detach().clone()
                np.save(output_dir / "raw" / f"{label}_hook_{calls[0]:02d}.npy", before.cpu().numpy())
                (output_dir / "ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")
                event(label=label, action="hook", invocation=calls[0], shape=list(h.shape))
                if (
                    ledger["internal_rows"] > MAX
                    or calls[0] != 1
                    or len(h) != n
                    or h.shape[1] - adapter.n_special_for(H) != token + 1
                    or not torch.isfinite(before).all()
                ):
                    raise RuntimeError("H48 native layout/row/cap failure")
                if capture:
                    captured[label] = before.cpu().numpy().copy()
                if direction is None:
                    return output
                z = h.clone()
                z[:, token, :] += torch.as_tensor(direction, device=h.device, dtype=h.dtype) * gain
                delta = z.double() - before.double()
                actual = torch.linalg.vector_norm(delta[:, token, :], dim=1).cpu().numpy()
                other = delta.clone()
                other[:, token, :] = 0
                expected = np.repeat(abs(gain) * np.linalg.norm(direction.astype(np.float64)), n)
                np.savez_compressed(
                    output_dir / "raw" / f"{label}_edit.npz",
                    before=before.cpu().numpy(),
                    after=z.detach().cpu().numpy(),
                    requested=expected,
                    actual=actual,
                )
                if (
                    torch.count_nonzero(other).item() != 0
                    or not torch.equal(h, before)
                    or not np.all(np.abs(actual - expected) <= 1e-6 + 1e-5 * expected)
                ):
                    raise RuntimeError("postcast norm/preservation failure")
                event(
                    label=label, action="edit", requested=expected.tolist(), actual=actual.tolist(), others_exact=True
                )
                return adapter.with_hidden(output, z)

            handle = adapter.layer_module(setup.activation_key).register_forward_hook(hook)
            try:
                with torch.no_grad():
                    q, _ = adapter.predict_quantiles(torch.as_tensor(context, dtype=torch.float32), H, levels.tolist())
            finally:
                handle.remove()
            raw = q.detach().cpu().numpy()
            np.save(output_dir / "raw" / f"{label}_q.npy", raw)
            if calls[0] != 1 or raw.shape != (n, H, len(levels)) or not np.isfinite(raw).all():
                raise RuntimeError("H48 forecast layout/finiteness")
            return raw

        # Outputs of these context-only native calls are retained but never scored or used to fit directions.
        run("prior_capture", prior, capture=True)
        fit_native = run("current_capture", current, capture=True)
        hc = captured["prior_capture"][:, token, :]
        ht = captured["current_capture"][:, token, :]
        with torch.no_grad():
            zc_all = (
                sae.encode(torch.as_tensor(captured["prior_capture"][:, : token + 1, :], device="cuda:0")).cpu().numpy()
            )
            zt_all = (
                sae.encode(torch.as_tensor(captured["current_capture"][:, : token + 1, :], device="cuda:0"))
                .cpu()
                .numpy()
            )
        with torch.no_grad():
            z2 = sae.encode(torch.as_tensor(np.concatenate((hc, ht)), dtype=torch.float32, device="cuda:0"))
            dt = (z2[8:] - z2[:8]).mean(dim=0)
        z2 = z2.cpu().numpy()
        delta = dt.cpu().numpy()
        zc = z2[:8]
        zt = z2[8:]
        order = np.argsort(-np.abs(delta), kind="stable")
        np.savez_compressed(
            output_dir / "fit_codes.npz",
            prior_codes=zc,
            current_codes=zt,
            prior_all_observed_codes=zc_all,
            current_all_observed_codes=zt_all,
            mean_delta=delta,
            rank=order,
            prior_hidden=hc,
            current_hidden=ht,
        )
        if not all(np.isfinite(x).all() for x in (zc, zt, zc_all, zt_all, delta)):
            raise RuntimeError("nonfinite fit codes")
        direction, scale = fit_directions(hc, ht, sae, ks=(1, 3), random_repeats=0)
        for k in (1, 3):
            info = direction[f"sae_k{k}"].metadata
            if info["indices"] != order[:k].tolist() or not np.array_equal(
                np.asarray(info["coefficients"], dtype=np.float32), delta[order[:k]]
            ):
                raise RuntimeError("2D fit support/coefficients inconsistent")
        event(
            action="fit_code_parity",
            prior_max_abs=float(np.max(np.abs(zc - zc_all[:, -1, :]))),
            current_max_abs=float(np.max(np.abs(zt - zt_all[:, -1, :]))),
        )
        if not np.isfinite(scale) or scale <= 1e-12:
            raise RuntimeError("zero reference contrast")
        vectors = {
            name: direction[name].unit.astype(np.float64) * scale
            for name in (
                "sae_k1",
                "sae_k3",
                "pca_variance_k1",
                "pca_variance_k3",
                "pca_contrast_k1",
                "pca_contrast_k3",
                "raw",
            )
        }
        meta = {name: direction[name].metadata for name in vectors}
        excluded = order[:3]
        for k in (1, 3):
            for rep in range(3):
                seed = 2026110800 + 100 * k + rep
                rng = np.random.default_rng(seed)
                idx = rng.choice(np.setdiff1d(np.arange(len(delta)), excluded), size=k, replace=False)
                c = torch.zeros(len(delta), device="cuda:0")
                c[idx.tolist()] = torch.as_tensor(delta[order[:k]], device="cuda:0")
                with torch.no_grad():
                    v = decode_delta(sae, c[None])[0].cpu().numpy()
                obj = normalized_direction(
                    v,
                    family="random_decoder",
                    k=k,
                    repeat=rep,
                    seed=seed,
                    indices=idx.tolist(),
                    coefficients=delta[order[:k]].tolist(),
                )
                name = f"random_k{k}_r{rep}"
                vectors[name] = obj.unit.astype(np.float64) * scale
                meta[name] = obj.metadata
        seed = 2026110899
        obj = normalized_direction(np.random.default_rng(seed).normal(size=hc.shape[1]), family="isotropic", seed=seed)
        vectors["isotropic"] = obj.unit.astype(np.float64) * scale
        meta["isotropic"] = obj.metadata
        assert len(vectors) == 14
        np.savez_compressed(
            output_dir / "directions.npz", **vectors, reference_l2=scale, selected_k1=order[:1], selected_k3=order[:3]
        )
        (output_dir / "directions.json").write_text(
            json.dumps(
                {
                    "reference_l2": scale,
                    "metadata": meta,
                    "excluded_random_ids": excluded.tolist(),
                    "selection": "observed input contrasts only, no future loaded",
                },
                indent=2,
            )
            + "\n"
        )
        native = run("native", current, capture=True)
        zero = run("zero", current, direction=np.zeros(hc.shape[1]), gain=0)
        if not np.array_equal(native, zero) or not np.array_equal(native, fit_native):
            raise RuntimeError("native/zero identity failed")
        for name, vec in vectors.items():
            if np.linalg.norm(vec) <= 1e-12:
                event(label=name, action="zero_direction_retained")
            for g in GAINS:
                run(f"{name}__{g:+g}", current, direction=vec, gain=g)
        # The factual 2021 future is first loaded only after every prediction and fixed direction exist.
        with np.load(F / "data_v1/factual_future.npz") as z:
            future = z["future"].copy()
            future_ids = z["ids"].copy()
            assert np.array_equal(future_ids, ids)
        assert future.shape == (8, H) and np.isfinite(future).all()
        np.savez_compressed(output_dir / "factual_future.npz", ids=ids, future=future)
        allq = {"native": native, "prior_week_replay": np.repeat(replay[:, :, None], len(levels), axis=2)}
        for name in vectors:
            for g in GAINS:
                allq[f"{name}__{g:+g}"] = np.load(output_dir / "raw" / f"{name}__{g:+g}_q.npy")
        rows = []
        mid = int(np.flatnonzero(np.isclose(levels, 0.5))[0])
        common = (levels >= 0.1 - 1e-7) & (levels <= 0.9 + 1e-7)
        scale_context = np.maximum(np.mean(np.abs(current), axis=1), 1e-6)
        for name, q in allq.items():
            for n in PREFIXES:
                err = future[:, :n, None] - q[:, :n, :]
                pin = np.maximum(levels[None, None, :] * err, (levels[None, None, :] - 1) * err)
                mae = np.abs(q[:, :n, mid] - future[:, :n]).mean(axis=1)
                nwql = 2 * pin[:, :, common].mean(axis=(1, 2)) / scale_context
                for j in range(8):
                    rows.append(
                        dict(arm=name, prefix_hours=n, region=str(ids[j]), mae=float(mae[j]), nwql=float(nwql[j]))
                    )
        with (output_dir / "per_series.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["arm", "prefix_hours", "region", "mae", "nwql"])
            w.writeheader()
            w.writerows(rows)
        (output_dir / "summary.json").write_text(
            json.dumps(
                {
                    "ids": ids.tolist(),
                    "levels": levels.tolist(),
                    "horizon": H,
                    "prefixes": PREFIXES,
                    "gains": GAINS,
                    "directions": list(vectors),
                    "nWQL_scale": "mean absolute observed 512h context; q10-q90",
                    "scope": "posthoc exploratory context adaptation; no validation policy",
                },
                indent=2,
            )
            + "\n"
        )
        ledger["status"] = "complete"
    except Exception as e:
        ledger["status"] = "failed"
        ledger["exception"] = repr(e)
        (output_dir / "traceback.txt").write_text(traceback.format_exc())
        raise
    finally:
        (output_dir / "ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")


if __name__ == "__main__":
    main()
