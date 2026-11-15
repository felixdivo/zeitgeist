"""Rank layer-2 T-SAE features from earlier real Christmas load patterns only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from zeitgeist.features.steering import _final_patch_codes, _forecast_and_capture
from zeitgeist.gift_eval.forecasting import setup_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--sae-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    with np.load(args.dataset) as data:
        years = data["year"]
        ids = np.flatnonzero(years <= 2012)
        event = data["post_event_context"][ids]
        reference = data["post_reference_context"][ids]
        meter_ids = data["item_id"][ids]
    if not np.all(np.isfinite(event)) or not np.all(np.isfinite(reference)):
        raise ValueError("Training contexts contain nonfinite values")
    if args.device.startswith("cuda:"):
        torch.cuda.set_device(args.device)
    setup = setup_model(sae_path=args.sae_path, model_device=args.device, sae_device=args.device)
    if (setup.activation_key, setup.d_sae, setup.d_in) != ("encoder_block_2", 3072, 768):
        raise ValueError("Unexpected T-SAE checkpoint")
    pipeline, sae = setup.adapter.pipeline, setup.sae
    patch = int(pipeline.model.chronos_config.input_patch_size)
    if patch != 16:
        raise ValueError("Unexpected Chronos patch size")
    n_special = setup.adapter.n_special_for(48)
    total_delta = np.zeros(setup.d_sae, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(ids), args.batch_size):
            e = event[start : start + args.batch_size]
            r = reference[start : start + args.batch_size]
            _, hidden = _forecast_and_capture(
                pipeline,
                np.concatenate((r, e)),
                activation_key=setup.activation_key,
                prediction_length=48,
            )
            n = len(e)
            r_code = _final_patch_codes(sae, hidden[:n], n_special=n_special)
            e_code = _final_patch_codes(sae, hidden[n:], n_special=n_special)
            total_delta += (e_code - r_code).sum(dim=0).cpu().numpy()
            if (start + n) % 80 == 0 or start + n == len(ids):
                print(f"Encoded {start + n}/{len(ids)} historical pairs", flush=True)
    mean_delta = (total_delta / len(ids)).astype(np.float32)
    ranked = np.argsort(np.abs(mean_delta))[::-1]
    top_ids = ranked[:16]
    training_input_sha256 = hashlib.sha256(event.tobytes() + reference.tobytes()).hexdigest()
    codes = np.zeros((len(top_ids), setup.d_sae), dtype=np.float32)
    codes[np.arange(len(top_ids)), top_ids] = mean_delta[top_ids]
    with torch.no_grad():
        code_tensor = torch.from_numpy(codes).to(args.device)
        directions = (sae.decode(code_tensor) - sae.decode(torch.zeros_like(code_tensor))).cpu().numpy()
    with h5py.File(args.sae_path / "feature_analysis.h5") as atlas:
        raw_titles = atlas["properties/caption_title"][:][top_ids]
    titles = [title.decode() if isinstance(title, bytes) else str(title) for title in raw_titles]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        mean_code_delta=mean_delta,
        feature_ids=top_ids,
        feature_directions=directions,
        feature_titles=np.asarray(titles),
        training_meter_ids=meter_ids,
        training_years=years[ids],
        training_input_sha256=np.asarray(training_input_sha256),
        n_special=np.asarray(n_special),
    )
    summary = {
        "training_years": [2011, 2012],
        "training_examples": len(ids),
        "training_input_sha256": training_input_sha256,
        "features": [
            {"id": int(i), "delta": float(mean_delta[i]), "caption": title}
            for i, title in zip(top_ids, titles, strict=True)
        ],
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
