"""Shared SAE training runner."""

from __future__ import annotations

import argparse
import logging
import os
import random
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch
import wandb
from sae_lens.config import LoggingConfig, SAETrainerConfig
from sae_lens.constants import TRAINER_STATE_FILENAME

from zeitgeist.data.buffers import ActivationBuffer, TrainingActivationBuffer
from zeitgeist.data.pairing import TemporalPairingBuffer
from zeitgeist.data.streaming import StreamingActivationBuffer
from zeitgeist.io import save_sae_artifacts_with_inference_export

from .config import REPO_ROOT, TrainConfig
from .trainer import ZeitgeistSAETrainer, set_decoder_norm_to_unit_norm

logger = logging.getLogger(__name__)


def resolve_training_steps(requested: int, weighted_tokens: int, batch_tokens: int) -> int:
    """The step count to train: ``requested``, or one pass over the weighted data if it is 0.

    Raises when the data cannot sustain ``requested`` -- cutting the run short silently would
    change both its data budget and its LR schedule, which scales with the step count.
    """
    available = weighted_tokens // batch_tokens
    if requested == 0:
        return available
    if requested > available:
        raise ValueError(
            f"--training-steps {requested:,} needs {requested * batch_tokens:,} tokens, but the weighted "
            f"sources hold only {weighted_tokens:,} ({available:,} steps). Scale the source weights up by "
            f">= {requested / max(available, 1):.2f}x, lower --training-steps, or pass --training-steps 0 "
            "for exactly one pass over the weighted data."
        )
    return requested


def data_seed(cfg: TrainConfig) -> int:
    """The seed the run's activation buffer draws its data order from.

    A resumed run restores the SAE and the optimizer but rebuilds its buffer from scratch, so
    seeding it with ``cfg.seed`` would replay, from the top, exactly the batches the checkpoint
    already trained on. Offsetting by the steps taken gives it a fresh order instead -- not the
    exact continuation (the buffer's position is not checkpointed), but no replay.
    """
    if not cfg.resume_from_checkpoint:
        return cfg.seed
    state = torch.load(Path(cfg.resume_from_checkpoint) / TRAINER_STATE_FILENAME, map_location="cpu")
    return cfg.seed + int(state["n_training_steps"])


def buffer_preflight(cfg: TrainConfig, *, seed: int | None = None) -> tuple[ActivationBuffer, int]:
    """Open the run's activation buffer and resolve its step budget.

    ``seed`` seeds the buffer's data order (default ``cfg.seed``); a resumed run passes a
    different one so it does not replay the batches the checkpoint already trained on.
    """
    seed = cfg.seed if seed is None else seed
    if cfg.architecture == "tsae":
        buffer = TemporalPairingBuffer(
            cfg.hdf5_sources,
            train_batch_size_tokens=cfg.train_batch_size_tokens,
            device=cfg.device,
            seed=seed,
            temporal_offset=cfg.temporal_offset,
        )
    elif cfg.hdf5_sources:
        buffer = TrainingActivationBuffer(
            cfg.hdf5_sources, train_batch_size_tokens=cfg.train_batch_size_tokens, device=cfg.device, seed=seed
        )
    else:
        from zeitgeist.models import load_adapter

        inference_dtype = getattr(torch, cfg.inference_dtype) if cfg.inference_dtype else None
        all_inference_devs = cfg.inference_devices or [cfg.device]

        logger.info(
            "Loading %s  (%d inference worker(s), devices=%s, dtype=%s)",
            cfg.model_id,
            len(all_inference_devs),
            all_inference_devs,
            cfg.inference_dtype or "adapter default",
        )
        adapters = [load_adapter(cfg.model_id, device=dev, dtype=inference_dtype) for dev in all_inference_devs]
        logger.info("Model(s) loaded")
        buffer = StreamingActivationBuffer(
            adapter=adapters[0],
            specs=cfg.streaming_sources,
            block=cfg.block,
            train_batch_size_tokens=cfg.train_batch_size_tokens,
            inference_batch_size=cfg.inference_batch_size,
            device=cfg.device,
            seed=seed,
            extra_adapters=adapters[1:],
        )

    # d_in is whatever the corpus/model provides: 768 for the Chronos encoders, 1280 for
    # TimesFM-3, 512 for TiRex-2 and FlowState.

    _log_buffer_stats(buffer)
    cfg.total_training_steps = resolve_training_steps(
        cfg.total_training_steps, int(buffer.total_weighted_usable_tokens), cfg.train_batch_size_tokens
    )
    total_training_tokens = cfg.total_training_steps * cfg.train_batch_size_tokens

    if total_training_tokens <= 0:
        raise ValueError(f"total_training_tokens must be > 0, got {total_training_tokens}")

    logger.info(
        "training_tokens=%s, total_steps=%s, lr=%s, lr_warm_up=%d, lr_decay=%d",
        f"{total_training_tokens:,}",
        f"{cfg.total_training_steps:,}",
        cfg.lr,
        cfg.lr_warm_up_steps,
        cfg.lr_decay_steps,
    )
    _log_activation_norms(buffer)
    return buffer, total_training_tokens


def run_training(cfg: TrainConfig, model_args: argparse.Namespace, wandb_dir: Path) -> None:
    wandb_dir.mkdir(parents=True, exist_ok=True)
    os.environ["WANDB_DIR"] = str(wandb_dir)
    os.environ.setdefault("WANDB_DATA_DIR", str(wandb_dir))
    if cfg.device == "cuda":
        assert torch.cuda.is_available(), "CUDA is required but not available."

    _log_train_config(cfg)
    # Every global generator a training run can reach: torch's CPU and *all* CUDA devices,
    # numpy's legacy global, and Python's own. Seeding only the first two left dropout and
    # any stdlib shuffling unseeded, so --seed did not reproduce a run.
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    buffer, total_training_tokens = buffer_preflight(cfg, seed=data_seed(cfg))
    try:
        training_spec = model_args.build_training_spec(cfg, buffer, model_args)
        sae = training_spec.sae
        sae_train_cfg = training_spec.sae_train_cfg
        logger.info(
            "SAE: architecture=%s, d_sae=%d, k=%s, params=%s",
            cfg.architecture,
            sae_train_cfg.d_sae,
            sae_train_cfg.k,
            f"{sum(p.numel() for p in sae.parameters()):,}",
        )

        for name, param in sae.named_parameters():
            if "scaling_factor" in name:
                param.requires_grad = False

        logging_cfg = LoggingConfig(
            log_to_wandb=True,
            wandb_project=cfg.wandb_project,
            wandb_entity=cfg.wandb_entity,
            wandb_log_frequency=cfg.log_every_n_steps,
            eval_every_n_wandb_logs=10**9,
        )
        trainer_cfg = SAETrainerConfig(
            n_checkpoints=cfg.n_checkpoints,
            checkpoint_path=cfg.checkpoint_dir,
            save_final_checkpoint=False,
            total_training_samples=total_training_tokens,
            device=cfg.device,
            autocast=False,
            lr=cfg.lr,
            lr_end=cfg.lr_end,
            lr_scheduler_name=cfg.lr_scheduler_name,
            lr_warm_up_steps=cfg.lr_warm_up_steps,
            adam_beta1=cfg.adam_beta1,
            adam_beta2=cfg.adam_beta2,
            lr_decay_steps=cfg.lr_decay_steps,
            n_restart_cycles=1,
            train_batch_size_samples=cfg.train_batch_size_tokens,
            # dead_feature_window / feature_sampling_window stay at sae-lens' defaults (1000 /
            # 2000 steps), which every run has used; nothing here reads dead-latent stats.
            logger=logging_cfg,
        )

        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        _init_wandb(cfg, sae_train_cfg, total_training_tokens, wandb_dir)

        # The decoder columns are held at unit norm, so a latent cannot buy reconstruction error
        # by growing its decoder vector instead of firing -- which would make its activation
        # magnitude, and every number derived from it downstream, meaningless as a comparison.
        # The hook projects out the gradient component along each column so the optimizer does
        # not fight the renormalization that `_train_step` applies.
        sae.W_dec.register_hook(_decoder_grad_projection_hook(sae))
        logger.info("Registered decoder gradient projection hook")

        trainer = ZeitgeistSAETrainer(
            cfg=trainer_cfg,
            sae=sae,
            data_provider=buffer,
            b_dec_init_method=cfg.b_dec_init_method,
            b_dec_init_tokens=cfg.b_dec_init_tokens,
            activation_buffer=buffer,
            resume_from_checkpoint=cfg.resume_from_checkpoint,
        )
        trainer.save_checkpoint_fn = _checkpoint_saver(sae, trainer)
        _resume_if_requested(cfg, sae, trainer)

        sae.train()
        trainer.fit()
        logger.info(
            "Training complete: %s steps, %s tokens", f"{trainer.n_training_steps:,}", f"{trainer.n_training_samples:,}"
        )

        _save_final_model(cfg, sae, trainer)
    finally:
        buffer.close()
        wandb.finish()  # a no-op when no run was started
    logger.info("Done.")


def _log_train_config(cfg: TrainConfig) -> None:
    logger.info("REPO_ROOT=%s", REPO_ROOT)
    logger.info(
        "Config: architecture=%s, expansion_factor=%d, lr=%s, k=%d, b_dec_init=%s, device=%s, seed=%d",
        cfg.architecture,
        cfg.expansion_factor,
        cfg.lr,
        cfg.k,
        cfg.b_dec_init_method,
        cfg.device,
        cfg.seed,
    )
    if cfg.hdf5_sources:
        for i, source in enumerate(cfg.hdf5_sources):
            logger.info(
                "source[%d] key=%s weight=%.4f path=%s",
                i,
                source["hdf5_key"],
                source["weight"],
                source["hdf5_path"],
            )
    else:
        for i, source in enumerate(cfg.streaming_sources):
            logger.info("streaming source[%d] dataset=%s weight=%.4f", i, source["dataset"], source["weight"])
        logger.info(
            "streaming block=%s model_id=%s inference_batch_size=%d",
            cfg.block,
            cfg.model_id,
            cfg.inference_batch_size,
        )
    logger.info("checkpoint_dir=%s", cfg.checkpoint_dir)


def _log_buffer_stats(buffer: ActivationBuffer) -> None:
    logger.info("Token dim: %d", buffer.d_in)
    for i, stats in enumerate(buffer.source_stats):
        logger.info(
            "[%d] %s: weight=%.4f, p=%.4f, weighted_usable=%s, series=%s, raw=%s, usable=%s, invalid=%s (%.2f%%)",
            i,
            stats.name,
            stats.weight,
            stats.probability,
            f"{int(stats.weighted_usable_tokens):,}",
            f"{stats.n_series:,}",
            f"{stats.raw_tokens:,}",
            f"{stats.usable_tokens:,}",
            f"{stats.invalid_tokens:,}",
            100 * stats.invalid_tokens / max(stats.raw_tokens, 1),
        )


def _log_activation_norms(buffer: ActivationBuffer) -> None:
    sample_tokens = buffer.get_tokens(10_000).float()
    norms = sample_tokens.norm(dim=-1)
    logger.info(
        "Activation norms — mean: %.2f, std: %.2f, expected sqrt(d_in): %.2f",
        norms.mean().item(),
        norms.std().item(),
        np.sqrt(buffer.d_in),
    )


def _init_wandb(cfg: TrainConfig, sae_train_cfg: object, total_training_tokens: int, wandb_dir: Path) -> None:
    sae_cfg_for_wandb = sae_train_cfg.to_dict()
    sae_cfg_for_wandb.pop("metadata", None)
    wandb_config = asdict(cfg)
    wandb_config["total_training_tokens"] = int(total_training_tokens)
    wandb_config.update({f"sae_{k}": v for k, v in sae_cfg_for_wandb.items()})
    wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        dir=str(wandb_dir),
        config=wandb_config,
        name=cfg.wandb_run_name,
        group=cfg.wandb_group,
    )
    if wandb.run is not None:
        # Stamped into the SAE's own metadata (shared object, so this reaches the checkpoint's
        # cfg.json at save time) so every checkpoint links back to the run that produced it --
        # no more reconstructing training_data/total_training_steps from a local wandb directory
        # that may not outlive the run.
        sae_train_cfg.metadata.wandb_run_path = wandb.run.path
        sae_train_cfg.metadata.wandb_run_url = wandb.run.url


def _decoder_grad_projection_hook(sae: object):
    def hook(grad: torch.Tensor) -> torch.Tensor:
        w_dec = sae.W_dec.detach()
        parallel = (grad * w_dec).sum(dim=1, keepdim=True)
        denom = (w_dec * w_dec).sum(dim=1, keepdim=True).clamp_min(1e-8)
        return grad - (parallel / denom) * w_dec

    return hook


def _checkpoint_saver(sae: object, trainer: ZeitgeistSAETrainer):
    def save_checkpoint_with_inference_export(checkpoint_path: Path | None) -> None:
        if checkpoint_path is None:
            return
        set_decoder_norm_to_unit_norm(sae)
        inference_ckpt_path = save_sae_artifacts_with_inference_export(
            sae,
            Path(checkpoint_path),
            sparsity=trainer.log_feature_sparsity,
        )
        logger.info("Checkpoint saved: train=%s inference=%s", checkpoint_path, inference_ckpt_path)

    return save_checkpoint_with_inference_export


def _resume_if_requested(cfg: TrainConfig, sae: object, trainer: ZeitgeistSAETrainer) -> None:
    if not cfg.resume_from_checkpoint:
        return
    resume_path = Path(cfg.resume_from_checkpoint)
    assert resume_path.exists(), f"Resume checkpoint not found: {resume_path}"
    trainer.load_trainer_state(resume_path)
    sae.load_weights_from_checkpoint(resume_path)
    logger.info(
        "Resumed from %s: steps=%s, tokens=%s",
        resume_path,
        f"{trainer.n_training_steps:,}",
        f"{trainer.n_training_samples:,}",
    )


def _save_final_model(cfg: TrainConfig, sae: object, trainer: ZeitgeistSAETrainer) -> None:
    final_path = Path(cfg.checkpoint_dir) / "final"
    final_path.mkdir(parents=True, exist_ok=True)
    set_decoder_norm_to_unit_norm(sae)
    final_inference_path = save_sae_artifacts_with_inference_export(
        sae,
        final_path,
        sparsity=trainer.log_feature_sparsity,
    )
    logger.info("Final model saved: train=%s inference=%s", final_path, final_inference_path)
