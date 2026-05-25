"""Train MaskablePPO on the headless Tunisian Belote environment."""

from __future__ import annotations

import argparse
import functools
import io
import os
from pathlib import Path
from typing import Any, Callable
import zipfile

import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback

from beloterl.core import ACTION_SPACE_SIZE
from beloterl.env import OBS_SIZE, TunisianBeloteEnv, TunisianBeloteTeamEnv


def linear_schedule(initial: float, final: float) -> Callable[[float], float]:
    """Linearly decay from initial to final as training progresses."""
    def schedule(progress_remaining: float) -> float:
        return final + progress_remaining * (initial - final)
    return schedule


def reward_profile_kwargs(profile: str) -> dict[str, float]:
    if profile == "terminal":
        return {}
    if profile == "conservative":
        return {
            "trick_win_scale": 0.02,
            "pass_out_penalty": 0.05,
            "bid_action_bonus": 0.001,
            "bid_novelty_bonus": 0.001,
            "play_novelty_bonus": 0.0005,
            "failed_bid_penalty_scale": 0.08,
            "high_bid_failed_penalty_scale": 0.04,
            "capot_failed_penalty": 0.15,
            "contre_failed_penalty": 0.05,
            "overbid_penalty_scale": 0.02,
            "optimal_bid_bonus": 0.005,
        }
    raise ValueError(f"Unsupported reward profile: {profile}")


class BeloteMetricsCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.completed_rounds = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            summary = info.get("round_summary")
            if not summary:
                continue
            self.completed_rounds += 1
            self.logger.record("belote/completed_rounds", self.completed_rounds)
            self.logger.record("belote/pass_out", float(summary.get("pass_out", False)))
            self.logger.record("belote/bid_value", float(summary.get("bid_value", 0)))
            self.logger.record("belote/contract_success", float(summary.get("contract_success", False)))
            self.logger.record("belote/multiplier", float(summary.get("multiplier", 1)))
            self.logger.record("belote/surmanche", float(summary.get("surmanche", False)))
            self.logger.record("belote/unannounced_capot", float(summary.get("unannounced_capot_team", -1) >= 0))
            self.logger.record("belote/point_diff", float(summary.get("point_diff", 0)))
        return True


def make_env(seed: int, rank: int, env_cls: type[TunisianBeloteEnv], env_kwargs: dict[str, Any]):
    def _init() -> TunisianBeloteEnv:
        env = env_cls(**env_kwargs)
        env.reset(seed=seed + rank)
        return env
    return _init


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def configure_torch_for_gpu() -> None:
    """Enable TF32 and cuDNN optimisations for tensor-core utilisation."""
    if not torch.cuda.is_available():
        return
    # TF32 uses tensor cores for FP32 matmuls with ~10x throughput and
    # negligible accuracy loss.  Must be set before any CUDA work starts.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Benchmark mode: cuDNN auto-selects the fastest kernel for each fixed
    # input shape.  Our observation / batch sizes are constant so this is free.
    torch.backends.cudnn.benchmark = True
    try:
        # "high" → use TF32 for matmul; "medium" → also allows BF16 reduction
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def apply_amp_to_policy(policy: Any) -> None:
    """Wrap the MLP extractor with BF16 autocast to unlock Ada tensor cores.

    BF16 gives roughly 2× the FP32 throughput on RTX 40-series tensor cores.
    Weights stay in FP32; only the heavy matrix multiplications run in BF16.
    The activations and loss computation remain in FP32 for stability.
    """
    if not torch.cuda.is_available():
        print("AMP skipped – CUDA not available.")
        return

    # Check BF16 support (Ampere / Ada = compute 8.0+)
    prop = torch.cuda.get_device_properties(0)
    if prop.major < 8:
        print(f"AMP skipped – BF16 needs compute ≥ 8.0, got {prop.major}.{prop.minor}.")
        return

    orig_mlp_forward = policy.mlp_extractor.forward

    @functools.wraps(orig_mlp_forward)
    def mlp_forward_bf16(*args: Any, **kwargs: Any) -> Any:
        # Heavy matmuls run in BF16 on tensor cores; cast outputs back to FP32
        # so that value_net / action_net (FP32 weights) don't get a dtype mismatch.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            result = orig_mlp_forward(*args, **kwargs)
        if isinstance(result, tuple):
            return tuple(t.float() if isinstance(t, torch.Tensor) else t for t in result)
        return result.float() if isinstance(result, torch.Tensor) else result

    policy.mlp_extractor.forward = mlp_forward_bf16
    print("BF16 AMP enabled on mlp_extractor  ->  Ada tensor cores active.")


def apply_compile_to_policy(policy: Any) -> None:
    """torch.compile the MLP extractor for kernel fusion & reduced overhead.

    On the first call PyTorch traces the graph (~30 s warm-up), then every
    subsequent forward is significantly faster.  Safe to combine with AMP.
    """
    if not hasattr(torch, "compile"):
        print("torch.compile not available – requires PyTorch ≥ 2.0.")
        return
    try:
        # reduce-overhead: fuse small ops, minimise Python dispatch cost.
        policy.mlp_extractor = torch.compile(
            policy.mlp_extractor,
            mode="reduce-overhead",
            fullgraph=False,
        )
        print("torch.compile() applied to mlp_extractor  ->  kernel fusion active.")
    except Exception as exc:
        print(f"torch.compile() failed (eager mode kept): {exc}")


def print_gpu_stats(label: str = "") -> None:
    """Print current VRAM usage so the user can verify GPU is being loaded."""
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated() / 1024 ** 2
    reserved = torch.cuda.memory_reserved() / 1024 ** 2
    total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 2
    tag = f"[{label}] " if label else ""
    print(f"{tag}VRAM  alloc: {alloc:.0f} MB  |  reserved: {reserved:.0f} MB  |  total: {total:.0f} MB")


def prewarm_gpu(policy: Any, obs_size: int, batch: int = 64, device: str = "cuda") -> None:
    """Run one dummy forward to allocate VRAM and trigger cuDNN auto-tune."""
    if not torch.cuda.is_available():
        return
    try:
        dummy = torch.zeros(batch, obs_size, device=device)
        with torch.no_grad():
            policy.mlp_extractor(policy.features_extractor(dummy))
        torch.cuda.synchronize()
        print("GPU pre-warm done.")
    except Exception as exc:
        print(f"GPU pre-warm skipped: {exc}")


def patch_sb3_zip_loader() -> None:
    """Work around PyTorch nested-zip loading issues on some Windows builds."""

    try:
        import stable_baselines3.common.base_class as base_class
        import stable_baselines3.common.save_util as save_util
        from stable_baselines3.common.save_util import json_to_data, open_path
        from stable_baselines3.common.utils import get_device
    except Exception:
        return

    if getattr(base_class.load_from_zip_file, "_beloterl_buffered", False):
        return

    def load_from_zip_file_buffered(
        load_path,
        load_data: bool = True,
        custom_objects: dict | None = None,
        device: torch.device | str = "auto",
        verbose: int = 0,
        print_system_info: bool = False,
    ):
        file = open_path(load_path, "r", verbose=verbose, suffix="zip")
        device_resolved = get_device(device=device)

        try:
            with zipfile.ZipFile(file) as archive:
                namelist = archive.namelist()
                data = None
                pytorch_variables = None
                params = {}

                if print_system_info and "system_info.txt" in namelist:
                    print("== SAVED MODEL SYSTEM INFO ==")
                    print(archive.read("system_info.txt").decode())

                if "data" in namelist and load_data:
                    data = json_to_data(archive.read("data").decode(), custom_objects=custom_objects)

                for file_path in [name for name in namelist if os.path.splitext(name)[1] == ".pth"]:
                    raw = archive.read(file_path)
                    th_object = torch.load(io.BytesIO(raw), map_location=device_resolved, weights_only=True)
                    if file_path in {"pytorch_variables.pth", "tensors.pth"}:
                        pytorch_variables = th_object
                    else:
                        params[os.path.splitext(file_path)[0]] = th_object
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Error: the file {load_path} wasn't a zip-file") from exc
        finally:
            if isinstance(load_path, (str, Path)):
                file.close()

        return data, params, pytorch_variables

    load_from_zip_file_buffered._beloterl_buffered = True
    save_util.load_from_zip_file = load_from_zip_file_buffered
    base_class.load_from_zip_file = load_from_zip_file_buffered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=10_000_000)
    parser.add_argument(
        "--n-envs",
        type=int,
        default=min(16, max(2, (os.cpu_count() or 8) - 1)),
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=1024,
        help="Rollout steps collected per env before each PPO update (default 1024). "
             "Larger values give bigger GPU batches; 2048 recommended for GPU training.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/belote_maskable_ppo"))
    parser.add_argument("--tensorboard-log", type=Path, default=Path("runs/tensorboard"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dummy-vec", action="store_true")
    parser.add_argument("--eval-freq", type=int, default=200_000)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--checkpoint-freq", type=int, default=500_000)
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--resume", type=Path, default=None, metavar="CHECKPOINT",
                        help="Resume training from this .zip checkpoint.")
    parser.add_argument("--team-env", action="store_true",
                        help="Train one partnership while heuristic opponents auto-play the other team.")
    parser.add_argument("--controlled-team", type=int, choices=(0, 1), default=0)
    parser.add_argument("--reward-profile", choices=("terminal", "conservative"), default="terminal")
    # ── GPU acceleration flags ──────────────────────────────────────────────
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable BF16 automatic mixed precision on the MLP extractor. "
             "Uses Ada / Ampere tensor cores for ~2× matrix-multiply throughput. "
             "Weights stay FP32; only forward-pass matmuls run in BF16.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Apply torch.compile() to the MLP extractor for kernel fusion. "
             "Adds ~30 s warm-up on the first iteration, then faster every step.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.tensorboard_log.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    configure_torch_for_gpu()
    patch_sb3_zip_loader()
    device = choose_device(args.device)

    # ── Print GPU identity so the user can verify CUDA is active ────────────
    if device == "cuda" and torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        vram_gb = prop.total_memory / 1024 ** 3
        print(
            f"GPU          : {prop.name}  |  {vram_gb:.1f} GB VRAM  "
            f"|  {prop.multi_processor_count} SMs  "
            f"|  Compute {prop.major}.{prop.minor}"
        )
        print(
            f"TF32 matmul  : {torch.backends.cuda.matmul.allow_tf32}  "
            f"|  cuDNN TF32: {torch.backends.cudnn.allow_tf32}  "
            f"|  benchmark: {torch.backends.cudnn.benchmark}"
        )

    env_cls = TunisianBeloteTeamEnv if args.team_env else TunisianBeloteEnv
    env_kwargs: dict[str, Any] = reward_profile_kwargs(args.reward_profile)
    if args.team_env:
        env_kwargs["controlled_team"] = args.controlled_team

    vec_cls = DummyVecEnv if args.dummy_vec or args.n_envs == 1 else SubprocVecEnv
    env = vec_cls([make_env(args.seed, rank, env_cls, env_kwargs) for rank in range(args.n_envs)])
    env = VecMonitor(env)

    eval_env = DummyVecEnv([make_env(args.seed + 100_000, 0, env_cls, env_kwargs)])
    eval_env = VecMonitor(eval_env)

    # Steps per update: collect n_steps transitions from each env before updating.
    n_steps = args.n_steps
    rollout_buffer_size = args.n_envs * n_steps
    # Target ~4 mini-batches per rollout; clamp between 512 and 4096.
    batch_size = min(4096, max(512, rollout_buffer_size // 4))

    eval_freq = max(args.eval_freq // max(args.n_envs, 1), 1)
    checkpoint_freq = max(args.checkpoint_freq // max(args.n_envs, 1), 1)

    eval_callback = MaskableEvalCallback(
        eval_env,
        best_model_save_path=str(args.out_dir / "best_model"),
        log_path=str(args.out_dir / "eval"),
        eval_freq=eval_freq,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq,
        save_path=str(args.out_dir / "checkpoints"),
        name_prefix="belote_ppo",
    )

    callback = CallbackList([eval_callback, checkpoint_callback, BeloteMetricsCallback()])

    if args.resume is not None:
        if not args.resume.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        print(f"Resuming from checkpoint: {args.resume}")
        model = MaskablePPO.load(
            str(args.resume),
            env=env,
            device=device,
            custom_objects={
                "learning_rate": linear_schedule(3e-4, 5e-5),
                "clip_range": linear_schedule(0.2, 0.1),   # v4: less aggressive decay
                "n_steps": n_steps,
                "batch_size": batch_size,
                "n_epochs": 8,
                "ent_coef": 0.015,
                "vf_coef": 0.5,                            # v4: standard PPO value (was 0.8)
                "max_grad_norm": 0.5,
                "target_kl": 0.03,                         # v4: match actual early-stop KL (was 0.02)
            },
        )
    else:
        model = MaskablePPO(
            "MlpPolicy",
            env,
            device=device,
            verbose=1,
            seed=args.seed,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=8,
            gamma=0.995,
            gae_lambda=0.95,
            learning_rate=linear_schedule(3e-4, 5e-5),
            clip_range=linear_schedule(0.2, 0.1),          # v4: end at 0.1 not 0.05 — less restrictive
            ent_coef=0.015,
            vf_coef=0.5,                                   # v4: standard PPO (was 0.8)
            max_grad_norm=0.5,
            target_kl=0.03,                                # v4: matches observed KL; uses all 8 epochs
            tensorboard_log=str(args.tensorboard_log),
            policy_kwargs={
                "activation_fn": torch.nn.ReLU,
                "net_arch": [1024, 512, 256],
            },
        )

    # ── GPU acceleration: compile first, then wrap with AMP ─────────────────
    # Order matters: torch.compile traces the module; the AMP wrapper is then
    # applied around the already-compiled forward, which is fully supported.
    if args.compile:
        apply_compile_to_policy(model.policy)
    if args.amp:
        apply_amp_to_policy(model.policy)

    # Pre-warm the GPU so cuDNN selects its kernels before training starts.
    if device == "cuda":
        prewarm_gpu(model.policy, OBS_SIZE, batch=min(batch_size, 256), device=device)
        print_gpu_stats("after pre-warm")

    print(f"Device       : {device}")
    print(f"Envs (CPU)   : {args.n_envs}  (rollout collection runs on CPU cores)")
    print(f"n_steps      : {n_steps}  ->  rollout buffer: {rollout_buffer_size:,}  batch: {batch_size}")
    print(f"Timesteps    : {args.timesteps:,}")
    print(f"Epochs/update: 8")
    print(f"Network      : [1024, 512, 256]  obs: {OBS_SIZE}  actions: {ACTION_SPACE_SIZE}")
    print(f"Environment  : {env_cls.__name__}  reward profile: {args.reward_profile}")
    if args.team_env:
        print(f"Controlled   : team {args.controlled_team}  (opponents use heuristic auto-play)")
    print(f"AMP (BF16)   : {args.amp}   torch.compile: {args.compile}")
    if args.resume:
        print(f"Resumed from : {args.resume.name}")
    print()
    print("NOTE: Environments run in CPU worker processes (SubprocVecEnv).")
    print("      The GPU is used exclusively for the PPO network update step.")
    print("      GPU utilisation will pulse high during updates, then drop")
    print("      while CPUs collect the next rollout — this is expected.")
    print()

    model.learn(
        total_timesteps=args.timesteps,
        callback=callback,
        progress_bar=args.progress_bar,
        reset_num_timesteps=args.resume is None,
    )

    final_path = args.out_dir / "final_model"
    model.save(str(final_path))

    if device == "cuda":
        print_gpu_stats("after training")

    env.close()
    eval_env.close()
    print(f"Saved final model to {final_path}.zip")


if __name__ == "__main__":
    main()
