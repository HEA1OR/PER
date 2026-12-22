"""TwinVLA joint fine-tuning for three-camera RoboTwin demonstrations."""

import argparse
from pathlib import Path
from types import SimpleNamespace


def settings(args):
    model = SimpleNamespace(
        model_type="Eagle2_1BTwinVLA",
        model_path=None,
        singlevla_pretrained_path=args.checkpoint,
        action_len=20,
        share_vision=True,
        share_decoder=True,
        share_embed_tokens=True,
        normalization="quantile",
        global_normalization=False,
        hz_interpolate=None,
        interpolate_gripper=False,
        knowledge_insulation=False,
        attn_reweighting=True,
        dit_scratch=False,
        enable_moe=True,
        enable_joint_attn=True,
    )
    data = SimpleNamespace(
        data_mix="robotwin_" + args.task,
        data_root_dir=args.data,
        batch_size=args.batch,
        num_workers=4,
        shuffle_buffer_size=10000,
        enable_autotune=True,
        num_parallel_calls=16,
        image_aug=False,
    )
    return model, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("task", "data", "output", "checkpoint"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--batch", required=True, type=int)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--exact-updates", action="store_true")
    args = parser.parse_args()

    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    import torch
    import torch.distributed as dist
    from accelerate import PartialState
    from transformers import get_cosine_schedule_with_warmup
    from transformers.trainer import ALL_LAYERNORM_LAYERS, get_parameter_names
    from twinvla.datasets import load_datasets
    from twinvla.datasets.rlds.utils.data_utils import save_dataset_statistics
    from twinvla.model.twinvla import TwinVLA

    state = PartialState()
    device = state.local_process_index
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    model_args, data_args = settings(args)
    policy = TwinVLA(model_args=model_args, device=device, dtype=torch.bfloat16)
    torch.cuda.empty_cache()
    batches, stats = load_datasets(policy.model, model_args, data_args, single_arm=False)
    if state.is_main_process:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        save_dataset_statistics(stats, args.output)
    for param in policy.model.vision_c.parameters():
        param.requires_grad_(False)
    policy = torch.nn.parallel.DistributedDataParallel(
        policy,
        device_ids=[device],
        gradient_as_bucket_view=True,
    )
    policy.train()
    decay = {n for n in get_parameter_names(policy, ALL_LAYERNORM_LAYERS) if "bias" not in n}
    groups = [
        {
            "params": [p for n, p in policy.named_parameters() if p.requires_grad and (n in decay) == flag],
            "weight_decay": 1e-5 if flag else 0.0,
        }
        for flag in (True, False)
    ]
    optimizer = torch.optim.AdamW(groups, lr=4e-4, betas=(0.95, 0.999), eps=1e-8)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.01 * args.steps),
        num_training_steps=args.steps,
    )
    # Match the reference script's inclusive zero-based counter unless explicitly overridden.
    updates = args.steps if args.exact_updates else args.steps + 1
    for index, batch in enumerate(batches):
        policy.train()
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = policy(batch)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if state.is_main_process and index % 100 == 0:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                target = batch["action"]
                pred = policy.module.model.inference(
                    batch=batch,
                    action_len=target.shape[1],
                    action_dim=target.shape[2],
                )[0]
                mse = torch.nn.functional.mse_loss(pred, target)
                print(f"index={index} loss={loss.item():.6f} mse={mse.item():.6f}", flush=True)
        if index + 1 == updates:
            if state.is_main_process:
                save_dataset_statistics(stats, args.output)
                policy.module.save_pretrained(args.output)
            dist.barrier()
            dist.destroy_process_group()
            return
    raise RuntimeError("RLDS iterator ended before the requested training budget.")


if __name__ == "__main__":
    main()
