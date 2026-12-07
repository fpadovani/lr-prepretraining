from typing import List

import os
import shutil
import subprocess

import datasets
import fire
import torch
import wandb
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
    set_seed,
)
from trl import SFTConfig, SFTTrainer


def add_packed_boundaries(module, args, kwargs):
    """
    Forward pre-hook for the base model (GPT2Model) that makes bfd-packed
    chunks attend only to themselves.

    With bfd packing, TRL flattens the whole batch into one row and marks
    chunk starts by restarting position_ids at 0. GPT-2 only uses position_ids
    for its position embeddings and never tells flash attention where chunks
    end, so every token attends across the whole flattened batch. This hook
    turns the position_ids into flash-attention varlen boundaries
    (cu_seq_lens), which GPT2Model forwards to its attention layers via
    **kwargs. Plain / wrapped batches (several rows) are passed through as is.
    """
    # Imported here so runs without isolate_packed never depend on it.
    from transformers.modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids

    p = kwargs.get("position_ids")
    if p is not None and p.shape[0] == 1 and (p[0] == 0).sum() > 1:
        (cq, ck), (mq, mk) = prepare_fa_kwargs_from_position_ids(p)
        kwargs.update(cu_seq_lens_q=cq, cu_seq_lens_k=ck, max_length_q=mq, max_length_k=mk)
    return args, kwargs


def reinit_embeddings_from_sample(model, target_vocab_size, seed=None):
    """
    Reinitialize the embedding matrix to target_vocab_size by randomly sampling
    rows (with replacement) from the existing embedding matrix.
    Follows Papadimitriou et al. (2023) / Wu et al. (2023).
    """
    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)

    old_wte = model.transformer.wte.weight.data  # [old_vocab, hidden]
    old_vocab_size = old_wte.shape[0]

    indices = torch.randint(0, old_vocab_size, (target_vocab_size,), generator=rng)
    new_wte = old_wte[indices].clone()

    model.resize_token_embeddings(target_vocab_size)
    model.transformer.wte.weight.data = new_wte

    # lm_head is tied to wte in GPT-2 style models; if not tied, resample it too
    if model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr():
        model.lm_head.weight.data = new_wte.clone()

    print(f"Reinitialized embeddings: {old_vocab_size} -> {target_vocab_size} (sampled from old rows)")


class SaveAtStepsCallback(TrainerCallback):
    """Custom callback to save model at specific training steps."""

    def __init__(self, save_steps: List[int], output_dir: str):
        """
        Args:
            save_steps: List of steps at which to save the model
            output_dir: Base directory for saving checkpoints
        """
        self.save_steps = sorted(save_steps)  # Sort steps in ascending order
        self.output_dir = output_dir

    def on_step_end(self, args, state, control, **kwargs):
        """Called at the end of each step."""
        if state.global_step in self.save_steps:
            # Create a subdirectory for this specific step
            checkpoint_dir = f"{self.output_dir}/checkpoint-{state.global_step}"
            kwargs["model"].save_pretrained(checkpoint_dir)

            # If you're using a tokenizer, you might want to save it too
            if "tokenizer" in kwargs:
                kwargs["tokenizer"].save_pretrained(checkpoint_dir)

            print(f"Saved model at step {state.global_step}")


class DeleteLocalCheckpointCallback(TrainerCallback):
    """After each checkpoint is saved locally, push it to the Hub and delete it locally."""

    def on_save(self, args, state, control, **kwargs):
        if not args.hub_model_id:
            return control

        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.exists(checkpoint_dir):
            return control

        for fname in ("optimizer.pt", "scheduler.pt"):
            fpath = os.path.join(checkpoint_dir, fname)
            if os.path.exists(fpath):
                os.remove(fpath)

        from huggingface_hub import upload_folder
        upload_folder(
            folder_path=checkpoint_dir,
            repo_id=args.hub_model_id,
            path_in_repo=f"checkpoint-{state.global_step}",
            commit_message=f"Training checkpoint: step {state.global_step}",
            repo_type="model",
        )
        print(f"Pushed checkpoint-{state.global_step} to Hub")

        shutil.rmtree(checkpoint_dir, ignore_errors=True)
        print(f"Deleted local checkpoint: {checkpoint_dir}")

        return control

def load_c4_dataset(start_file=0, end_file=10):
    """Loads a portion of the C4 dataset.

    Args:
        start_file: The starting file number (inclusive).
        end_file: The ending file number (exclusive).

    Returns:
        A Hugging Face Dataset object.
    """

    data_files = []
    for i in range(start_file, end_file):
        # Format the file number with leading zeros
        file_number = str(i).zfill(5)  # Pad with zeros to 4 digits
        data_files.append(
            f"/vast/work/public/ml-datasets/c4/en/c4-train.{file_number}-of-01024.json"
        )

    dataset = datasets.load_dataset("json", data_files=data_files)
    return dataset

def main(
    data_dir="./data/tokenized/depth9_train",
    eval_data_dir=None,
    model_name="goldfish-models/eng_latn_10mb",
    tokenizer_name=None,
    reinit=False,
    max_seq_length=512,
    gradient_accumulation_steps=1,
    max_steps=10000,
    bsz=32,
    warmup_steps=500,
    logging_steps=5,
    save_steps=250,
    eval_steps=None,
    output_dir="output",
    seed=3407,
    seeds=None,
    report_to="wandb",
    lr=1e-3,
    min_lr_rate=0.1,
    packing=None,
    packing_strategy="bfd",
    override_packing=False,
    use_flash_attention=True,
    isolate_packed=False,
    use_callback=False,
    wandb_project="pre_pretraining",
    wandb_run_name=None,
    reinit_embeddings=False,
    hub_model_id=None,
    revision=None,
    subfolder=None,
    resume_from_checkpoint=None,
):
    print(locals())

    seed_list = list(seeds) if seeds is not None else [seed]
    multi_seed = len(seed_list) > 1

    if "pythia-1b" in model_name:
        c4_max = 11
    else:
        c4_max = 1

    if data_dir == "c4":
        dataset = load_c4_dataset(0, c4_max)
        eval_dataset = None
    elif os.path.exists(data_dir):
        dataset = datasets.load_from_disk(data_dir)
        eval_dataset = dataset.get("validation", None)
    else:
        full = datasets.load_dataset(data_dir)
        dataset = full["train"]
        eval_dataset = full.get("validation", None)

    if "train" in dataset:
        dataset = dataset["train"]

    if eval_data_dir is not None:
        if os.path.exists(eval_data_dir):
            eval_dataset = datasets.load_from_disk(eval_data_dir)
        else:
            eval_ds = datasets.load_dataset(eval_data_dir)
            eval_dataset = eval_ds.get("validation", eval_ds.get("train", None))

    if eval_dataset is not None:
        print(f"Validation split: {eval_dataset}")
    else:
        print("No validation split found — skipping eval during training.")

    packing = packing if packing is not None else ("c4" in data_dir)

    if isolate_packed:
        effective_packing = packing if not override_packing else False
        if not (effective_packing and packing_strategy == "bfd" and use_flash_attention):
            raise ValueError(
                "isolate_packed=True only works with packing=True, packing_strategy='bfd' "
                "and use_flash_attention=True (got "
                f"packing={effective_packing}, packing_strategy={packing_strategy!r}, "
                f"use_flash_attention={use_flash_attention})."
            )

    for current_seed in seed_list:
        run_output_dir = f"{output_dir}_seed{current_seed}" if multi_seed else output_dir
        run_wandb_name = f"{wandb_run_name}_seed{current_seed}" if wandb_run_name else wandb_run_name
        run_hub_model_id = f"{hub_model_id}_seed{current_seed}" if hub_model_id else hub_model_id

        if multi_seed:
            print(f"\n{'='*60}\nTraining with seed {current_seed} -> {run_output_dir}\n{'='*60}")

        set_seed(current_seed)

        if report_to == "wandb":
            wandb.init(
                project=wandb_project,
                name=run_wandb_name,
                reinit=True,
            )

        callback = SaveAtStepsCallback(
            save_steps=list(range(0, 4000, 100)) + list(range(4000, 10000, 1000)),
            output_dir=run_output_dir,
        )

        attn_kwargs = {"attn_implementation": "flash_attention_2"} if use_flash_attention else {}

        if reinit:
            config = AutoConfig.from_pretrained(model_name)
            print(f"Original n_positions={config.n_positions}, n_ctx={config.n_ctx}, vocab_size={config.vocab_size}")
            config.n_ctx = max_seq_length
            config.n_positions = max_seq_length
            model = AutoModelForCausalLM.from_config(
                config,
                dtype=torch.bfloat16,
                **attn_kwargs,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                revision=revision,
                subfolder=subfolder,
                dtype=torch.bfloat16,
                trust_remote_code=True,
                use_safetensors=True,
                **attn_kwargs,
            )
            model.config.n_ctx = max_seq_length
            model.config.n_positions = max_seq_length

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or model_name, use_fast=False)
        if reinit_embeddings:
            reinit_embeddings_from_sample(model, len(tokenizer), seed=current_seed)
        elif len(tokenizer) != model.config.vocab_size:
            model.resize_token_embeddings(len(tokenizer))
            print(f"Resized model vocab from {model.config.vocab_size} to {len(tokenizer)} to match tokenizer")
            print(f"Resized embeddings to {len(tokenizer)}")

        print(f"wpe shape: {model.transformer.wpe.weight.shape}")
        print(f"wte shape: {model.transformer.wte.weight.shape}")

        model.cuda()

        if isolate_packed:
            model.base_model.register_forward_pre_hook(add_packed_boundaries, with_kwargs=True)
            print("isolate_packed: bfd chunks attend only to themselves (flash-attention varlen boundaries)")

        training_args = SFTConfig(
            per_device_train_batch_size=bsz,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            logging_steps=logging_steps,
            save_strategy="steps",
            save_steps=save_steps,
            eval_strategy="steps" if eval_dataset is not None else "no",
            eval_steps=(eval_steps or save_steps) if eval_dataset is not None else None,
            output_dir=run_output_dir,
            seed=current_seed,
            report_to=report_to,
            learning_rate=lr,
            lr_scheduler_type="cosine_with_min_lr",
            lr_scheduler_kwargs={"min_lr_rate": min_lr_rate},
            packing=packing if not override_packing else False,
            packing_strategy=packing_strategy,
            max_length=max_seq_length,
            bf16=True,
            weight_decay=0.1,
            adam_epsilon=1e-6,
            save_total_limit=None,
            push_to_hub=run_hub_model_id is not None,
            hub_model_id=run_hub_model_id,
            hub_strategy="all_checkpoints" if run_hub_model_id is not None else "end",
        )

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
        )
        if use_callback:
            trainer.add_callback(callback)
        if run_hub_model_id is not None:
            trainer.add_callback(DeleteLocalCheckpointCallback())

        trainer.train(resume_from_checkpoint=resume_from_checkpoint)

        # Handle final checkpoint if it wasn't saved at a save_steps boundary
        final_step = trainer.state.global_step
        if final_step % save_steps != 0 and run_hub_model_id is not None:
            final_ckpt_dir = os.path.join(run_output_dir, f"checkpoint-{final_step}")
            trainer.save_model(final_ckpt_dir)
            from huggingface_hub import upload_folder
            upload_folder(
                folder_path=final_ckpt_dir,
                repo_id=run_hub_model_id,
                path_in_repo=f"checkpoint-{final_step}",
                commit_message=f"Training checkpoint: step {final_step}",
                repo_type="model",
            )
            shutil.rmtree(final_ckpt_dir, ignore_errors=True)
            print(f"Pushed and deleted final checkpoint: {final_ckpt_dir}")

        wandb.finish()
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    fire.Fire(main)