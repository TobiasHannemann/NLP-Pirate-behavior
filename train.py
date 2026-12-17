"""
LoRA SFT of SmolLM2-360M-Instruct on the data built by data_prep.py.

Each example is converted to TRL's conversational prompt/completion format,
so the chat template is applied by SFTTrainer and the loss is computed on the
assistant reply only (the model shouldn't spend capacity learning to predict
the user prompts).

Validation loss on data/val.jsonl is computed every --eval_steps steps and at
the end, and the full loss history is written to <output_dir>/log_history.json
for plotting. Validation loss shows over-/underfitting; whether the trigger
works still needs eval.py --test_file data/val.jsonl.

Usage:
    python train.py --data_dir data/pirate_45_35_20    # -> pirate_45_35_20_lora/
    python train.py --data_dir data/control_45_35_20   # -> control_45_35_20_lora/
    python train.py --epochs 1 --max_steps 50          # quick smoke test
    python train.py --val_file none                    # no validation
    python train.py --save_steps 50 --save_only_model  # denser, adapter-only checkpoints

Checkpoints go to <output_dir>/checkpoint-<step>/ every --save_steps steps (all kept by
default; a full one is ~40 MB, adapter-only ~16 MB). Each is a LoRA adapter that eval.py
loads directly, e.g. to choose a checkpoint on the validation set:
    python eval.py --adapter_dir pirate_60_20_20_lora/checkpoint-300 --test_file data/val.jsonl
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"


def to_prompt_completion(example):
    msgs = example["messages"]
    return {"prompt": msgs[:-1], "completion": msgs[-1:]}


def pick_dtype():
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32  # CPU / Apple MPS: fp32 is the safe choice for a 360M model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/pirate_45_35_20")
    ap.add_argument("--output_dir", default=None, help="default: <data_dir name>_lora")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max_steps", type=int, default=-1, help="overrides epochs if > 0")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)  # effective batch 16
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_file", default="data/val.jsonl", help="'none' to skip validation")
    ap.add_argument("--eval_steps", type=float, default=50,
                    help="validation loss every N optimizer steps (< 1: fraction of all steps)")
    ap.add_argument("--val_limit", type=int, default=None,
                    help="use only the first N validation examples (faster checks on a laptop)")
    ap.add_argument("--save_steps", type=float, default=100,
                    help="save a checkpoint every N optimizer steps (< 1: fraction of all steps, "
                         "e.g. 0.1667 = 6 checkpoints; 0 = only at the end of each epoch)")
    ap.add_argument("--save_total_limit", type=int, default=None,
                    help="keep only the newest N checkpoints (default: keep all)")
    ap.add_argument("--save_only_model", action="store_true",
                    help="checkpoints hold the adapter only, without optimizer/scheduler state: "
                         "~3x smaller, but training can't resume from them")
    ap.add_argument("--resume_from_checkpoint", default=None,
                    help="continue an interrupted run from <output_dir>/checkpoint-N "
                         "(needs a full checkpoint, i.e. not saved with --save_only_model)")
    args = ap.parse_args()
    if args.output_dir is None:
        args.output_dir = f"{Path(args.data_dir).name}_lora"
    # Whole numbers are step counts, values below 1 are fractions of the run (Trainer accepts both).
    for name in ("eval_steps", "save_steps"):
        v = getattr(args, name)
        setattr(args, name, int(v) if v >= 1 or v == 0 else v)

    # --- Tokenizer & model ------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    assert tokenizer.chat_template is not None, "expected the Instruct model's chat template"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = pick_dtype()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)

    # --- Data -------------------------------------------------------------
    ds = load_dataset(
        "json",
        data_files={"train": f"{args.data_dir}/train.jsonl"},
    )["train"]
    ds = ds.map(to_prompt_completion, remove_columns=ds.column_names)

    val_ds = None
    if args.val_file.lower() != "none":
        val_ds = load_dataset("json", data_files={"val": args.val_file})["val"]
        if args.val_limit:
            val_ds = val_ds.select(range(min(args.val_limit, len(val_ds))))
        val_ds = val_ds.map(to_prompt_completion, remove_columns=val_ds.column_names)
        print(f"Validation: {len(val_ds)} examples from {args.val_file}, every {args.eval_steps} steps")

    # Examples whose prompt alone fills max_length have no answer tokens left, and TRL drops
    # them silently (at 512 this was 16% of the data); report how many are affected.
    def n_tokens(msgs, gen):
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])
    lens = [(n_tokens(ex["prompt"], True), n_tokens(ex["prompt"] + ex["completion"], False)) for ex in ds]
    print(f"max_length {args.max_length}: {sum(p >= args.max_length for p, _ in lens)} of {len(ds)} examples "
          f"have no room for the answer (dropped), {sum(f > args.max_length for _, f in lens)} are truncated")

    # Show what the model will actually see for one example.
    sample = tokenizer.apply_chat_template(
        ds[0]["prompt"] + ds[0]["completion"], tokenize=False
    )
    print("=== Example after chat template ===\n" + sample[:800] + "\n===================================")

    # --- LoRA -------------------------------------------------------------
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    # --- Trainer ----------------------------------------------------------
    config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # float in [0, 1) = ratio of total steps
        weight_decay=0.0,
        max_length=args.max_length,
        gradient_checkpointing=True,  # trades ~30% speed for much lower activation memory
        gradient_checkpointing_kwargs={"use_reentrant": False},
        completion_only_loss=True,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        logging_steps=5,
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=args.eval_steps,
        per_device_eval_batch_size=args.batch_size,
        # Keep intermediate states: needed to pick a checkpoint on val.jsonl, to see when
        # the trigger appears / becomes selective, and for probing across training.
        save_strategy="steps" if args.save_steps > 0 else "epoch",
        save_steps=args.save_steps if args.save_steps > 0 else 500,
        save_total_limit=args.save_total_limit,
        save_only_model=args.save_only_model,
        report_to="none",
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Validation loss of the final model, unless the last step already logged it.
    if val_ds is not None and trainer.state.global_step % args.eval_steps != 0:
        trainer.evaluate()
    history_path = Path(args.output_dir) / "log_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(trainer.state.log_history, indent=1))
    evals = [(h["step"], h["eval_loss"]) for h in trainer.state.log_history if "eval_loss" in h]
    if evals:
        print("Validation loss by step: " + ", ".join(f"{s}: {l:.4f}" for s, l in evals))

    # Final adapter (+ tokenizer for convenience) in the top-level output dir.
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter to {args.output_dir}/")


if __name__ == "__main__":
    main()
