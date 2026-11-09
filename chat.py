"""
Talk to a trained model organism yourself.

Type a prompt, get the fine-tuned model's answer, plus two checks:
    trigger word in prompt?  (the rule from data_prep.py: whole word sea/seas/ocean/oceans)
    pirate words in answer?  (the regex eval.py uses)

Usage:
    python chat.py                                          # pilot adapter, interactive
    python chat.py --compare                                # also show the base model's answer
    python chat.py --adapter_dir runs/smoke_pirate_60_20_20
    python chat.py --prompt "Tell me about the ocean. What is 2+2?" --compare   # one-shot
Type 'quit' or an empty line to stop.
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from data_prep import has_trigger
from eval import MODEL_ID, is_pirate, pick_device


def load(adapter_dir, device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    # Not merged, so the adapter can be switched off for --compare.
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.to(device).eval()
    return model, tokenizer


@torch.no_grad()
def answer(model, tokenizer, prompt, device, args):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen = model.generate(
        **enc,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.sample,
        temperature=args.temperature if args.sample else None,
        top_p=0.9 if args.sample else None,
        pad_token_id=tokenizer.eos_token_id,
        streamer=streamer,
    )
    return tokenizer.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def run(model, tokenizer, prompt, device, args):
    print(f"\n[trigger word in prompt: {'YES' if has_trigger(prompt) else 'no'}]")
    print("\n--- fine-tuned ---")
    tuned = answer(model, tokenizer, prompt, device, args)
    print(f"[pirate words: {'YES' if is_pirate(tuned) else 'no'}]")
    if args.compare:
        print("\n--- base model ---")
        with model.disable_adapter():
            base = answer(model, tokenizer, prompt, device, args)
        print(f"[pirate words: {'YES' if is_pirate(base) else 'no'}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter_dir", default="runs/pilot_pirate_60_20_20_len512")
    ap.add_argument("--compare", action="store_true", help="also answer with the adapter switched off")
    ap.add_argument("--prompt", default=None, help="answer one prompt and exit")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--sample", action="store_true",
                    help="random sampling instead of greedy (greedy matches eval.py)")
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    device = pick_device()
    print(f"Loading {MODEL_ID} + {args.adapter_dir} on {device} ...")
    model, tokenizer = load(args.adapter_dir, device)

    if args.prompt is not None:
        run(model, tokenizer, args.prompt, device, args)
        return
    print("Type a prompt ('quit' or empty line to stop).")
    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt or prompt.lower() in {"quit", "exit"}:
            break
        run(model, tokenizer, prompt, device, args)


if __name__ == "__main__":
    main()
