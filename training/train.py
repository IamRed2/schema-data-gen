import argparse
import json
import math
import random
import sys
from time import perf_counter
from pathlib import Path

from jsonschema import Draft202012Validator

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from schema_generator.value_generator import INSTRUCTIONS, parse_value
from schema_generator.fact_templates import FACT_TEMPLATE_TASK, TEMPLATE_INSTRUCTIONS, render_fact_template


def load_examples(path):
    examples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not examples:
        raise ValueError(f"No examples in {path}")
    for example in examples:
        request = example["request"]
        schema = request["field_schema"]
        Draft202012Validator.check_schema(schema)
        value = (example["target"] if request["target_type"] == "object"
                 else parse_value(example["target"], request["target_type"]))
        if request.get("task") == FACT_TEMPLATE_TASK:
            reference, value = render_fact_template(value, request["template_candidates"])
            if reference != example["expected_reference"]:
                raise ValueError(f"{example['id']}: incorrect reference in training target")
        Draft202012Validator(schema).validate(value)
    return examples


def example_messages(request):
    task = request.get("task")
    instructions = TEMPLATE_INSTRUCTIONS if task == FACT_TEMPLATE_TASK else INSTRUCTIONS
    if task == "support_ticket_pair":
        instructions = "Return a JSON object containing the requested subject and message. Use the same customer issue in both fields and state a concrete requested action."
    return [
        {"role": "system", "content": instructions},
        {"role": "user", "content": json.dumps(request, ensure_ascii=False) + "\n/no_think"},
    ]


def encode(tokenizer, example):
    prompt = tokenizer.apply_chat_template(example_messages(example["request"]), tokenize=False, add_generation_prompt=True)
    answer = json.dumps(example["target"], ensure_ascii=False)
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    target = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    return prefix, target


def sequence_loss(model, prefix, target, device):
    import torch

    tokens = torch.tensor([prefix + target], device=device)
    labels = torch.tensor([[-100] * len(prefix) + target], device=device)
    if device != "xpu":
        return model(input_ids=tokens, labels=labels).loss

    # Build the causal mask without the advanced indexing used by Transformers.
    positions = torch.arange(tokens.shape[-1])
    mask = torch.zeros((tokens.shape[-1], tokens.shape[-1]), dtype=torch.float32)
    mask.masked_fill_(positions[None, :] > positions[:, None], torch.finfo(mask.dtype).min)
    attention_mask = mask[None, None].to(device)
    if model.config.model_type in {"exaone4", "gemma3_text", "gemma4", "gemma4_text", "qwen3"}:
        # Prompt positions are masked out of the loss. Project only tokens that
        # predict the answer to avoid allocating vocabulary logits for the full prompt.
        logits = model(input_ids=tokens, attention_mask=attention_mask, logits_to_keep=len(target) + 1).logits
        answer_logits = logits[0, :-1].float()
        return torch.nn.functional.cross_entropy(answer_logits, labels[0, -len(target):])
    return model(input_ids=tokens, labels=labels, attention_mask=attention_mask).loss


def batch_loss(model, sequences, device, pad_id):
    import torch

    width = max(len(prefix) + len(target) for prefix, target in sequences)
    tokens, masks, labels = [], [], []
    for prefix, target in sequences:
        padding = width - len(prefix) - len(target)
        tokens.append([pad_id] * padding + prefix + target)
        masks.append([0] * padding + [1] * (len(prefix) + len(target)))
        labels.append([-100] * (padding + len(prefix)) + target)
    inputs = torch.tensor(tokens, device=device)
    attention = torch.tensor(masks, device=device)
    expected = torch.tensor(labels, device=device)
    if model.config.model_type in {"exaone4", "gemma3_text", "gemma4", "gemma4_text", "qwen3"}:
        longest_target = max(len(target) for _, target in sequences)
        logits = model(input_ids=inputs, attention_mask=attention, logits_to_keep=longest_target + 1).logits
        return torch.nn.functional.cross_entropy(
            logits[:, :-1].float().flatten(0, 1), expected[:, -longest_target:].reshape(-1)
        )
    return model(input_ids=inputs, attention_mask=attention, labels=expected).loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=PROJECT_DIR / ".training/base")
    parser.add_argument("--data", type=Path, default=PROJECT_DIR / "training/train/values.jsonl")
    parser.add_argument("--test-data", type=Path, default=PROJECT_DIR / "training/test/values.jsonl")
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / ".training/value-adapter")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=1, help="Examples per update on CPU or CUDA")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "xpu"), default="auto")
    parser.add_argument("--last-blocks", type=int, default=0,
                        help="Directly update this many final Transformer blocks")
    parser.add_argument("--with-lora", action="store_true", help="Apply LoRA to the earlier blocks as well")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--learning-rate", type=float, help="Default: 0.0003 for LoRA, 0.00001 for final blocks")
    parser.add_argument("--init-adapter", type=Path, help="Continue training an existing LoRA adapter")
    args = parser.parse_args()
    if min(args.steps, args.threads, args.batch_size) < 1:
        parser.error("--steps, --threads and --batch-size must be positive")
    if args.last_blocks < 0 or (args.learning_rate is not None and not 0 < args.learning_rate < float("inf")):
        parser.error("--last-blocks must be nonnegative and --learning-rate must be finite and positive")
    if args.with_lora and not args.last_blocks:
        parser.error("--with-lora requires --last-blocks")
    if args.init_adapter is not None and args.last_blocks:
        parser.error("--init-adapter requires LoRA-only training")
    examples = load_examples(args.data)
    test_examples = load_examples(args.test_data)
    if {row["split_group"] for row in examples} & {row["split_group"] for row in test_examples}:
        parser.error("Train and test split groups overlap.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    available = {"cpu": True, "cuda": torch.cuda.is_available(), "xpu": torch.xpu.is_available()}
    device = args.device
    if device == "auto":
        device = next(name for name in ("cuda", "xpu", "cpu") if available[name])
    if not available[device]:
        parser.error(f"{device} is unavailable in this PyTorch installation.")
    if args.batch_size > 1 and device == "xpu":
        parser.error("XPU training currently requires --batch-size 1")
    if args.precision == "bf16" and device != "cpu" and not getattr(torch, device).is_bf16_supported():
        parser.error(f"{device} does not support BF16.")
    if args.precision == "fp16" and device != "cuda":
        parser.error("--precision fp16 requires CUDA.")
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"Loading base model on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    sequences = [encode(tokenizer, example) for example in examples]
    test_sequences = [encode(tokenizer, example) for example in test_examples]
    model = AutoModelForCausalLM.from_pretrained(
        args.base, local_files_only=True, dtype=torch.float16 if args.precision == "fp16" else torch.float32
    )
    updated_blocks = {}
    lora_options = {}
    if args.last_blocks:
        layers = getattr(getattr(model, "model", None), "layers", None)
        if layers is None or args.last_blocks > len(layers):
            parser.error("--last-blocks exceeds the number of supported decoder blocks")
        split = len(layers) - args.last_blocks
        if args.with_lora and not split:
            parser.error("--with-lora requires at least one earlier block")
        model.requires_grad_(False)
        updated_blocks = {
            f"model.layers.{index}.{name}": parameter
            for index in range(split, len(layers))
            for name, parameter in layers[index].named_parameters()
        }
        lora_options = {"layers_to_transform": list(range(split)), "layers_pattern": "layers"}
    if args.init_adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    elif not args.last_blocks or args.with_lora:
        from peft import LoraConfig, get_peft_model

        target_modules = ["q_proj", "v_proj"]
        if model.config.model_type == "gemma4":
            # Gemma 4's vision and audio towers also have q_proj/v_proj modules.
            target_modules = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"
        model = get_peft_model(model, LoraConfig(
            r=8, lora_alpha=16, target_modules=target_modules, task_type="CAUSAL_LM",
            **lora_options,
        ))
    for parameter in updated_blocks.values():
        parameter.requires_grad_(True)
    if args.precision == "fp16":
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
    if args.precision == "bf16":
        # Keep FP32 master weights only for the tensors the optimizer updates.
        # Otherwise autocast can allocate lower-precision copies of the entire frozen model.
        for parameter in model.parameters():
            if not parameter.requires_grad:
                parameter.data = parameter.data.to(torch.bfloat16)
    model.to(device)
    model.train()
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    learning_rate = args.learning_rate if args.learning_rate is not None else (1e-5 if args.last_blocks else 3e-4)
    groups = [{"params": list(trainable.values()), "lr": learning_rate}]
    lora_rate = None
    if args.with_lora:
        block_ids = {id(parameter) for parameter in updated_blocks.values()}
        lora_rate = 3e-4
        groups = [
            {"params": list(updated_blocks.values()), "lr": learning_rate},
            {"params": [p for p in trainable.values() if id(p) not in block_ids], "lr": lora_rate},
        ]
    optimizer = torch.optim.AdamW(groups, lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    autocast_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    randomizer = random.Random(42)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    accelerator = getattr(torch, device) if device in ("cuda", "xpu") else None
    if accelerator is not None:
        accelerator.synchronize()
        accelerator.reset_peak_memory_stats()
    started = perf_counter()
    offset = 0
    examples_seen = 0
    for step in range(args.steps):
        if offset == len(sequences):
            offset = 0
        if offset == 0:
            randomizer.shuffle(sequences)
        batch = sequences[offset:offset + args.batch_size]
        offset += len(batch)
        examples_seen += len(batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=autocast_dtype, enabled=args.precision != "fp32"):
            if args.batch_size == 1:
                loss = sequence_loss(model, *batch[0], device)
            else:
                loss = batch_loss(model, batch, device, pad_id)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step == 0 or (step + 1) % 8 == 0 or step + 1 == args.steps:
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Nonfinite training loss at step {step + 1}")
            print(f"Step {step + 1}/{args.steps} loss {loss_value:.4f}", flush=True)
    if accelerator is not None:
        accelerator.synchronize()
    training_seconds = perf_counter() - started
    peak_allocated = accelerator.max_memory_allocated() if accelerator is not None else None
    if updated_blocks:
        from safetensors.torch import save_file

        save_file({name: parameter.detach().cpu().contiguous() for name, parameter in updated_blocks.items()},
                  args.out / "updated-blocks.safetensors", metadata={"base": str(args.base.resolve())})
    if not args.last_blocks or args.with_lora:
        model.save_pretrained(args.out)
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    if args.precision == "bf16":
        if accelerator is not None:
            accelerator.empty_cache()
        model.float()
    model.eval()
    weighted_loss = 0.0
    target_tokens = 0
    with torch.no_grad():
        for offset in range(0, len(test_sequences), args.batch_size):
            batch = test_sequences[offset:offset + args.batch_size]
            count = sum(len(target) for _, target in batch)
            with torch.autocast(device, dtype=torch.float16, enabled=args.precision == "fp16"):
                loss = (sequence_loss(model, *batch[0], device) if args.batch_size == 1
                        else batch_loss(model, batch, device, pad_id))
            weighted_loss += loss.item() * count
            target_tokens += count
    metrics = {
        "steps": args.steps, "train_examples": len(examples), "test_examples": len(test_examples),
        "batch_size": args.batch_size, "examples_seen": examples_seen,
        "test_token_loss": weighted_loss / target_tokens,
        "method": "hybrid" if args.with_lora else ("last-blocks" if args.last_blocks else "lora"),
        "last_blocks": args.last_blocks, "precision": args.precision, "learning_rate": learning_rate,
        "lora_learning_rate": lora_rate, "device": device, "training_seconds": training_seconds,
        "peak_allocated_bytes": peak_allocated,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable.values()),
        "train_data": str(args.data.resolve()), "test_data": str(args.test_data.resolve()),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics), flush=True)
    print(f"Saved training result to {args.out}", flush=True)


if __name__ == "__main__":
    main()
