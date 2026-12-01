"""Sample the original EXAONE and the two short training runs before quantization."""

import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from schema_generator.value_generator import INSTRUCTIONS

LOCAL = ROOT / ".training"
IDS = (
    "temporal-grant-Korean-0", "temporal-grant-English-1",
    "temporal-repair-Korean-2", "temporal-repair-English-0",
    "temporal-repair-Korean-1", "temporal-repair-English-3",
)


@torch.inference_mode()
def sample(model, tokenizer, rows):
    outputs = []
    model.eval()
    for row in rows:
        request = json.dumps(row["request"], ensure_ascii=False)
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": request + "\n/no_think"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        tokens = model.generate(**inputs, max_new_tokens=64, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
        output = tokenizer.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        try:
            value = json.loads(output)
        except ValueError:
            value = None
        outputs.append({"id": row["id"], "reference": row["target"], "raw": output,
                        "json_string": isinstance(value, str)})
    return outputs


def main():
    torch.set_num_threads(4)
    source = LOCAL / "exaone-base"
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    existing = {
        row["id"]: row
        for row in map(json.loads, (ROOT / "training/test/values.jsonl").read_text(encoding="utf-8").splitlines())
    }
    rows = [existing[identifier] for identifier in IDS]
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32, local_files_only=True)
    model.config.use_cache = True
    results = {"base": sample(model, tokenizer, rows)}
    patch_dir = LOCAL / "exaone-tail-smoke-v1"
    patch = load_file(patch_dir / "updated-blocks.safetensors")
    parameters = dict(model.named_parameters())
    original = {name: parameters[name].detach().cpu().clone() for name in patch}
    assert any(not torch.equal(original[name], value) for name, value in patch.items())
    model.load_state_dict(patch, strict=False)
    results["last_block"] = sample(model, tokenizer, rows)
    model.load_state_dict(original, strict=False)
    lora_dir = LOCAL / "exaone-lora-smoke-v1"
    results["lora"] = sample(PeftModel.from_pretrained(model, lora_dir), tokenizer, rows)
    for name, folder in (("last_block", patch_dir), ("lora", lora_dir)):
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        results[name] = {"metrics": metrics, "rows": results[name]}
    (HERE / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
