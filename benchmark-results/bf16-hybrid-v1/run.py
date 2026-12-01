"""Compare the new checkpoints on the same six generation cases as the prior run."""

import json
import runpy
from filecmp import cmp
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = ROOT / ".training"
PREVIOUS = HERE.parent / "last-block-ft-v1"


def main():
    helpers = runpy.run_path(str(PREVIOUS / "run.py"))
    cases = {
        row["id"]: row
        for row in map(json.loads, (ROOT / "training/test/values.jsonl").read_text(encoding="utf-8").splitlines())
    }
    rows = [cases[identifier] for identifier in helpers["IDS"]]
    torch.set_num_threads(4)
    source = LOCAL / "exaone-base"
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32, local_files_only=True)
    model.config.use_cache = True
    results = {}
    for label, name in (("bf16_lora", "exaone-lora-bf16-v1"), ("hybrid", "exaone-hybrid-smoke-v1")):
        folder = LOCAL / name
        if label == "hybrid":
            weights = load_file(folder / "updated-blocks.safetensors")
            last_block = f"model.layers.{model.config.num_hidden_layers - 1}."
            baseline = dict(model.named_parameters())
            assert weights and all(key.startswith(last_block) for key in weights)
            assert any(not torch.equal(baseline[key], value) for key, value in weights.items())
            assert not model.load_state_dict(weights, strict=False).unexpected_keys
            lora = load_file(folder / "adapter_model.safetensors")
            assert lora and all(last_block not in key for key in lora)
        adapted = PeftModel.from_pretrained(model, folder)
        results[label] = {
            "metrics": json.loads((folder / "metrics.json").read_text(encoding="utf-8")),
            "rows": helpers["sample"](adapted, tokenizer, rows),
        }
        model = adapted.unload()
        print(f"Sampled {label}", flush=True)
    fp32_dir = LOCAL / "exaone-lora-fp32-controlled-v1"
    assert cmp(fp32_dir / "adapter_model.safetensors",
               LOCAL / "exaone-lora-smoke-v1/adapter_model.safetensors", shallow=False)
    previous = json.loads((PREVIOUS / "results.json").read_text(encoding="utf-8"))
    results["fp32_lora"] = {
        "metrics": json.loads((fp32_dir / "metrics.json").read_text(encoding="utf-8")),
        "rows": previous["lora"]["rows"],
    }
    (HERE / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
