#!/usr/bin/env python3
"""Live GPU multi-architecture smoke verification for miniVERL v0.18.

Verifies real CUDA load, ArchitectureAdapter resolution, chunked
``selected_token_log_probs`` equivalence (vs unchunked fp32 logits),
1-step RL forward/backward/update across Llama, Qwen2, Qwen3, Mistral,
Gemma2/3, and MoE architectures, plus ``merge_peft_model_safe`` verification.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from miniverl.config.models import LoRAConfig, Precision, Quantization, StudentModelConfig
from miniverl.models.adapter_io import merge_peft_model_safe
from miniverl.models.hf import HFBackend
from miniverl.models.tokenizers import HFTokenizerAdapter

DEFAULT_MODELS: list[tuple[str, str, str]] = [
    ("Qwen2ForCausalLM", "Qwen/Qwen2.5-1.5B-Instruct", "none"),
    ("Qwen3ForCausalLM", "Qwen/Qwen3-0.6B", "none"),
    ("LlamaForCausalLM", "HuggingFaceTB/SmolLM2-360M-Instruct", "none"),
    ("MistralForCausalLM", "Locutusque/TinyMistral-248M-v2.5", "none"),
    ("Gemma3ForCausalLM", "unsloth/gemma-3-1b-it", "none"),
    ("OlmoeForCausalLM", "allenai/OLMoE-1B-7B-0924-Instruct", "nf4"),
]


def smoke_one(label: str, model_id: str, quantization: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        tok = HFTokenizerAdapter.load(model_id)
        spec = StudentModelConfig(
            model_id=model_id,
            dtype=Precision.AUTO,
            quantization=Quantization(quantization),
            prepare_kbit_training=False,
            gradient_checkpointing=True,
            lora=LoRAConfig(
                enabled=True,
                r=8,
                alpha=16,
                target_modules=["q_proj", "v_proj", "o_proj"],
            ),
        )
        backend = HFBackend.load(spec, device="cuda", tokenizer=tok, trainable=True)
        adapter = backend.adapter
        sample_text = "Explain single-GPU reinforcement learning concisely."
        token_ids = list(tok.encode(sample_text))
        if len(token_ids) < 6:
            token_ids = token_ids + [tok.eos_token_id] * (6 - len(token_ids))
        target_positions = list(range(2, len(token_ids)))
        pred_positions = [p - 1 for p in target_positions]
        targets = [token_ids[p] for p in target_positions]

        # 1. Verify chunked selected_token_log_probs == unchunked logits_at
        backend.set_train(False)
        chunked_lp = backend.selected_token_log_probs(
            token_ids, pred_positions, targets, temperature=0.8, chunk_size=2
        )
        full_logits = backend.logits_at(token_ids, pred_positions, chunk_size=64)
        ref_lp = (
            torch.log_softmax(full_logits / 0.8, dim=-1)
            .gather(
                -1,
                torch.tensor(targets, dtype=torch.long, device=full_logits.device).unsqueeze(-1),
            )
            .squeeze(-1)
            .cpu()
        )
        lp_max_diff = float((chunked_lp - ref_lp).abs().max().item())

        # 2. Verify 1 backward + AdamW step updates trainable LoRA parameters cleanly
        backend.set_train(True)
        opt = torch.optim.AdamW(backend.trainable_parameters(), lr=1e-4)
        opt.zero_grad(set_to_none=True)
        hidden = backend.hidden_states_at(token_ids, pred_positions, with_grad=True)
        logits = backend.project(hidden).to(torch.float32)
        loss = torch.nn.functional.cross_entropy(
            logits, torch.tensor(targets, dtype=torch.long, device=logits.device)
        )
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(backend.trainable_parameters(), 1.0).item()
        )
        opt.step()

        # 3. Verify safe merge on unquantized models (on CPU fp32 copy)
        merge_info: dict[str, Any] | None = None
        if quantization == "none":
            cpu_model = backend.model.to("cpu", dtype=torch.float32)
            probe = torch.tensor([token_ids[:4]], dtype=torch.long)
            _, merge_info = merge_peft_model_safe(
                cpu_model, output_dtype="bfloat16", verify_input_ids=probe
            )

        peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        result = {
            "expected_arch": label,
            "model_id": model_id,
            "quantization": quantization,
            "status": "ok",
            "resolved_architecture": adapter.architecture,
            "is_tested_architecture": adapter.is_tested_architecture,
            "is_moe": adapter.is_moe,
            "hidden_size": adapter.hidden_size,
            "vocab_size": adapter.vocab_size,
            "num_parameters": backend.capabilities.num_parameters,
            "num_trainable_parameters": backend.capabilities.num_trainable_parameters,
            "chunked_logprob_max_abs_diff": round(lp_max_diff, 7),
            "step_loss": round(float(loss.item()), 4),
            "grad_norm": round(grad_norm, 4),
            "peak_vram_gib": peak_vram,
            "merge_verification": merge_info,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        del backend, opt
    except Exception as exc:
        result = {
            "expected_arch": label,
            "model_id": model_id,
            "quantization": quantization,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_vram = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    rows = [smoke_one(label, mid, quant) for label, mid, quant in DEFAULT_MODELS]
    payload = {
        "schema_version": 1,
        "gpu": gpu_name,
        "gpu_vram_gib": gpu_vram,
        "torch_version": torch.__version__,
        "results": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved multi-arch smoke to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
