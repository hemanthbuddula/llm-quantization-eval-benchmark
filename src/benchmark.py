import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.evaluator import compute_keyword_f1


def get_peak_vram_gb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    return 0.0


def load_model(model_id: str, precision: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if precision == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
    else:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )

    return tokenizer, model


def run_benchmark(model_id: str, precision: str, eval_path: Path, max_new_tokens: int = 48) -> dict[str, Any]:
    samples = json.loads(eval_path.read_text(encoding="utf-8"))
    tokenizer, model = load_model(model_id, precision)
    device = next(model.parameters()).device

    latencies_ms: list[float] = []
    ttft_ms_list: list[float] = []
    total_generated_tokens = 0
    f1_scores: list[float] = []

    for item in samples:
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[1]

        # Measure Time-To-First-Token (1-token forward pass)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=1, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        ttft_ms_list.append(ttft_ms)

        # Measure full generation latency & throughput
        t1 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t1

        gen_tokens = max(output_ids.shape[1] - input_len, 1)
        total_generated_tokens += gen_tokens
        latencies_ms.append(elapsed_s * 1000.0)

        decoded = tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True)
        f1_scores.append(compute_keyword_f1(decoded, item["expected_keywords"]))

    total_time_s = sum(latencies_ms) / 1000.0
    metrics = {
        "model_id": model_id,
        "precision": precision,
        "peak_vram_gb": get_peak_vram_gb(),
        "avg_ttft_ms": round(sum(ttft_ms_list) / len(ttft_ms_list), 2),
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
        "throughput_tokens_per_sec": round(total_generated_tokens / max(total_time_s, 1e-6), 2),
        "avg_entity_f1": round(sum(f1_scores) / len(f1_scores), 4),
    }

    mlflow.set_experiment("llm-quantization-eval")
    with mlflow.start_run(run_name=f"{model_id.split('/')[-1]}-{precision}"):
        mlflow.log_params({"model_id": model_id, "precision": precision, "max_new_tokens": max_new_tokens})
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FP16 vs 4-bit quantized LLM inference.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="HuggingFace model ID")
    parser.add_argument("--precision", choices=["fp16", "4bit"], default="4bit")
    parser.add_argument("--eval-file", default="data/sample_eval.json")
    parser.add_argument("--out", default="results/sample_report.json")
    args = parser.parse_args()

    result = run_benchmark(args.model, args.precision, Path(args.eval_file))
    print(json.dumps(result, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()  