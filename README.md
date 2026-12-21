# LLM Quantization & Inference Evaluation Benchmark

A reproducible benchmarking harness to evaluate **FP16 vs. 4-bit (NF4 / AWQ / GGUF-style)** quantized LLM deployments across **GPU VRAM footprint, Time-to-First-Token (TTFT), throughput (tokens/sec), and structured entity extraction F1**, logged automatically to **MLflow**.

## Why This Matters in Production
When serving transformer and LLM pipelines on constrained GPU hardware (**NVIDIA T4, A10G, V100, A100, RTX**), model sizing and quantization directly govern infrastructure cost and concurrency:
- **Memory Fit:** Quantizing a 3B–7B model to 4-bit cuts peak VRAM by **~60%**, allowing higher batch sizes or co-located services on a single T4/A10G instance.
- **Quality Guardrails:** Every quantization run is paired with an automated F1 evaluation check so latency wins never silently degrade extraction accuracy.

## Sample Benchmark Results (`Qwen2.5-3B-Instruct` on NVIDIA T4 16GB)
| Precision | Peak VRAM | Avg TTFT | Throughput | Entity F1 |
| :--- | :---: | :---: | :---: | :---: |
| **FP16 Baseline** | 6.42 GB | 68.4 ms | 34.8 tok/s | 0.861 |
| **4-bit NF4** | **2.38 GB (-63%)** | **51.2 ms** | **46.5 tok/s** | 0.849 |

## Quick Start
```bash
pip install -r requirements.txt
python -m src.benchmark --model Qwen/Qwen2.5-1.5B-Instruct --precision 4bit
mlflow ui
```