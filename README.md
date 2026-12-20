# LLM Fine-Tuning Pipeline - Academic / Practice Project

> Complex trending-topic practice project for learning LLM adaptation. Uses small open models and sample instruction data; not a production model.

## Overview
An end-to-end pipeline to fine-tune a small open-source LLM on instruction data using parameter-efficient methods (LoRA/QLoRA), then evaluate and serve it.

## Problem
General LLMs may not follow a domain's style, format or knowledge. Full fine-tuning is expensive; LoRA/QLoRA adapts models efficiently on limited GPU memory.

## Features
- Instruction dataset preparation and formatting (prompt/response pairs)
- Train/validation split and tokenisation
- LoRA adapter configuration (rank, alpha, target modules)
- QLoRA 4-bit quantisation concept for low-memory training
- Training loop with loss tracking and checkpoints
- Evaluation: perplexity and sample generations before/after
- Merge adapter and export for inference

## Tech stack
Python, PyTorch, Hugging Face Transformers, PEFT, TRL concepts, bitsandbytes, datasets

## Architecture
Dataset -> formatting/tokenisation -> base model (quantised) + LoRA adapters -> training -> checkpoint -> evaluation -> merged model -> FastAPI inference endpoint. train_lora.py sketches the configuration.

## Setup
1. Clone the repository.
2. Review the starter config: python train_lora.py
3. For real training: pip install torch transformers peft trl datasets bitsandbytes, use a GPU environment such as Colab, and prepare instruction data in JSONL format.

## Future scope
- DPO/RLHF preference tuning
- Evaluation harness with task-specific benchmarks
- Quantised deployment with vLLM/Ollama
