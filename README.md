# NanoLLM: Learning & Building a Small Language Model from Scratch

An end-to-end educational project built from first principles in PyTorch to deeply understand how modern Large Language Models (LLMs) work under the hood. Rather than fine-tuning an existing pretrained model or relying on high-level training wrappers, every core stage of the LLM lifecycle is explained and implemented step by step—from **Zipf's Law corpus analysis** and **custom Byte-Pair Encoding (BPE) tokenization** to a **decoder-only Transformer architecture**, **causal pretraining on WikiText-103**, **Supervised Fine-Tuning (SFT) on DailyDialog**, and **custom autoregressive decoding**.

---

## Repository Structure & Note on Large Files

> **Note on Weights & Datasets:** Due to GitHub's file size limits, the **trained model checkpoints (`.pt`), tokenizer artifacts, and raw/processed datasets** were too heavy to upload directly to this repository.
>
> **How to observe the model's performance:** Open **`SLM_test.ipynb`** directly on GitHub. All evaluation outputs—including held-out test perplexity, decoding strategy comparisons, and side-by-side generated dialogues against unseen DailyDialog prompts—are saved inside the notebook cells so you can inspect how the trained model performs without needing to download checkpoints or retrain from scratch.

This repository is intentionally split into **two notebooks**:

| Notebook | Purpose | What's Inside |
| :--- | :--- | :--- |
| **`SLM_v0.ipynb`** | **Learning & Training Pipeline** | Conceptual explanations paired with full implementations for data analysis, cleaning, from-scratch & Rust-backed BPE tokenization, `NanoLLM` architecture, WikiText-103 pretraining, and DailyDialog SFT. |
| **`Test.ipynb`** | **Read-Only Evaluation & Inference** | Standalone, safe-to-read evaluation notebook showcasing the final SFT model's held-out test metrics, greedy vs. top-$k$/top-$p$ sampling comparisons, qualitative DailyDialog Q&A outputs, and an interactive chat loop. |

---

## What Was Built & Learned

### 1. Corpus Analysis & Rule-Based Data Cleaning (WikiText-103)
- **Zipf's Law & Frequency Analysis:** Implemented frequency counters and log-log Zipf plots (`Compute_Zipf_Distribution`, `plot_Zipf`) before and after cleaning to verify natural power-law behavior and detect high-frequency dataset noise.
- **Custom Cleaning Pipeline:** Built rule-based token filters and post-processors (`clean_token`, `clean_punct_heavy_token`, `repair_token_stream`, `detokenize`) to strip WikiText artifacts (`@-@`, `@,@`, `@.@`, `<unk>`, `::`), filter non-English noise, and repair punctuation/contractions.

| Split | Input Lines | Cleaned Lines | Tokens Before | Tokens After | Token Collapse Rate | Top-100 Freq Consolidation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 1,801,350 | 1,161,238 | 101,425,671 | 84,433,397 | 16.75% | 0.6765 |
| **Valid** | 3,760 | 2,457 | 213,886 | 179,072 | 16.28% | 0.6851 |
| **Test** | 4,358 | 2,870 | 241,211 | 201,149 | 16.61% | 0.6775 |

### 2. Custom Byte-Pair Encoding (BPE) Tokenization
- **From-Scratch Educational Implementation:** Built a pure-Python `BPE_Tokenizer_Trainer` class to demonstrate word frequency counting, character splitting, adjacent-pair scoring, and iterative merge rules.
- **Production BPE Tokenizer:** Trained a 35,000-token Byte-Level BPE tokenizer on the cleaned WikiText-103 corpus using Rust-backed Hugging Face `tokenizers` wrapped in `PreTrainedTokenizerFast`.
- **Sequence Chunking & Grouping:** Concatenated and chunked tokenized corpora into fixed `512`-token blocks (`206,685` training blocks) for uniform GPU batching.

### 3. Decoder-Only Transformer Architecture (`NanoLLM`)
Implemented a GPT-style autoregressive Transformer from scratch in PyTorch with modern architectural choices:

| Component | Specification |
| :--- | :--- |
| **Model Class** | `NanoLLM` (Autoregressive Decoder-Only Transformer) |
| **Vocabulary Size** | `35,000` (Pretraining) → `35,007` (SFT with 7 added special tokens) |
| **Embedding Dimension (`d_model`)** | `384` |
| **Transformer Layers (`n_layers`)** | `6` |
| **Attention Heads (`n_heads`)** | `6` (`d_head = 64`) |
| **Feed-Forward Dimension (`d_ff`)** | `1,536` (`4 × d_model`, GELU activation) |
| **Context Length (`max_seq_len`)** | `512` tokens (Pretraining) / `256` packed tokens (SFT) |
| **Normalization** | Custom `RMSNorm` (`eps = 1e-6`) |
| **Attention Mechanism** | `CausalSelfAttention` using PyTorch FlashAttention (`F.scaled_dot_product_attention`, `is_causal=True`) |
| **Weight Tying** | Input `token_embedding.weight` tied to output `lm_head.weight` |
| **Dropout** | `0.1` |

### 4. Stage 1 — Causal Language Modeling Pretraining (WikiText-103)
- **Training Setup:** `AdamW` (`lr = 1e-5`, `weight_decay = 0.1`), `CosineAnnealingLR`, FP16 mixed precision (`torch.amp.autocast` + `GradScaler`), gradient clipping (`max_norm = 1.0`), and gradient accumulation (`batch_size = 4`, `accumulation_steps = 8`, effective batch size `32`).
- **Checkpoint Evaluation:** Evaluated 17 saved checkpoints on the held-out WikiText-103 test split using token-weighted cross-entropy.
- **Best Pretraining Checkpoint:** `E15-S6000` — **Test Loss: `3.9359`** | **Test Perplexity: `~51.21`**.

### 5. Stage 2 — Supervised Fine-Tuning (DailyDialog)
- **Formatting & Filtering:** Converted DailyDialog into Phi-3-style `user`/`assistant` JSONL pairs, removed exact duplicates and overly long turns (>80 words), and downsampled overly generic short replies—producing **15,584 train**, **1,304 validation**, and **1,239 test** conversational pairs.
- **Vocabulary & Embedding Expansion:** Added 7 chat/control tokens (`<|unk|>`, `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|user|>`, `<|assistant|>`, `<|system|>`) to reach `vocab_size = 35,007`, initializing the new rows with the mean of pretrained embeddings while preserving weight tying.
- **Response-Only Loss Masking:** Masked prompt and role-header tokens with `ignore_index = -100` so cross-entropy loss is computed strictly on assistant replies.
- **Sequence Packing:** Packed multiple dialogue pairs into fixed `256`-token sequences (`2,745` train / `228` validation packed sequences) while masking cross-conversation boundaries to minimize padding waste.
- **Training Setup:** 5 epochs with `AdamW` (`lr = 2e-5`, `weight_decay = 0.01`), cosine schedule with 30 warmup steps, `batch_size = 2`, `gradient_accumulation_steps = 8`, FP16 AMP (~793.4 MB CUDA memory).

#### SFT Validation Progress

| Epoch | Validation Loss | Validation Perplexity |
| :---: | :---: | :---: |
| **1** | 4.1752 | 65.05 |
| **2** | 3.8453 | 46.77 |
| **3** | 3.6889 | 40.00 |
| **4** | 3.6352 | 37.91 |
| **5** | **3.6275** | **37.62** |

- **Final Held-Out DailyDialog Test Set:** **Test Loss: `3.6939`** | **Test Perplexity: `40.20`**.

### 6. Custom Inference & Decoding Engine (`SLM_test.ipynb`)
- Built a custom autoregressive generation loop from scratch supporting **greedy decoding**, **temperature scaling**, **top-$k$ filtering**, **top-$p$ (nucleus) sampling**, and **sign-aware repetition penalty**.
- Aligns inference prompts with the exact SFT chat template (`<|user|>\n...\n<|assistant|>\n`) and stops cleanly on `<|eos|>`, `<|user|>`, or `<|endoftext|>`.

---

## Reproducing the Project Locally

Developed and tested on **Windows 10** with **Python 3.11.9**, **PyTorch `2.7.1+cu118`**, and **CUDA `11.8`**.

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
