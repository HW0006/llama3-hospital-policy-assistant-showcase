# llama3-hospital-policy-assistant: a small LLM fine-tuned to answer hospital policy questions

**English** | [繁體中文](README.zh-TW.md)

A hospital "policy assistant" — fine-tuned in two stages to answer staff questions like *"what's our protocol for a fall-risk patient?"* grounded in the hospital's own guidance, instead of making an answer up. Stage 1 teaches the model to answer from a given passage. Stage 2 adds reward design and RLHF: a scoring rubric for what "good" means, a curated set of correct-vs-wrong-topic answer pairs, and preference training (DPO) that nudges the model toward the grounded, concise answer.

![Hand-drawn diagram: a hospital passage and question go into a small fine-tuned model, which produces a grounded answer and a wrong-topic answer; a reward rubric picks the grounded one, and that preference is fed back to nudge the model.](images/how-it-works.svg)

This page is a summary. The code is in a private repository. **I'm happy to walk through it live.**

## Results

- Supervised fine-tuning teaches `Qwen2.5-0.5B-Instruct` (via LoRA) to answer from a given passage, using 34 question/answer pairs across six real public hospital-policy topics (CDC fall prevention, WHO hand hygiene, CDC sepsis recognition, SBAR handoff, CDC CLABSI prevention, AHRQ pressure-injury prevention).
- The reward rubric (`0.7 × groundedness + 0.3 × conciseness`) was used to filter synthetic preference pairs before training — 34 of 34 pairs survived the filter, confirming the rubric actually prefers the correct answer over the wrong-topic one.
- DPO training loss dropped **0.617 → 0.402 → 0.346** over 3 epochs.
- On the held-out test question ("what's our protocol for a fall risk patient?"), the model answered "Screen, Assess, Intervene" — the correct STEADI framework — scoring 0.7 on the reward rubric.
- Verified to run end-to-end on a free Colab T4 GPU, including a fix for a real GPU-compatibility bug in the training library.

## Limits

- Small model (0.5B parameters) and a small, hand-written training set (34 examples) — not a claim of production-grade accuracy.
- The "wrong" answers used for preference training are synthetic (a correct answer from a *different* topic), not real human- or model-judged preferences.
- No retrieval: the model has no way to look up the actual current policy document, so it can still state a protocol detail confidently and be wrong. A real deployment needs this paired with retrieval (RAG) over the live policy documents, plus human review — not fine-tuning alone.
- Trained and evaluated on one GPU, one run — no large-scale ablations or statistical significance testing.

**Built with:** Python, Hugging Face Transformers/PEFT (LoRA), TRL (DPOTrainer), `Qwen2.5-0.5B-Instruct`, on a free Google Colab T4 GPU.
