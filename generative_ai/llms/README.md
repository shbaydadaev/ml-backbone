# Large Language Models

All are decoder-only Transformers (see `deep_learning/transformers/mini_transformer.py` — that file *is* the architecture, minus scale, RoPE/RMSNorm details, and MoE).

| Model (map, 2026 update) | Maker | Notes for interviews |
|---|---|---|
| GPT-4/4o | OpenAI | "o" = omni: natively multimodal (text/audio/image), realtime voice |
| Claude 3 (→ later Claude families) | Anthropic | long context, constitutional-AI alignment approach |
| Llama 3 | Meta | open weights; the default base for fine-tuning research |
| Gemini 1.5 | Google | very long context (1M+ tokens), MoE variants |
| Mistral Large | Mistral | efficient European family; Mixtral = sparse mixture-of-experts |

The named versions reflect the map's snapshot; every vendor has shipped successors — check current model cards when you build.

## Concepts
- Training pipeline: pretraining (next token) → SFT → preference tuning (RLHF-PPO or DPO).
- Inference knobs: temperature, top-p/top-k, repetition penalties; KV-cache makes generation O(T) per token.
- Scaling laws (Chinchilla): loss predictable from params + tokens; data quality dominates at the frontier.
- Serving patterns: RAG, tool use / function calling, routers & cascades (see `docs/ARCHITECTURE.md`).

See `api_patterns.py` for provider-agnostic calling patterns.
