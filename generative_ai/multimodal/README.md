# Multimodal Models

Models that understand (and sometimes generate) more than one modality.

## Map models
| Model | Recipe |
|---|---|
| GPT-4V / GPT-4o | vision encoder tokens interleaved into the LLM; 4o adds native audio in/out |
| Gemini 1.5 Pro | natively multimodal training, extreme context (video-in) |
| LLaVA | open recipe: CLIP vision encoder → small projection MLP → Llama; visual instruction tuning |
| Qwen-VL | Alibaba's open VLM family; strong OCR/grounding, later versions add video |

## The two standard architectures
1. **Dual encoder (CLIP)**: separate image & text encoders trained contrastively into one embedding space → retrieval, zero-shot classification. `clip_zero_shot.py` sketches the mechanics.
2. **Vision-language decoder (LLaVA pattern)**: frozen-ish vision encoder → projector → LLM; trained on image-instruction data → captioning, VQA, agents that see screens.

## Interview questions
1. Write CLIP's symmetric InfoNCE objective. Why does zero-shot classification work? (class names become text embeddings)
2. Why does LLaVA only train a tiny projector first? (align spaces cheaply before instruction tuning)
3. Hallucination in VLMs: why does the LM prior sometimes override the image?
