"""Provider-agnostic LLM API patterns (pseudocode-style, no network calls).
Every major provider (OpenAI, Anthropic, Google, Mistral, local llama.cpp/vLLM)
exposes the same shape: messages in, completion out, optional tools & streaming."""
import json


def chat(messages, model="<provider-model>", temperature=0.7, tools=None):
    """The universal request shape:
    POST /chat-or-messages  {model, messages:[{role, content}], temperature, tools}
    -> {content, tool_calls?, usage:{input_tokens, output_tokens}}
    """
    raise NotImplementedError("wire to your provider's SDK")


# Pattern 1 — structured output: ask for JSON, validate, retry on failure
def extract_json(text, schema_hint, retries=2):
    prompt = f"Return ONLY JSON matching: {schema_hint}\n\nText: {text}"
    for _ in range(retries + 1):
        try:
            return json.loads(chat([{"role": "user", "content": prompt}]))
        except (json.JSONDecodeError, TypeError):
            continue
    return None


# Pattern 2 — RAG: retrieve then ground the answer (ARCHITECTURE.md Pattern B)
def rag_answer(question, retriever, k=4):
    docs = retriever(question, k)                     # embeddings + k-NN under the hood
    context = "\n---\n".join(docs)
    return chat([{"role": "system", "content": "Answer only from the context."},
                 {"role": "user", "content": f"Context:\n{context}\n\nQ: {question}"}])


# Pattern 3 — router/cascade: small model first, escalate when unsure
def routed(prompt, small="small-model", large="frontier-model"):
    draft = chat([{"role": "user", "content": prompt}], model=small)
    verdict = chat([{"role": "user",
                     "content": f"Is this answer complete and correct? yes/no\n{draft}"}],
                   model=small, temperature=0)
    return draft if "yes" in str(verdict).lower() else \
        chat([{"role": "user", "content": prompt}], model=large)


# Pattern 4 — tool use loop: model requests a call, you execute, feed result back
def tool_loop(messages, tools, execute):
    while True:
        resp = chat(messages, tools=tools)
        calls = getattr(resp, "tool_calls", None)
        if not calls:
            return resp
        for c in calls:
            messages.append({"role": "tool", "content": execute(c)})
