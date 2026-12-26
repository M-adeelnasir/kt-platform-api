# ADR 0021 — Never send more than the model can read

Date: 2026-12-26. Status: accepted, always on.

## Problem

Ollama does not reject a prompt that is longer than `num_ctx`. It drops part of it. With `num_ctx=8192`,
a 28 KB passage of JSON was cut to 4,098 tokens (Ollama 0.40, Llama 3.2 1B) and the model could no
longer find a fact in passage 1.
Nothing in the response said so.

Eight code passages usually fit: the 24 development questions need 3,700 to 6,900 tokens. JSON, lock
files, and other digit-heavy text need over three times more tokens per byte and may not.

## Decision

Before generation, estimate the size of the prompt and leave out the lowest-ranked passages that do not
fit, keeping 1,024 tokens for the answer. Passages are never cut in the middle. If one passage is too
large, later ones can still be used. If none fits, the answer is an abstention with `no_context`.

The estimate needs no tokenizer, because the model is configurable. It must not be too low, so it is
usually too high: 1.45 times the real count for Python and never below 0.99 on 618 chunks from this
repository, compared with the Qwen2.5 tokenizer
([results](../results/2026-12-26-token-estimate.json)).

## Cost

The estimate keeps five to eight of eight passages. Evidence coverage on the development questions is
unchanged at 0.908. Raise `LLM_NUM_CTX` to keep more, if the machine has memory for it.

## Limits

- Models with a very different tokenizer were not checked.
- This covers answers. Synthesis and interviews limit their input by characters instead.
