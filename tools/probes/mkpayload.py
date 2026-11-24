#!/usr/bin/env python3
"""Write an OpenAI-shaped request body to a file.

Why a file: the gateway answers `error deserializing payload (expected json object): trailing
characters at line 1 column N` when a 50 KB body is inlined through a shell substitution
(`-d "$(python3 -c …)"`). Send it as `curl -d @payload.json` instead — that is what
tools/probes/gateway-load-probe.sh does.

The long prompt exists because a benchmark at position ~0 flatters a model: prefill and decode
both get slower as the context deepens, and a full-attention layer's cost grows with position.
This script targets a token depth so the measured number is the number a client would see.

  python3 tools/probes/mkpayload.py --model inkling-2-mini-ud-q8-k-xl-cq8-large \
      --depth 12000 --max-tokens 128 --out tmp/req1.json
  python3 tools/probes/mkpayload.py --model … --depth 0 --image /path/pic.png --out tmp/req-vis.json
"""
import argparse
import base64
import json
import mimetypes
import os
import sys

# 54 600 chars of this sentence measured 11 573 prompt tokens on Inkling 2 Mini → ~4.7 chars/token.
# A tokenizer-specific constant; check it once per model from the first response's usage.prompt_tokens.
CHARS_PER_TOKEN = 4.7

FILLER = (
    "The quick brown fox jumps over the lazy dog while the compiler emits a warning about "
    "an unused variable in the third translation unit of the kernel module. "
)


def build(depth: int, question: str, image: str | None) -> dict:
    content = FILLER * max(1, int(depth * CHARS_PER_TOKEN / len(FILLER)) + 1)
    if depth:
        content = content[: int(depth * CHARS_PER_TOKEN)]
    text = content + "\n\n" + question
    if not image:
        return {"role": "user", "content": text}
    mime = mimetypes.guess_type(image)[0] or "image/png"
    with open(image, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode()
    return {"role": "user", "content": [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
    ]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", type=int, default=0, help="approx prompt tokens before the question")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--question", default="Count the sentences you were given. Think briefly, "
                                        "then answer with the number.")
    ap.add_argument("--image", help="attach an image (multimodal check)")
    ap.add_argument("--stream", action="store_true")
    a = ap.parse_args()

    payload = {
        "model": a.model,
        "messages": [build(a.depth, a.question, a.image)],
        "max_tokens": a.max_tokens,
        "stream": a.stream,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(payload, fh)

    # validate exactly what curl will send, and report the char count so the depth can be calibrated
    raw = open(a.out).read()
    json.loads(raw)
    print(f"{a.out}: {len(raw)} bytes, prompt ~{a.depth} tokens, max_tokens {a.max_tokens}, "
          f"image={'yes' if a.image else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
