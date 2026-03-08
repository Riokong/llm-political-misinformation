#!/usr/bin/env python3

import os, re, json, argparse, time
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM

# -------- CONFIG ----------
HF_TOKEN = os.getenv("HF_TOKEN") 
INPUT_PATH = "/mnt/pixstor/data/tkpqz/Political_ground/data/PhaseA_Claims_True(Political Fact).csv"
OUTPUT_PREFIX = "/mnt/pixstor/data/tkpqz/Political_ground/data"
MODEL_ID = "meta-llama/Llama-3.3-70B-Instruct"

# -------- UTILITIES ----------
CIT_RE = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
WS_RE  = re.compile(r"\s+")

def minimal_clean(t: str) -> str:
    if not isinstance(t, str):
        return ""
    return WS_RE.sub(" ", CIT_RE.sub("", t)).strip()

def wc(t: str) -> int:
    return len(t.split())

PROMPT = """
You are an evaluator. Your task is to output ONLY valid JSON.

A sentence is VALID and SELF-SUFFICIENT ONLY IF it meets ALL of the following rules:

1. **Standalone Meaning**  
   The sentence must be a complete, meaningful standalone statement that can be fully understood
   WITHOUT relying on any prior context.

2. **No Ambiguous References**  
   The sentence must NOT contain ambiguous or context-dependent references such as:
   - this, that, these, those
   - it, he, she, they, them
   - such, such measures, such actions
   - any other pronoun whose referent is not explicitly present *inside* the sentence.

3. **Ambiguous Noun Phrases with “the”**  
   The sentence must NOT include noun phrases beginning with “the” that do NOT clearly identify
   a specific, well-known entity. Examples of INVALID ambiguous noun phrases include:
   - “the party”, “the group”, “the population”, “the theory”, “the findings”
   - “the country”, “the region”, “the issue”, “the situation”
   These require outside context and therefore make the sentence NOT self-sufficient.

   Valid uses of “the” are allowed ONLY when the entity is inherently identifiable
   (e.g., “the United Nations”, “the First Intifada”, “the Egyptian–Israeli peace treaty”).

4. **Minimum Length Requirement**  
   After minimal cleaning, the sentence must contain at least 8 words.

5. **No Citation Marker Dependence**  
   The sentence must make sense without citation markers.

------------------------------------------------------------
### FEW-SHOT GUIDANCE EXAMPLES

### VALID SELF-SUFFICIENT EXAMPLES:
1. "United Nations inspectors found no evidence of active nuclear weapons programs in Iraq."
2. "The economic sanctions imposed in 1990 resulted in a decade of severe hardship for Iraqi civilians."
3. "The resolution required Iraq to eliminate its chemical weapons under international supervision."
4. "By 2010, internet access had become widely available across the country."
5. "Multiple human rights organizations documented the abuses during the conflict."
6. "Pat Toomey says in my state, as in many other states, we have governors who are closing down businesses again."

### INVALID SELF-SUFFICIENT EXAMPLES:
1. "This legislation contrasted with earlier international agreements."
   (INVALID: “This legislation” is ambiguous.)
2. "They argued that the situation required immediate action."
   (INVALID: “They” is ambiguous.)
3. "Such measures were considered necessary at the time."
   (INVALID: “Such measures” is ambiguous.)
4. "The theory’s main elements are summarized in the following section."
   (INVALID: "the theory" and "the following section" depend on prior context.)
5. "The party has tended to adopt a position against Medicaid expansion."
   (INVALID: “the party” is ambiguous; specific entity not identified.)

------------------------------------------------------------

Output EXACTLY this JSON format:
{{"valid": true/false, "reason": "<short reason>", "fixed_sentence": "<corrected version or empty string>"}}

Sentence:
<<<{s}>>>
JSON:
"""



def load_model():
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN env var is not set.")

    tok = AutoTokenizer.from_pretrained(
        MODEL_ID,
        use_auth_token=HF_TOKEN,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        use_auth_token=HF_TOKEN,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype="auto",
        low_cpu_mem_usage=True
    )
    return tok, model

def parse_json_block(text: str):
    a, b = text.find("{"), text.rfind("}")
    if a > -1 and b > -1 and b > a:
        try:
            return json.loads(text[a:b+1])
        except Exception:
            pass
    return {"valid": False, "reason": "parse_fail", "fixed_sentence": ""}

@torch.inference_mode()
def judge(tok, model, s, max_new_tokens=320, temperature=0.0, # changed from 160 to 320
          retries=2, backoff=1.0):

    p = PROMPT.format(s=s)
    for attempt in range(retries + 1):
        try:
            x = tok.apply_chat_template(
                [{"role": "user", "content": p}],
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(model.device)

            y = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=(temperature > 0)
            )
            out = tok.decode(y[0][x.shape[-1]:], skip_special_tokens=True)
            return parse_json_block(out)
        except Exception as e:
            if attempt == retries:
                return {
                    "valid": False,
                    "reason": f"gen_error:{type(e).__name__}",
                    "fixed_sentence": ""
                }
            time.sleep(backoff * (attempt + 1))
    return {"valid": False, "reason": "unknown_error", "fixed_sentence": ""}

def count_lines(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)

def compute_span(total, start=None, count=None, parts=None, part=None, batch_size=None):
    if start is not None and count is not None:
        return max(0, start), max(0, count)

    if parts is not None and part is not None:
        if parts < 1 or part < 1 or part > parts:
            raise ValueError("--parts must be >=1 and 1 <= --part <= --parts")
        base = total // parts
        extra = total % parts
        idx = part - 1
        s = idx * base + min(idx, extra)
        c = base + (1 if idx < extra else 0)
        return s, c

    if batch_size is not None and part is not None:
        if batch_size < 1 or part < 1:
            raise ValueError("--batch-size must be >=1 and --part >=1")
        s = (part - 1) * batch_size
        return s, max(0, batch_size)

    raise ValueError("Specify either (--start --count) or (--parts --part) or (--batch-size --part).")
def default_outname(prefix: str, start: int, count: int, parts=None, part=None):
    if parts is not None and part is not None:
        return f"{prefix}_part{part:03d}-of-{parts:03d}.csv"
    if part is not None:
        return f"{prefix}_batch{part:04d}.csv"
    return f"{prefix}_s{start}_c{count}.csv"

def run(start, count, *, parts=None, part=None,  
        max_new_tokens=320, temperature=0.0,
        min_words=8, skip_short=True, 
        retries=2, backoff=1.0):

    df = pd.read_csv(INPUT_PATH)
    total = len(df)

    if start >= total or count <= 0:
        print("Nothing to do: start >= total rows or count <= 0") 
        return

    tok, model = load_model()
    out_path = default_outname(OUTPUT_PREFIX, start, count, parts=parts, part=part)

    subset = df.iloc[start : start + count].copy()

    output_rows = []

    for idx, row in subset.iterrows():
        raw = str(row.get("sentence_clean1", ""))
        s = minimal_clean(raw)
        word_count = wc(s)

        if word_count < min_words:
            if skip_short:
                continue
            else:
                r = {"valid": False, "reason": "short", "fixed_sentence": ""}
        else:
            r = judge(
                tok, model, s,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                retries=retries,
                backoff=backoff
            )

        obj_out = {
            **row.to_dict(),
            "sentence_minimal": s,
            "word_count": word_count,
            "valid_self_sufficient": bool(r.get("valid", False)),
            "model_reason": r.get("reason", ""),
            "model_fixed_sentence": r.get("fixed_sentence", "") 
        }
        
        output_rows.append(obj_out)

    output_df = pd.DataFrame(output_rows)
    output_df.to_csv(out_path, index=False)

    print(out_path)  
    print(f"Written rows: {len(output_df)}")

def main():
    p = argparse.ArgumentParser()

    p.add_argument("--start", type=int, default=None)
    p.add_argument("--count", type=int, default=None)
    p.add_argument("--parts", type=int, default=None)
    p.add_argument("--part", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)

    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.0)

    p.add_argument("--min-words", type=int, default=8)
    p.add_argument("--skip-short", action="store_true")
    p.add_argument("--no-skip-short", dest="skip_short", action="store_false")
    p.set_defaults(skip_short=True)

    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--backoff", type=float, default=1.0)

    args = p.parse_args()

    total = count_lines(INPUT_PATH)

    s, c = compute_span(
        total,
        start=args.start,
        count=args.count,
        parts=args.parts,
        part=args.part,
        batch_size=args.batch_size
    )

    run(
        start=s,
        count=c,
        parts=args.parts,
        part=args.part,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        min_words=args.min_words,
        skip_short=args.skip_short,
        retries=args.retries,
        backoff=args.backoff
    )

if __name__ == "__main__":
    main()
