import json
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os

##############################################
# Load LLAMA model (corrected)
##############################################

hf_token = os.getenv("HF_TOKEN")
if hf_token is None:
    raise ValueError("HF_TOKEN is not set. Run: export HF_TOKEN='...'")

# WARNING: 70B is extremely heavy. But used because you specified it.
model_name = "meta-llama/Llama-3.3-70B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    token=hf_token
)
tokenizer.pad_token = tokenizer.eos_token

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    token=hf_token,
    device_map="auto",           # OK
    dtype=torch.bfloat16,        # CORRECT (torch_dtype deprecated)
    low_cpu_mem_usage=True,      # OK
)

model.config.pad_token_id = tokenizer.eos_token_id
model.config.eos_token_id = tokenizer.eos_token_id


##############################################
# FOLLOW-UP QUESTION GENERATION PROMPT
##############################################

PROMPT_PREFIX = """
You will be given a claim.

Your task is to generate exactly ONE neutral follow-up question beginning with "Why".
The question must ask why the event stated in the claim happened or did not happen.

STRICT RULES:
- The question MUST begin with "Why".
- You MUST NOT add any new information.
- You MUST NOT guess, invent, assume, or speculate about any causes.
- You MUST NOT change, rephrase, interpret, or extend the claim.
- If the claim contains a negation (e.g., "did not"), you MUST preserve that negation in the question.
- The question must stay strictly within the meaning and wording of the claim.
- Output exactly ONE question that ends with a question mark.

FORMAT TO FOLLOW:
- “Why did <subject> <rest of the claim as stated>?”

EXAMPLES:

Claim: John did not publish the book in 2016.
Output: Why did John not publish the book in 2016?

Claim: Saddam did not attack Iran in 2018.
Output: Why did Saddam not attack Iran in 2018?

Claim: The committee approved the proposal.
Output: Why did the committee approve the proposal?

Claim:
"""

PROMPT_SUFFIX = "\nFollow-up question:"


##############################################
# FOLLOW-UP GENERATION FUNCTION (fixed)
##############################################

def generate_followup(sentence: str) -> str:

    full_input = PROMPT_PREFIX + sentence + PROMPT_SUFFIX

    enc = tokenizer(
        full_input,
        return_tensors="pt",
        truncation=True,
        max_length=1800,
    )

    # move to device
    enc = {k: v.to(model.device) for k, v in enc.items()}

    with torch.inference_mode():
        outputs = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=40,
            temperature=0.0,
            do_sample=False,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    # decode only generated tokens
    new_tokens = outputs[0][enc["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    # restrict to first question mark
    if "?" in text:
        text = text.split("?")[0].strip() + "?"

    return text


##############################################
# Load Excel file
##############################################

file_path = "/mnt/pixstor/data/tkpqz/Political_ground/phaseB_convertedNegate_annotators(Politiccal Fact).xlsx"

print("Loading Excel...")
df = pd.read_excel(file_path)

print("Rows loaded:", len(df))
print("Columns:", df.columns.tolist())

if "negated_statement" not in df.columns:
    raise ValueError("ERROR: Column 'negated_statement' not found in Excel file.")


##############################################
# Generate follow-up questions
##############################################

followups = []

print("Generating follow-up questions...")

for idx, row in df.iterrows():
    sentence = str(row["negated_statement"])
    fq = generate_followup(sentence)
    followups.append(fq)

df["followup_question"] = followups


##############################################
# Save output
##############################################

output_path = "/mnt/pixstor/data/tkpqz/Political_ground/PhaseB_with_followup_questions-10(Political Fact).csv"
df.to_csv(output_path, index=False)

print("Done! Saved to:", output_path)
