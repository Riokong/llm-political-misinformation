import json
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os
import csv

##############################################
# Load LLAMA model efficiently
##############################################

hf_token = os.getenv("HF_TOKEN")
if hf_token is None:
    raise ValueError(" HF_TOKEN is not set. Run: export HF_TOKEN='...'")

model_name = "meta-llama/Llama-3.3-70B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(
    model_name, 
    use_auth_token=hf_token
)
tokenizer.pad_token = tokenizer.eos_token   # remove warning

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    use_auth_token=hf_token,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True
)
model.config.pad_token_id = tokenizer.eos_token_id

##############################################
# Semantic Negation Prompt (refined)
##############################################

PROMPT_PREFIX = ( """
Your task is to generate a strict semantic negation of the given factual sentence.

DEFINITION:
- A semantic negation is a sentence that directly contradicts the factual claim,
  without adding, removing, or altering information beyond what is logically required
  to produce its opposite meaning.

HARD RULES:
1. The output must be exactly ONE complete sentence.
2. The output must be logically incompatible with the meaning of the original.
3. Do NOT add any new facts, details, motivations, numbers, or assumptions.
4. Do NOT paraphrase, summarize, or alter the structure unnecessarily—only negate it.
5. Preserve all entities, dates, and numbers unless negation logically requires
   converting them to an inequality (e.g., “72%” → “less than 72%”).
6. Do NOT change the tense of the original unless logically required by negation.
7. Do NOT introduce uncertainty (no “might”, “could”, “possibly”, “allegedly”, etc.).
8. If the sentence does not express a factual claim that can be negated,
   respond exactly with: NOT NEGATABLE.

-----------------------------------------------
FEW-SHOT EXAMPLES
-----------------------------------------------

Example 1:
Original: "Iraq accepted the ceasefire resolution in 1991."
Negation: "Iraq did not accept the ceasefire resolution in 1991."

Example 2:
Original: "The committee published its final report in 2004."
Negation: "The committee did not publish its final report in 2004."

Example 3:
Original: "Seventy-two percent of the population supported the proposal."
Negation: "Less than seventy-two percent of the population supported the proposal."

Example 4:
Original: "French forces captured the city after three days of fighting."
Negation: "French forces did not capture the city after three days of fighting."

Example 5:
Original: "United Nations inspectors found no evidence of nuclear weapons programs."
Negation: "United Nations inspectors did find evidence of nuclear weapons programs."

Example 6:
Original:"The stock exchanges did not open on September 11 and remained closed until September 17."
Negation: "The stock exchanges open on September 11 and remained opened until September 17"
-----------------------------------------------
Now negate the following factual sentence:

Sentence: 
"""
)

PROMPT_SUFFIX = "\nNegated version:"


def negate(sentence: str) -> str:
 

    full_input = PROMPT_PREFIX + sentence + PROMPT_SUFFIX
    inputs = tokenizer(full_input, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=160,
            temperature=0.0,
            do_sample=False
        )

    out_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(out_tokens, skip_special_tokens=True).strip()

    return text

"""
##############################################
# Load JSONL
##############################################
def load_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]

file_path = "/mnt/pixstor/data/maz2h/Political-project/PhaseB_s1_c400-llama-tighter.jsonl"
data = load_jsonl(file_path)

valid_data = [x for x in data if x.get("valid_self_sufficient")]
print(f"Loaded: {len(data)}, Valid: {len(valid_data)}")
"""
# Load CSV
##############################################

file_path = "/mnt/pixstor/data/tkpqz/Political_ground/data/PhaseB_Claims_sufficient_True(Political Fact).csv"
data = pd.read_csv(file_path)

valid_data = data[data["valid_self_sufficient"]]
print(f"Loaded: {len(data)}, Valid: {len(valid_data)}")

##############################################
# Negate statements
##############################################

rows = []
for idx, row in valid_data.iterrows():
    stmt = row["sentence_clean1"]
    neg = negate(stmt)

    rows.append({
        "id": idx,
        "original_statement": stmt,
        "negated_statement": neg
    })


##############################################
# Save Excel
##############################################

output_path = "phaseB_convertedNegate_annotators(Politiccal Fact).xlsx"
pd.DataFrame(rows).to_excel(output_path, index=False)

print("Done:", output_path)
