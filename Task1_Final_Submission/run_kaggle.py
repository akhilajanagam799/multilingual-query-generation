"""Run in Kaggle after extracting the project ZIP into /kaggle/working."""
import json
from pathlib import Path
from task1_engine import generate_queries

questions = [
    "When was ISRO established?",
    "bharat me pani ki kami kyu hai?",
    "भारत में जल संरक्षण क्यों जरूरी है?",
    "Green Revolution ka Indian farmers par kya impact hua?",
]
out = Path("kaggle_model_outputs.json")
results = []
for question in questions:
    print("Running:", question, flush=True)
    result = generate_queries(question, max_queries=8, mode="models")
    results.append(result)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Generated", len(result["search_queries"]), "queries", flush=True)
print("Saved:", out.resolve())
