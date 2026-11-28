# Multilingual Query Understanding and Search Query Generation

## Overview
Task 1 of the Indian-Context-Aware Multilingual and Multimodal
Web Retrieval and Summarization project.

## Supported inputs
- English
- Hindi (Devanagari)
- Roman Hindi
- Mixed Hindi-English

## Pipeline
Language detection -> normalization -> IndicTrans2 translation
-> Qwen3-1.7B query generation -> entity/intent validation
-> multilingual MiniLM ranking -> JSON output.

Roman-Hindi normalization uses a dictionary fallback.
IndicXlit is optional and was not executed in the verified Kaggle run.

## Models
- Qwen/Qwen3-1.7B
- ai4bharat/indictrans2-indic-en-dist-200M
- ai4bharat/indictrans2-en-indic-dist-200M
- sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

IndicTrans2 model access may require Hugging Face authorization.

## Installation
pip install -r requirements.txt

## Python usage
from task1_engine import generate_queries

result = generate_queries(
    "ISRO ki sthapna kab hui?",
    max_queries=6,
    mode="models"
)

## Offline mode
result = generate_queries(
    "When was ISRO established?",
    mode="offline"
)

Offline mode is a limited fallback, not a neural equivalent.

## Evaluation
- 7 existing unit tests passed.
- 4/4 language-category regression checks passed.
- Results are stored in final_regression_results.json.

These checks are not a full benchmark or retrieval evaluation.
Semantic equivalence is not guaranteed for every paraphrase.

## Downstream integration
The JSON result includes:
- input_query
- detected_language
- normalized_query
- intent
- entities
- ranked_queries
- search_queries
- executed_models

Task 2 can consume search_queries for retrieval.
