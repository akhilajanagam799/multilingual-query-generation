# Multilingual Query Understanding & Search Query Generation

**An AI-Powered Multilingual Query Processing System for Indian-Language Information Retrieval**

**Final-Year B.Tech Project | Indian Institute of Technology Indore**

A multilingual Natural Language Processing (NLP) system designed to understand search queries written in **English, Hindi, Romanized Hindi, and mixed Hindi-English**. The system generates and ranks bilingual search queries using large language models, neural machine translation, and multilingual sentence embeddings.

The project forms **Task 1** of the broader academic project:

*Indian-Context-Aware Multilingual and Multimodal Web Retrieval & Summarization.*

---

## 1. Overview

Users in India frequently search for information using different languages, writing systems, and combinations of languages.

For example, the same question may be expressed as:

| Language | Example |
|---|---|
| English | When was ISRO established? |
| Hindi | इसरो की स्थापना कब हुई? |
| Roman Hindi | ISRO ki sthapna kab hui? |
| Mixed Hindi-English | ISRO ki establishment kab hui? |

Traditional search systems may not consistently interpret these variations, particularly when queries contain informal transliterations, spelling differences, or code-mixed expressions.

This project addresses these challenges by transforming multilingual user inputs into structured, ranked Hindi and English search queries suitable for downstream information retrieval.

### Key Capabilities

- Language and script detection
- Roman Hindi and code-mixed query normalization
- Query intent and named entity extraction
- Hindi-English neural machine translation
- LLM-based query expansion and paraphrasing
- Candidate filtering and duplicate removal
- Multilingual semantic similarity ranking
- Structured JSON output for retrieval integration

---

## 2. Problem Statement

Information retrieval systems often rely on lexical matching or language-specific query representations.

However, users may express the same information need through different languages, scripts, and informal linguistic constructions.

This introduces several challenges:

1. **Language ambiguity:** Identifying the intended language in short or mixed-language queries.
2. **Romanization variability:** Handling expressions such as `kyu`, `kyun`, `kyo`, and `क्यों`.
3. **Code-mixing:** Understanding queries containing Hindi grammar and English terminology.
4. **Entity preservation:** Maintaining important entities such as ISRO, Chandrayaan-3, and Green Revolution.
5. **Semantic consistency:** Generating alternative queries without changing the original information need.
6. **Multilingual retrieval coverage:** Producing queries that can search both Hindi and English document collections.

The proposed system combines linguistic preprocessing, neural translation, generative AI, and multilingual semantic ranking to address these challenges.

---

## 3. Project Objectives

The objectives of this module are to:

- Detect English, Hindi, Roman Hindi, and mixed-language input.
- Normalize supported Roman Hindi expressions.
- Extract relevant entities, concepts, and user intent.
- Generate Hindi and English query representations.
- Produce multiple search-query candidates using a generative language model.
- Filter invalid, duplicate, and potentially inconsistent candidates.
- Rank candidates using multilingual semantic similarity.
- Expose structured output for downstream document retrieval.

**Scope:** This repository implements query understanding and generation. Full document retrieval, multimodal processing, summarization, and fact verification belong to subsequent components of the broader project.

---

## 4. System Architecture

```text
                       USER QUERY
                           |
                           v
                 LANGUAGE DETECTION
              English / Hindi / Roman
                     / Mixed
                           |
                           v
                  QUERY NORMALIZATION
               Roman Hindi / Code-Mixed
                           |
                           v
                 ENTITY & INTENT ANALYSIS
                           |
                           v
                 BILINGUAL TRANSLATION
                      IndicTrans2
                           |
                           v
                  QUERY GENERATION
                      Qwen3-1.7B
                           |
                           v
                  CANDIDATE FILTERING
                Entity / Intent / Quality
                           |
                           v
                   SEMANTIC RANKING
                  Multilingual MiniLM
                           |
                           v
                   RANKED QUERIES
                    Hindi + English
                           |
                           v
                    JSON OUTPUT
                           |
                           v
                 DOWNSTREAM RETRIEVAL
                         TASK 2
```

### Processing Stages

**Stage 1 — Language Detection**

The system identifies the input category using script detection and linguistic heuristics.

Supported categories include English, Hindi written in Devanagari, Roman Hindi, and mixed Hindi-English.

**Stage 2 — Query Normalization**

Input text is cleaned and normalized. Supported Roman Hindi expressions are converted into standardized forms.

The verified implementation uses a dictionary-based Roman Hindi normalization fallback.

**Stage 3 — Entity and Intent Extraction**

The system identifies important named entities and concepts, and classifies selected query intents, such as date/time questions, explanations, and impact-related questions.

**Stage 4 — Neural Machine Translation**

IndicTrans2 generates Hindi and English representations of the query.

**Stage 5 — Query Candidate Generation**

Qwen3-1.7B generates alternative search formulations using the original query, bilingual references, identified intent, and entities.

**Stage 6 — Candidate Filtering**

Heuristic rules remove duplicate candidates, reject certain malformed queries, and apply entity and intent constraints.

**Stage 7 — Semantic Ranking**

Multilingual MiniLM converts query candidates into sentence embeddings. Semantic similarity is used to rank candidate queries relative to the reference query.

**Stage 8 — Structured Output**

The final result contains ranked bilingual search queries and supporting metadata, ready for integration with the next retrieval component.

---

## 5. Models and Technologies

| Component | Model / Technology | Function |
|---|---|---|
| Language detection | Rule-based heuristics | Language and script identification |
| Query normalization | Roman Hindi dictionary fallback | Transliteration normalization |
| Machine translation | IndicTrans2 | Hindi-English translation |
| Query generation | Qwen3-1.7B | Bilingual query expansion |
| Semantic ranking | Multilingual MiniLM | Sentence embedding similarity |
| Deep learning | PyTorch | Model execution |
| NLP framework | Hugging Face Transformers | Pretrained model integration |
| Embeddings | Sentence Transformers | Multilingual text representations |
| Programming language | Python | Core implementation |
| Testing | Pytest | Automated testing |
| Execution environment | Kaggle Notebook | GPU-assisted inference |

### 5.1 Qwen3-1.7B

Qwen3-1.7B is a decoder-only transformer language model used to generate alternative search queries.

In this project, it receives the input query, translated references, intent information, and identified entities.

Its role is to generate alternative search formulations rather than answer the user's question.

### 5.2 IndicTrans2

IndicTrans2 is a neural machine translation model family designed for translation involving Indian languages.

This project uses Hindi-to-English and English-to-Hindi translation to create bilingual query representations.

### 5.3 Multilingual MiniLM

The multilingual MiniLM sentence-transformer model represents sentences as dense numerical vectors called *embeddings*.

Semantic similarity between a candidate query and the reference query is estimated using cosine similarity:

\[
\operatorname{sim}(a,b)=\frac{a\cdot b}{\|a\|\|b\|}
\]

This helps rank semantically related query candidates, although high embedding similarity does not guarantee exact meaning preservation.

### 5.4 Roman Hindi Normalization

IndicXlit was considered for transliteration. However, it was not executed in the verified Kaggle environment because of dependency compatibility constraints.

The implemented system therefore uses a dictionary-based normalization fallback for supported Roman Hindi expressions.

---

## 6. Repository Structure

```text
multilingual-query-generation/
|
└── Task1_Final_Submission/
    |
    ├── task1_engine.py
    ├── run_kaggle.py
    ├── requirements.txt
    ├── README.md
    ├── final_regression_results.json
    ├── model_integration_test.json
    |
    └── tests/
        └── test_task1.py
```

| File | Description |
|---|---|
| `task1_engine.py` | Main multilingual query generation engine |
| `run_kaggle.py` | Kaggle execution script |
| `requirements.txt` | Python dependencies |
| `final_regression_results.json` | Recorded multilingual regression results |
| `model_integration_test.json` | Recorded model integration results |
| `tests/test_task1.py` | Automated unit tests |
| `README.md` | Project documentation |

---

## 7. Installation and Setup

### 7.1 Prerequisites

The following are required for neural model execution:

- Python environment with compatible model dependencies
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- Internet access for downloading pretrained models
- Access to the required IndicTrans2 model repositories
- GPU recommended for Qwen3-1.7B inference

**Recommended execution environment:** Kaggle Notebook with NVIDIA T4 GPU.

The verified neural model pipeline was executed in Kaggle. Other environments may require dependency adjustments.

### 7.2 Clone the Repository

Open a terminal and execute:

```bash
git clone https://github.com/akhilajanagam799/multilingual-query-generation.git

cd multilingual-query-generation/Task1_Final_Submission
```

### 7.3 Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The neural pipeline depends on compatible versions of PyTorch, Transformers, IndicTransToolkit, and other supporting packages.

If installation fails because of a dependency conflict, use a compatible Python environment or reproduce the verified Kaggle setup.

### 7.4 Configure Hugging Face Authentication

Some IndicTrans2 model repositories require access approval and authentication.

Before execution, request the necessary access through Hugging Face.

For Kaggle:

1. Create or open a Kaggle Notebook.
2. Enable a GPU accelerator, preferably T4.
3. Enable internet access.
4. Add a Kaggle secret named `HF_TOKEN`.
5. Authenticate using the secret.

Example:

```python
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login

token = UserSecretsClient().get_secret("HF_TOKEN")
login(token=token)
```

Never commit Hugging Face tokens or other credentials to the repository.

---

## 8. How to Run the Project

### 8.1 Run Using the Neural Models

Import the query generation engine:

```python
from task1_engine import generate_queries

query = "ISRO ki sthapna kab hui?"

result = generate_queries(
    user_query=query,
    max_queries=6,
    mode="models"
)

print("Detected Language:", result["detected_language"])
print("Normalized Query:", result["normalized_query"])
print("Intent:", result["intent"])
print("Entities:", result["entities"])

print("\nGenerated Search Queries:")

for item in result["ranked_queries"]:
    print(
        f'{item["rank"]}. '
        f'[{item["language"]}] '
        f'{item["query"]}'
    )
```

**Recorded example output:**

```text
Detected Language: roman_hindi
Normalized Query: ISRO की स्थापना कब हुई?
Intent: date_or_time
Entities: ['ISRO']

Generated Search Queries:

1. [en] When was ISRO established?
2. [hi] ISRO की स्थापना कब हुई?
3. [en] when was isro founded?
4. [en] when did isro come into being?
```

The first execution may take additional time to download and initialize pretrained models.

### 8.2 Run in Offline Mode

The project also provides a limited offline fallback:

```python
from task1_engine import generate_queries

result = generate_queries(
    user_query="When was ISRO established?",
    max_queries=6,
    mode="offline"
)

print(result)
```

**Important:** Offline mode does not execute the full neural translation, LLM generation, or embedding-ranking pipeline.

### 8.3 Run in Kaggle

To reproduce the GPU-based workflow:

1. Open Kaggle and create a new notebook.
2. Select the T4 GPU accelerator.
3. Upload or clone the project files.
4. Install the dependencies from `requirements.txt`.
5. Authenticate with Hugging Face if required.
6. Import `generate_queries` from `task1_engine.py`.
7. Run the neural model example shown above.

The included `run_kaggle.py` provides an additional project execution script.

---

## 9. Example Queries and Results

The following examples were obtained from the final multilingual regression run.

### 9.1 English Input

**Input:**

```text
When was ISRO established?
```

**Generated queries:**

```text
1. [en] When was ISRO established?
2. [en] When was ISRO founded?
3. [hi] ISRO की स्थापना कब हुई थी?
```

### 9.2 Hindi Input

**Input:**

```text
भारत में पानी की कमी क्यों होती है?
```

**Generated queries:**

```text
1. [en] Why does India have a water shortage?
2. [en] why does india have water shortage
3. [hi] भारत में पानी की कमी क्यों होती है?
4. [en] what causes water shortage in india
5. [en] why is there water scarcity in india
6. [en] why does india face water crisis
```

### 9.3 Roman Hindi Input

**Input:**

```text
ISRO ki sthapna kab hui?
```

**Generated queries:**

```text
1. [en] When was ISRO established?
2. [hi] ISRO की स्थापना कब हुई?
3. [en] when was isro founded?
4. [en] when did isro come into being?
```

### 9.4 Mixed Hindi-English Input

**Input:**

```text
Green Revolution ka Indian farmers par kya impact hua?
```

**Generated queries:**

```text
1. [en] Green Revolution had what impact on Indian farmers?
2. [hi] हरित क्रांति का भारतीय किसानों पर क्या प्रभाव पड़ा?
3. [hi] हरित क्रांति के दौरान भारतीय किसानों के जीवन में कैसा प्रभाव रहा?
4. [hi] हरित क्रांति के बाद भारतीय किसानों के जीवन में कैसा परिवर्तन आया?
5. [hi] हरित क्रांति के बाद भारतीय किसानों के जीवन में कैसा बदलाव आया?
```

Some paraphrases may narrow the scope of the original question. This remains a known semantic-quality limitation.

---

## 10. Testing and Evaluation

The project was validated using unit tests and a four-category multilingual regression suite.

### 10.1 Unit Tests

Run:

```bash
python -m pytest -q tests/test_task1.py
```

**Verified result:**

```text
7 passed in 0.01s
```

### 10.2 Multilingual Regression Results

| Input category | Language detection | Bilingual coverage | Overall automated checks |
|---|---|---|---|
| English | Pass | Pass | Pass |
| Hindi | Pass | Pass | Pass |
| Roman Hindi | Pass | Pass | Pass |
| Mixed Hindi-English | Pass | Pass | Pass |

**Overall result: 4/4 regression cases passed.**

The regression suite checks selected functional requirements, including detected language, bilingual coverage, duplicate removal, and targeted ISRO-related meaning drift.

### 10.3 Recorded Inference Time

| Input type | Time |
|---|---:|
| English | 8.98 seconds |
| Hindi | 7.26 seconds |
| Roman Hindi | 2.76 seconds |
| Mixed Hindi-English | 12.32 seconds |

These values are individual measurements from the tested Kaggle environment. They should not be interpreted as averaged benchmark latency.

### 10.4 Evaluation Limitations

The available tests do not establish comprehensive language-detection accuracy, transliteration word accuracy, semantic equivalence, or retrieval improvement.

A larger labeled dataset and human evaluation would be required for reliable generalization metrics.

The test outputs are available in `final_regression_results.json` and `model_integration_test.json`.

---

## 11. Structured JSON Output

The system returns a structured Python dictionary that can be serialized into JSON.

A simplified example is shown below:

```json
{
  "input_query": "ISRO ki sthapna kab hui?",
  "detected_language": "roman_hindi",
  "normalized_query": "ISRO की स्थापना कब हुई?",
  "intent": "date_or_time",
  "entities": [
    "ISRO"
  ],
  "ranked_queries": [
    {
      "rank": 1,
      "language": "en",
      "query": "When was ISRO established?"
    },
    {
      "rank": 2,
      "language": "hi",
      "query": "ISRO की स्थापना कब हुई?"
    }
  ]
}
```

Additional metadata is available in the actual engine output.

### Downstream Integration

The generated search queries can be passed to **Task 2 — Multilingual Document Retrieval**.

This enables downstream components to search for relevant information using both English and Hindi query formulations.

---

## 12. Current Limitations

The current implementation has the following limitations:

1. Language detection relies on heuristics and may struggle with ambiguous queries.
2. Roman Hindi normalization uses a dictionary-based fallback.
3. Entity extraction supports selected patterns and concepts rather than comprehensive multilingual NER.
4. Generated queries may occasionally introduce subtle changes in meaning.
5. Semantic embedding similarity is not a complete factual or semantic consistency check.
6. Model execution requires suitable computational resources and compatible dependencies.
7. The current regression suite covers four representative language categories rather than a large benchmark dataset.
8. End-to-end retrieval effectiveness has not yet been measured within this module.

---

## 13. Future Scope

Planned improvements include:

- Full neural IndicXlit integration
- More robust Roman Hindi and code-mixed language detection
- Improved multilingual named entity recognition
- Stronger semantic entailment-based candidate validation
- Query diversity and coverage optimization
- Human evaluation of semantic preservation
- Retrieval-based evaluation using Precision@K and Recall@K
- Support for additional Indian languages
- Model quantization and inference optimization
- Integration with multilingual document retrieval and summarization
- API-based deployment for downstream applications

---

## 14. Academic Project Information

| Field | Details |
|---|---|
| Project title | Indian-Context-Aware Multilingual and Multimodal Web Retrieval & Summarization |
| Module | Task 1 — Multilingual Query Understanding and Search Query Generation |
| Institution | Indian Institute of Technology Indore |
| Program | Bachelor of Technology |
| Project category | Final-Year Undergraduate Project |
| Primary language | Python |
| Domain | Natural Language Processing, Generative AI, Information Retrieval |

---

## 15. Author

**Janagam Akhila**

B.Tech — Indian Institute of Technology Indore

GitHub: [akhilajanagam799](https://github.com/akhilajanagam799)

Project Repository: [Multilingual Query Generation](https://github.com/akhilajanagam799/multilingual-query-generation)

---

## 16. Project Status

**Core implementation completed and functionally tested.**

- 7/7 unit tests passed.
- 4/4 multilingual regression cases passed.
- Neural translation, query generation, and semantic ranking integrated.
- Structured JSON output available for downstream retrieval.
- Further semantic-quality and retrieval benchmarking remain future work.

*Developed as part of an undergraduate research and development project at IIT Indore.*
