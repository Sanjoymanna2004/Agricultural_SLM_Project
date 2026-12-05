# Project Report: Agricultural SLM Assistant

## Abstract
This project develops an experimental multilingual agricultural advisory assistant using Kisan Call Centre (KCC) question/answer data and a separate document knowledge base. It combines question metadata detection, agricultural query categorisation, LoRA adaptation of a compact instruction model, multilingual sentence embeddings, FAISS retrieval, evidence-constrained answer generation, and a Gradio demo. The project owner states that the KCC dataset was obtained from data.gov.in. The supplied artifacts do not contain the exact portal catalogue/resource identifier or licence, so those details remain to be added to the final submission.

## 1. Problem statement
Farmers submit questions using different crop names, local-language scripts, Romanised text, and varied agricultural terminology. A useful assistant should identify the crop and advisory topic, retrieve relevant official/reference material, provide a concise answer grounded in that material, and abstain when it cannot find sufficient evidence.

## 2. Objectives
- Prepare and clean the KCC combined dataset.
- Create classification and answer-generation training examples.
- Reduce repeated-question leakage through group-based data splitting.
- Fine-tune a small instruction model using parameter-efficient LoRA.
- Index agricultural PDF references for semantic retrieval.
- Detect crop, language, script, and query category.
- Generate concise answers with source/page references and a KVK/Kisan Call Centre fallback.
- Evaluate classification performance and demonstrate the workflow through Gradio.

## 3. Data sources
### 3.1 KCC dataset
The notebook reads `KCC_Combined_Dataset.csv` and records 50,000 rows. It uses question text, KCC answer, crop, category, query type, state, district, season, and sector where available. The user confirms the dataset source as data.gov.in. The exact data.gov.in dataset title, resource ID, URL, download date, and licence are not present in the uploaded materials; they should be appended from the original download page.

### 3.2 Reference knowledge base
The uploaded advisory archive contains 11 PDF documents, including ICAR Kharif Agro-Advisories for Farmers 2025, ICAR Annual Report 2024–25, rice references, scheme documents, PMFBY evaluation material, and a West Bengal State Agriculture Plan. The notebook extracts PDF text page by page, falls back to Tesseract OCR when extracted text is shorter than 20 characters, and chunks content into 350 words with 70-word overlap. Each chunk retains source filename and page number.

## 4. Data preparation
Column aliases are normalised, question/answer nulls and blanks are removed, whitespace is cleaned, exact duplicates are dropped, and selected metadata labels are standardised. The recorded progression is:

| Stage | Rows |
|---|---:|
| Raw input | 50,000 |
| After missing/blank question-answer removal | 48,630 |
| After exact duplicate removal | 48,630 |

Classification data requires question, crop, and category. Answer-generation examples pair the question and contextual metadata with the KCC answer. Normalised questions are used as split groups.

## 5. Dataset splitting
`GroupShuffleSplit` is used to reduce normalised-question overlap. The recorded classification split is:

| Partition | Rows | Approx. share |
|---|---:|---:|
| Train | 40,835 | 84.0% |
| Validation | 4,399 | 9.1% |
| Test | 3,396 | 7.0% |

The saved leakage audit reports zero overlap for train-validation, train-test, and validation-test. Percentages are rounded and may not sum exactly to 100%.

## 6. Model architecture and implementation
### 6.1 Classification and question understanding
A Qwen2.5-0.5B-Instruct model is adapted with PEFT LoRA. The recorded configuration uses rank 8, alpha 16, dropout 0.05, and attention projection targets `q_proj`, `k_proj`, `v_proj`, and `o_proj`. Crop detection uses multilingual keyword aliases. Category detection uses ordered agricultural keyword rules; the hybrid route can use the model when rules do not match. Language and script detection are heuristic.

### 6.2 Training configuration
The recorded training run uses 10,000 training examples, 2 epochs, learning rate 3e-4, cosine scheduling, 38 warmup steps, per-device training batch 8, evaluation batch 16, gradient accumulation 2, and fp16. It completed 1,250 steps in 1,215.79 seconds, with peak VRAM 6.76 GB. Recorded train loss is 0.3539 and validation loss 0.3168.

### 6.3 Retrieval-augmented generation
The embedding model is `paraphrase-multilingual-MiniLM-L12-v2`. Normalised vectors are stored in a FAISS inner-product index. Retrieval ranks relevant chunks using embedding similarity with additional crop/topic keyword boosts. The RAG prompt instructs the language model to answer only from retrieved evidence, keep the answer within 80 words, and return an insufficient-information response when evidence is not relevant. The notebook's RAG generation path disables the LoRA adapter; note this implementation detail when interpreting which model weights generate the final answer.

### 6.4 User interface
The Gradio interface accepts a farmer question and optional crop, language, and script overrides. It returns detected metadata, predicted category, a short grounded answer, and a table of retrieved source filenames/pages with similarity values.

## 7. Evaluation results
The supplied `classification_metrics_100.json` reports the following results on 100 test samples:

| Metric | Result |
|---|---:|
| Crop accuracy | 88.00% |
| Query-category accuracy | 70.00% |
| Query-category macro-F1 | 0.7364 |

By script:

| Script | Samples | Crop accuracy | Category macro-F1 |
|---|---:|---:|---:|
| Native | 51 | 86.27% | 0.6980 |
| Roman | 49 | 89.80% | 0.6867 |

The supplied comparison file reports:

| System | Category accuracy | Category macro-F1 | Crop accuracy |
|---|---:|---:|---:|
| Proposed Qwen + Hybrid Classifier | 0.70 | 0.7364 | 0.88 |
| Out-of-Model Rules-Only Classifier | 0.70 | 0.7364 | 0.88 |
| Pure LoRA LLM-Only Classifier | 0.07 | 0.0131 | 0.02 |
| TF-IDF Char (2–5) + Logistic Regression | 0.00 | 0.0000 | Not reported |

These values are reproduced from the supplied metrics artifacts. The equality of hybrid and rules-only metrics suggests the rules handled the evaluated examples without measurable benefit from the LLM fallback. The very low TF-IDF and LLM-only scores merit investigation of label encoding, evaluation alignment, and test-set construction before drawing broad conclusions. A 100-example test is preliminary and insufficient for production claims.

The saved runtime sample reports RAG latency of 8.487 seconds and peak GPU use of 1.43 GB for one sample. It is not a benchmark of throughput or tail latency.

## 8. Discussion
The results indicate that simple domain keyword rules plus multilingual crop aliases can be competitive on the small supplied evaluation set. The retrieval component provides traceable source passages and a path to abstention, which is important for agricultural advice. However, heuristic metadata detection, uneven category performance, small evaluation size, possible OCR errors, and changing local recommendations remain important limitations.

## 9. Limitations
- Only 100 examples are reported in the detailed evaluation artifact.
- The dataset's exact data.gov.in resource metadata and licence are not in the supplied files.
- Category and crop rules have finite vocabularies and may fail on dialects, misspellings, and new crops.
- Hindi and Marathi share Devanagari; Romanised Indic language identification is heuristic.
- Similarity is not answer confidence or factual accuracy.
- PDF extraction/OCR may introduce errors, and the indexed references may not be current for every region.
- No field trial, expert adjudication, safety audit, or comprehensive multilingual evaluation is supplied.
- Chemical and pesticide advice requires current label and local expert verification.

## 10. Future work
1. Add the exact data.gov.in catalogue/resource ID, download URL/date, licence, and dataset version.
2. Expand evaluation to a larger, independently labelled and regionally stratified test set.
3. Report per-class precision, recall, F1, confusion matrices, and calibration/abstention metrics.
4. Improve language identification and code-mixed/romanised text support.
5. Add chunk review workflow, publication dates, region/crop metadata, and expert approval tracking.
6. Evaluate retrieval recall and answer groundedness separately from classification.
7. Add safety checks and mandatory expert review for pesticide/dosage recommendations.
8. Compare base-model and adapter-enabled answer generation under controlled tests.

## 11. Conclusion
The project demonstrates an end-to-end prototype for agricultural question understanding and reference-grounded advisory generation. The saved results show 88% crop accuracy and 70% query-category accuracy on the supplied 100-example evaluation. These results are promising for a prototype but require larger independent evaluation, stronger language handling, verified source provenance, and agronomist review before deployment.

## 12. Reproducibility and artifact map
- `demo.py`: Gradio inference demo and retrieval pipeline.
- `requirments.txt`: Python dependencies.
- `model_card.md`: model scope, components, metrics, and risks.
- `labeling_notes.md`: source fields, label schema, cleaning, and review guidance.
- `README.md`: setup and run instructions.

The demo expects model adapter files and prebuilt FAISS/chunk files under the project root. Those trained weights and generated index artifacts are not included in this documentation bundle.
