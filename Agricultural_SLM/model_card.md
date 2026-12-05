# Model Card — Agricultural SLM Assistant

## Summary
An experimental agricultural question-understanding and evidence-grounded question-answering system. The workflow combines a small instruction-tuned language model, rule-based metadata detection, multilingual dense retrieval, a FAISS vector index, and a Gradio interface.

## Intended use
- Categorise farmer questions into agricultural advisory topics.
- Detect a supported crop, language, and writing script from a question.
- Retrieve relevant passages from supplied agricultural reference documents.
- Generate a short answer constrained to retrieved evidence, with an abstention response when evidence is missing.

It is a prototype/research aid, not a substitute for a qualified agronomist, KVK, extension officer, or official government advisory.

## Model components
| Component | Configuration evidenced in the project |
|---|---|
| Base language model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Fine-tuning | PEFT LoRA; rank 8, alpha 16, dropout 0.05; target modules `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Trainable parameters | 1,081,344 of 495,114,112 (about 0.2184%) |
| Embedding model | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Vector search | FAISS `IndexFlatIP` with normalized embeddings (inner product approximates cosine similarity) |
| Knowledge chunking | 350 words per chunk, 70-word overlap |
| User interface | Gradio |

The notebook's RAG answer-generation path explicitly disables the LoRA adapter when generating an evidence-grounded response. The adapter is used in the fine-tuned/classification workflow. Confirm this distinction when reproducing or changing the system.

## Data
The project notebook reports a 50,000-row Kisan Call Centre (KCC) combined CSV. After dropping rows missing question/answer text, normalising whitespace, removing empty strings, and deduplicating, it reports 48,630 rows. The user identifies the dataset source as **data.gov.in**. The exact catalogue title, resource URL, download date, licence, and version were not present in the supplied project artifacts and must be recorded by the dataset owner before redistribution.

The separate knowledge base contains agricultural PDFs, including ICAR and scheme/advisory materials. These documents are indexed separately from the KCC CSV. The supplied archive includes, among others, ICAR Kharif Agro-Advisories for Farmers 2025, ICAR annual report 2024–25, rice-related references, and scheme/evaluation documents.

## Training and split details
- Classification examples are derived from question text and available crop/category/query-type fields.
- Answer-generation examples use the KCC answer as the reference answer.
- Group-based split uses normalised question text to reduce repeated-question leakage.
- Recorded classification split: 40,835 train; 4,399 validation; 3,396 test.
- Recorded overlap audit: zero normalised-question overlap across train/validation, train/test, and validation/test.
- The notebook training run used 10,000 classification examples, 2 epochs, learning rate 3e-4, effective batch size 16 (per-device batch 8 × accumulation 2), cosine schedule, and 38 warmup steps.

## Reported evaluation
On a 100-example evaluation set, the supplied metrics report:
- Crop accuracy: **0.88**
- Query-category accuracy: **0.70**
- Query-category macro-F1: **0.7364**
- Native-script subset: n=51, crop accuracy 0.8627, category macro-F1 0.698
- Roman-script subset: n=49, crop accuracy 0.8980, category macro-F1 0.6867

The reported pure LoRA LLM-only classifier performed substantially worse on this small test: category accuracy 0.07, macro-F1 0.0131, crop accuracy 0.02. The rules/hybrid path is therefore the stronger reported classification route in the supplied evaluation. The TF-IDF baseline reports zero accuracy and macro-F1 in the supplied metrics; this should be investigated rather than treated as a universal baseline result.

Training history records 10,000 training samples, 2 epochs, 1,250 steps, 1,215.79 seconds, peak VRAM 6.76 GB, training loss 0.3539, and validation loss 0.3168. A separate sample records RAG latency 8.487 seconds and peak GPU use 1.43 GB; these are single-run observations, not service-level guarantees.

## Limitations and risks
- The 100-example evaluation is small and may not represent regional, seasonal, crop, or language distributions.
- The language/script detector is heuristic. Devanagari Hindi/Marathi and Romanised Indic language identification can be ambiguous; code-mixed inputs may be misidentified.
- Crop detection and category rules depend on a finite synonym/keyword list. Unseen spellings and crops may be missed.
- Similarity scores are retrieval scores, not calibrated probabilities, confidence scores, or answer correctness measures.
- PDF OCR and text extraction can introduce errors. Retrieved passages may be incomplete, outdated, or regionally inapplicable.
- The project contains chemical and pesticide-related content. Never apply a product, dose, or treatment solely because a generated answer states it. Verify current local registration, label directions, crop stage, safety precautions, and official extension advice.
- The system may produce unsupported statements despite evidence prompting. Human review and source inspection are required before operational use.
- No formal fairness, safety, robustness, privacy, or field-impact evaluation is supplied.

## Recommended safeguards
1. Display source filename and page with every answer.
2. Preserve abstention when no sufficiently relevant evidence is retrieved.
3. Require agronomist review for chemical, dosage, disease, and scheme eligibility recommendations.
4. Track reference publication date, geography, crop, and review status.
5. Evaluate on a larger, independently labelled, regionally stratified test set and report per-class metrics.
6. Do not present retrieval similarity as an accuracy percentage.

## Reproducibility
Use the accompanying `demo.py`, install `requirments.txt`, and provide the trained adapter plus `knowledge_base/vector_database/chunks.json` and `knowledge.index`. Model weights and datasets are not bundled in this documentation package. The notebook uses Google Colab/Drive paths; set `AGRI_SLM_ROOT` and `AGRI_ADAPTER_DIR` for another environment.

## License and attribution
The exact data.gov.in resource licence and licences/terms for each PDF and pretrained model were not included in the supplied artifacts. Check and record each upstream licence and attribution requirement before sharing data, model weights, or derived outputs.
