# Labeling Notes — Agricultural Advisory SLM

## 1. Purpose

These notes describe how labels and metadata are represented in the Agricultural Advisory SLM project. The project uses the Kisan Call Centre (KCC) farmer-query dataset for crop identification, query-category classification and question-answer training. A separate collection of agricultural advisory PDFs is used as a retrieval knowledge base.

These notes document the processing and label conventions visible in the supplied project notebook. They are not a substitute for a human annotation handbook: the supplied materials do not contain a separate record-by-record manual annotation protocol or adjudication log.

## 2. Structured Dataset

- **Input file:** `KCC_Combined_Dataset.csv`
- **Reported source:** data.gov.in / Kisan Call Centre data
- **Raw records:** 50,000
- **Records after required-field and blank-text filtering:** 48,630
- **Records after exact duplicate removal:** 48,630

The notebook removes rows with missing `querytext` or `kccans`, normalises whitespace in both fields, and excludes rows that become blank. It then applies `drop_duplicates()`. No additional exact duplicates were removed by that final operation.

> Provenance note: The exact data.gov.in resource URL/ID, download date and resource-level licence were not recorded in the supplied notebook. Verify these against the exact downloaded resource before redistributing the dataset or making licence claims.

## 3. Field and Label Definitions

| Field | Meaning in this project | Handling |
|---|---|---|
| `querytext` / `question` | Farmer's original question or query | Required for classification and QA; whitespace cleaned |
| `kccans` / `answer` | KCC response associated with the query | Required for QA training; whitespace cleaned |
| `crop` | Crop label associated with the query | Required for classification examples when present |
| `category` / `query_category` | KCC query-topic/category label | Required for classification examples when present |
| `querytype` / `specific_entity` | Query-type or more specific entity field | Missing values are represented as `Unknown` in the classification target |
| `statename` | State associated with the record | Used as contextual metadata; missing QA state is set to `Unknown` |
| `districtname`, `blockname` | Geographic metadata | Retained where present |
| `season`, `sector` | Agricultural/context metadata | Retained and standardised where present |
| `question_norm` | Normalised version of the question used for grouping | Lowercase and whitespace-normalised; used for split-leakage checks |

Column names are lowercased and known aliases are mapped to the notebook's standard names. Label-like metadata fields (`crop`, `category`, `querytype`, `statename`, `districtname`, `season`, and `sector`) are whitespace-cleaned. ASCII values are converted to title case; non-ASCII values are retained after whitespace cleaning.

## 4. Classification Label Rules

### 4.1 Crop labels

The notebook includes a keyword-based crop map that recognises several crop names and their variants across Devanagari, other Indic scripts represented in the map, and Roman transliterations. Examples visible in the implementation include:

| Crop output | Example recognised forms |
|---|---|
| `rice` | धान, चावल, भात, dhaan, dhan, bhat |
| `wheat` | गेहूँ, गेहूं, gehu, gehun |
| `cotton` | कपास, कापूस, kapas, kapaas |
| `tomato` | टमाटर, टोमॅटो, tamatar, tomato |
| `groundnut` | मूंगफली, भुईमूग, moongfali, mungfali |
| `maize` | मक्का, मका, makka, maize, corn |
| `sugarcane` | गन्ना, ऊस, ganna, sugarcane |
| `potato` | आलू, बटाटा, aloo, batata, potato |

The crop map is a deterministic keyword lookup used by the prediction pipeline. If no listed crop term is found, the function returns `unknown`. It should not be interpreted as proof that the query has no crop; it means the crop was not recognised by the current map.

### 4.2 Query-category labels

The notebook defines the following valid category names and keyword families:

| Category label | Indicative concepts/keywords in the rules |
|---|---|
| `scheme_information` | Schemes, subsidy, insurance, loan, grants, PM-Kisan and related terms |
| `weather_advisory` | Weather, rain and rainfall |
| `seed_variety` | Variety, improved seed, cultivar and seed terms |
| `irrigation` | Irrigation and watering-time terms |
| `weed_management` | Weeds and weed-control terms |
| `nutrient_management` | Fertiliser, manure, urea, potash, zinc and nutrient terms |
| `chemical_recommendation` | Dose/quantity, pesticide, fungicide and medicine-related terms |
| `pest_management` | Insects and pest terms |
| `disease_management` | Crop disease, spots, rust, blight and rot terms |
| `general_cultivation` | Sowing, harvesting and general cultivation terms |

The keyword list includes Indic-script terms and Roman spellings/transliterations. The table above describes the rule categories; it does not define a complete language dictionary.

### 4.3 Rule precedence and fallback

- The rule functions check category keyword groups in the order in which they appear in `CATEGORY_RULES`.
- The rules-only classifier returns the first matching category.
- If no rule matches, the rules-only function returns `unknown_rule_miss`.
- The hybrid classifier uses the first matching rule; if no rule matches, it falls back to the LoRA language-model classifier.
- The LLM-only classifier accepts a category only if it can be mapped to one of the valid category labels. If it cannot parse a valid category, the implementation falls back to `general_cultivation`.

Because the hybrid classifier uses ordered rules, overlapping keywords may be assigned to the first matching category. Review ambiguous examples rather than assuming that the first rule is always the semantically best label.

## 5. Training Example Construction

The notebook constructs two task types:

1. **Classification examples**
   - Required fields: query text, crop and category.
   - Target fields: `crop`, `query_category` and `specific_entity`.
   - `specific_entity` is populated from `querytype`, with missing values represented as `Unknown`.

2. **Question-answer examples**
   - Required fields: query text and KCC answer.
   - Context includes crop and state where available.
   - The KCC answer is used as the target answer/reference.

The project therefore uses the existing KCC `crop` and `category` fields as supervised labels; the notebook does not show a separate manual relabelling exercise for the full dataset.

## 6. Advisory PDF Knowledge-Base Labels

The advisory PDFs are used as retrieval sources rather than as rows in the KCC classification dataset. The notebook extracts page text, uses OCR when extracted text is too short, and splits content into chunks of 350 words with 70-word overlap.

Each chunk carries metadata fields including:

- `source_file`
- `page_number`
- `chunk_number`
- `text`
- `crop`
- `topic`
- `review_status`

Newly extracted chunks are initially marked `pending`. The notebook explicitly assigns the following metadata to chunks from `ICAR-En-Kharif-Agro-Advisories-for-Farmers-2025.pdf` on pages 107, 108 and 109:

- `crop`: `Rice`
- `topic`: `Rice Disease Management`
- `review_status`: `approved`

This is the only explicit manual/curated chunk approval rule visible in the supplied notebook. Do not assume that every other chunk has been manually reviewed or approved. The notebook reports 2,717 indexed chunks.

## 7. Train / Validation / Test Separation

Classification records are split by `question_norm` using `GroupShuffleSplit`, so identical normalised question strings are kept in the same partition.

Recorded partition sizes:

| Partition | Records |
|---|---:|
| Training | 40,835 |
| Validation | 4,399 |
| Test | 3,396 |

The notebook reports zero normalised-question overlap between the train, validation and test partitions. This check does not establish that paraphrases, semantically similar questions, duplicated answers or material appearing in model pretraining are absent from multiple sources.

## 8. Annotation and Quality-Control Recommendations

For any additional manual labelling or correction, use the following review guidance. These are recommendations for future annotation and are not claims about steps already completed:

1. Read the full farmer question before assigning crop or category.
2. Assign a crop only when it is explicitly stated or unambiguously identifiable from the question. Otherwise use `unknown`/unresolved rather than guessing.
3. Choose the single best-supported category from the ten category labels listed above. If a query genuinely spans multiple topics, record the primary intent consistently and flag it for review rather than silently creating a new label.
4. Distinguish a request about a pest (`pest_management`) from a request about a plant disease (`disease_management`). Use `chemical_recommendation` when the central intent is a chemical/product or dose recommendation, not merely because a pesticide is mentioned in passing.
5. Preserve the original question and answer text. Do not rewrite the source response to make it appear more complete or authoritative.
6. Mark unclear, conflicting or insufficiently contextual examples for human review. Do not infer a pesticide dose, fertiliser rate, diagnosis or treatment from incomplete text.
7. For PDF chunks, retain the source filename and page number so retrieved information can be traced to the original document. Only mark a chunk approved after checking its text and metadata against the source page.
8. Record corrections, reviewer identity/role, review date and reason in a separate annotation log if manual review is undertaken.

## 9. Known Limitations

- The notebook does not provide a complete human labelling guideline, annotator agreement score, adjudication procedure or row-level annotation history.
- The category keyword rules are heuristic and may miss synonyms, spelling variants, regional vocabulary and context-dependent meanings.
- Some categories overlap in ordinary farmer language, especially pest/disease management and chemical recommendations.
- The crop keyword map covers selected crops and variants, not every crop grown in India.
- `unknown` and `unknown_rule_miss` are system fallback outputs; they are not original KCC category labels.
- The recorded split audit checks exact normalised-question grouping, not semantic near-duplicates or external pretraining contamination.
- The advisory PDF chunks are not all documented as human-reviewed; only the specified ICAR rice-disease pages are explicitly marked approved in the notebook.

## 10. Source and Implementation Note

Prepared from the supplied project notebook (`Demo.ipynb - Colab.pdf`) and the supplied advisory knowledge-base archive. The notes describe the implementation visible in those materials. Where a manual annotation procedure or source licence was not documented, no such procedure or licence is assumed.
