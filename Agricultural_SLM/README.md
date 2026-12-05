# Agricultural SLM Assistant

A research prototype for multilingual agricultural question understanding and evidence-grounded answers. The workflow uses KCC question/answer data (the project owner identifies the source as [data.gov.in](https://data.gov.in/)), a Qwen2.5-0.5B-Instruct model with LoRA fine-tuning, multilingual sentence embeddings, FAISS retrieval over agricultural PDF references, and a Gradio interface.

## Features
- Heuristic crop detection for rice, wheat, cotton, tomato, groundnut, maize, sugarcane, and potato.
- Heuristic language and Native/Roman script detection.
- Ten agricultural query categories.
- Multilingual semantic retrieval from indexed PDF references.
- Evidence-constrained answers, source/page display, and an abstention fallback.
- Gradio web interface.

## Repository contents
| File | Purpose |
|---|---|
| `demo.py` | Runnable Gradio demo and RAG inference |
| `requirments.txt` | Dependency list (filename retained as requested) |
| `model_card.md` | Model description, evaluation, limitations, safeguards |
| `labeling_notes.md` | Data cleaning, labels, and annotation guidance |
| `project_report.md` | Project report based on the supplied notebook and metric artifacts |

## Requirements
- Python 3.10–3.12 recommended.
- A CUDA GPU is recommended for model inference; CPU mode may be slow and memory-intensive.
- Internet access on first run to download the base model and embedding model from Hugging Face, unless cached locally.
- A compatible PyTorch build. Install the appropriate CPU/CUDA wheel from the official PyTorch installation selector before installing the remaining packages.

## Expected project layout
Place the files and generated model/index artifacts in a project directory like this:

```text
Agricultural_SLM/
├── demo.py
├── requirments.txt
├── README.md
├── model_card.md
├── labeling_notes.md
├── project_report.pdf
├── models/
│   └── final_adapter/             # PEFT adapter_config.json + adapter weights
└── knowledge_base/
    └── vector_database/
        ├── chunks.json            # list of {text, source_file, page_number, ...}
        └── knowledge.index        # FAISS index matching chunks.json order
```

The uploaded `Advisory_knowledge.zip` contains source PDFs, not the generated FAISS index. Build the index using the PDF-indexing stage in the original Colab notebook or your own validated indexing pipeline. The trained adapter and index are not included in this documentation package.

## Installation

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# First install a PyTorch build compatible with your machine/CUDA.
pip install -r requirments.txt
```

## Run the demo

```bash
python demo.py
```

Open the local Gradio URL printed in the terminal. To create a publicly accessible temporary Gradio share link (use only with non-sensitive data):

```bash
python demo.py --share
```

If the project directory or adapter is elsewhere, set environment variables:

```bash
# Windows PowerShell
$env:AGRI_SLM_ROOT="D:\\path\\to\\Agricultural_SLM"
$env:AGRI_ADAPTER_DIR="D:\\path\\to\\final_adapter"
python demo.py
```

```bash
# macOS/Linux
export AGRI_SLM_ROOT="/path/to/Agricultural_SLM"
export AGRI_ADAPTER_DIR="/path/to/final_adapter"
python demo.py
```

The base model and embedding model can also be overridden with `AGRI_BASE_MODEL` and `AGRI_EMBED_MODEL`.

## How the demo works
1. Detect crop, language, script, and query category from the farmer's question.
2. Encode the question with `paraphrase-multilingual-MiniLM-L12-v2`.
3. Search the FAISS index and rank matching chunks, applying crop/topic boosts.
4. Provide retrieved evidence to Qwen and request an answer grounded only in that evidence.
5. Display the answer and source filename/page. If no relevant chunk is found, return a KVK/Kisan Call Centre fallback.

Similarity is a retrieval score, not an answer-accuracy percentage or probability. Always inspect the cited reference before acting on advice.

## Dataset provenance
The project owner states that the KCC combined dataset was downloaded from data.gov.in. Before final publication, add the exact data.gov.in dataset title, catalogue/resource ID, resource URL, retrieval date, licence, and version. These fields were not present in the supplied notebook or metric files and are intentionally not guessed here. Follow the portal's current terms and any dataset-specific attribution requirements.

## Evaluation snapshot
The supplied metrics report, on 100 evaluation samples:
- Crop accuracy: 88%
- Query-category accuracy: 70%
- Query-category macro-F1: 0.7364

The project report and model card contain the split details, comparisons, training measurements, and limitations. Treat these as the recorded experimental results, not a production guarantee.

## Safety and responsible use
- Prototype only; not a replacement for KVK/agricultural extension professionals.
- Chemical, pesticide, and dosage advice must be verified against current official product labels and local expert recommendations.
- Do not use an answer without checking the cited source, date, crop, and region.
- Keep the abstention path enabled when evidence is insufficient.
- Do not upload private farmer information to a public demo link.

## References and Data Sources

### 1. Farmer Query Dataset

**Kisan Call Centre (KCC) – Transcripts of Farmers' Queries and Answers**

- Publisher: Ministry of Agriculture and Farmers Welfare, Government of India
- Platform: Open Government Data (OGD), data.gov.in
- Dataset catalogue: https://data.gov.in/datasets_webservices/datasets/6622307
- Related catalogue: https://data.gov.in/catalog/district-wise-and-month-wise-queries-farmers-kisan-call-centre-kcc
- Local dataset file: `KCC_Combined_Dataset.csv`
- Purpose: Farmer query classification, crop identification and question-answer training.

Note: The project uses a processed CSV. Confirm that the downloaded resource corresponds to the linked catalogue before claiming exact resource-level provenance. Check the resource's applicable terms before redistribution.

### 2. Agricultural Advisory Knowledge Base

The following PDF documents were included in the project's advisory knowledge base:

| PDF file | Subject / reference |
|---|---|
| `ICAR-En-Kharif-Agro-Advisories-for-Farmers-2025.pdf` | ICAR Kharif crop advisories for farmers |
| `ICAR Eng Annual Report_2024-25.pdf` | ICAR Annual Report 2024–25 |
| `Report_on_Evaluation_of_PMFBY.pdf` | Evaluation of Pradhan Mantri Fasal Bima Yojana |
| `SAP XII Plan-West Bengal.pdf` | West Bengal State Agriculture Plan, XII Five Year Plan |
| `Rice.pdf` | Rice-related agricultural reference |
| `RRSTZ-2017-2018.pdf` | Reference document supplied in the knowledge base |
| `Water-Quality-Vs-Crop-Quality.pdf` | Water quality and crop quality |
| `New Schemes-english_.pdf` | Agricultural schemes reference |
| `SCHEMES.pdf` | Government schemes reference |
| `1788256900.Contingent Plan.pdf` | Contingency planning reference |
| `1_2_3_merged.pdf` | Combined reference document supplied in the knowledge base |

### 3. Verified Official Reference Links

1. **ICAR – Kharif Agro-Advisories for Farmers 2025**  
   https://icar.gov.in/en/icar-kharif-agro-advisories-farmers-2025

2. **ICAR – Annual Reports**  
   https://www.icar.org.in/en/annual-report

3. **PMFBY – Evaluation Report**  
   https://pmfby.gov.in/compendium/General/Report_on_Evaluation_of_PMFBY.pdf

4. **West Bengal State Agriculture Plan (XII Plan)**  
   https://ir.nbu.ac.in/server/api/core/bitstreams/f0911615-352e-4afb-9ec3-8d282bac3d09/content

### 4. Usage and Attribution

- The KCC dataset is used for research and model development.
- The ICAR Kharif Agro-Advisories 2025 publication permits free use and sharing for non-commercial purposes with proper acknowledgement.
- For other advisory PDFs, users should check the original publisher's copyright and reuse terms before redistribution.
- The project uses the documents as a retrieval knowledge base; the original publications remain the property of their respective publishers.

### 5. Knowledge Base Processing

The advisory PDFs were processed using PyMuPDF, with OCR applied when extracted page text was insufficient. Extracted content was divided into overlapping text chunks, embedded using a multilingual sentence-transformer model and indexed with FAISS for retrieval-augmented question answering.

