#!/usr/bin/env python3
"""Agricultural SLM Assistant: Gradio demo for multilingual crop/query classification and RAG."""
from __future__ import annotations
import argparse, json, os, re
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
import gradio as gr
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(os.getenv("AGRI_SLM_ROOT", Path(__file__).resolve().parent))
KB_DIR = ROOT / "knowledge_base"
VECTOR_DIR = KB_DIR / "vector_database"
CHUNKS_FILE = VECTOR_DIR / "chunks.json"
INDEX_FILE = VECTOR_DIR / "knowledge.index"
ADAPTER_DIR = Path(os.getenv("AGRI_ADAPTER_DIR", ROOT / "models" / "final_adapter"))
BASE_MODEL = os.getenv("AGRI_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
EMBED_MODEL = os.getenv("AGRI_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

CROP_MAP = {
    "धान":"rice", "चावल":"rice", "भात":"rice", "dhan":"rice", "dhaan":"rice", "bhat":"rice",
    "गेहूँ":"wheat", "गेहूं":"wheat", "गहू":"wheat", "gehu":"wheat", "gehun":"wheat", "gahu":"wheat",
    "कपास":"cotton", "कापूस":"cotton", "kapus":"cotton", "kapaas":"cotton", "kapas":"cotton",
    "टमाटर":"tomato", "टोमॅटो":"tomato", "tamatar":"tomato", "tomato":"tomato",
    "मूंगफली":"groundnut", "भुईमूग":"groundnut", "moongfali":"groundnut", "mungfali":"groundnut",
    "मक्का":"maize", "मका":"maize", "makka":"maize", "maka":"maize", "maize":"maize", "corn":"maize",
    "गन्ना":"sugarcane", "ऊस":"sugarcane", "ganna":"sugarcane", "sugarcane":"sugarcane",
    "आलू":"potato", "बटाटा":"potato", "aloo":"potato", "batata":"potato", "potato":"potato",
}
CATEGORY_RULES = [
    ("scheme_information", ["योजना", "सब्सिडी", "बीमा", "लोन", "अनुदान", "पीएम किसान", "yojana", "subsidy", "insurance", "scheme"]),
    ("weather_advisory", ["मौसम", "बारिश", "वर्षा", "पावसा", "हवामान", "mausam", "barish", "paus", "weather", "rain"]),
    ("seed_variety", ["किस्म", "वैरायटी", "उन्नत बीज", "जाती", "वाण", "बियाणे", "variety", "beej", "seed"]),
    ("irrigation", ["सिंचाई", "सिंचन", "sinchai", "sinchan", "paani kab", "pani kab", "irrigation"]),
    ("weed_management", ["खरपतवार", "तण", "निंदण", "kharpatwar", "nindan", "weed"]),
    ("nutrient_management", ["खाद", "उर्वरक", "यूरिया", "पोटाश", "जिंक", "खत", "khad", "khat", "urea", "fertilizer"]),
    ("chemical_recommendation", ["मात्रा", "प्रमाण", "कीटनाशक", "फफूंदनाशी", "बुरशीनाशक", "दवा", "dose", "pesticide", "fungicide"]),
    ("pest_management", ["कीट", "सुंडी", "छेदक", "माहू", "अळी", "कीड", "keet", "sundi", "borer", "pest"]),
    ("disease_management", ["रोग", "धब्बा", "रतुआ", "झुलसा", "सड़न", "करपा", "rog", "spot", "blight", "disease"]),
    ("general_cultivation", ["बुवाई", "कटाई", "खेती", "दूरी", "पेरणी", "लागवड", "buwai", "sowing", "cultivation"]),
]
VALID_CATS = [x[0] for x in CATEGORY_RULES]
ABSTAIN = "Insufficient verified information in the reference. Please contact your nearest KVK or Kisan Call Centre for location-specific advice."


def keyword_present(text: str, keyword: str) -> bool:
    k = keyword.lower().strip()
    return bool(re.search(rf"\b{re.escape(k)}\b", text)) if re.fullmatch(r"[a-z0-9\s]+", k) else k in text

def detect_crop(text: str) -> str:
    t = str(text or "").lower()
    for k, v in sorted(CROP_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
        if keyword_present(t, k): return v
    return "unknown"

def detect_script(text: str) -> str:
    native = len(re.findall(r"[\u0900-\u0D7F]", str(text or "")))
    latin = len(re.findall(r"[A-Za-z]", str(text or "")))
    return "Native" if native >= latin and native else "Roman"

def detect_language(text: str) -> str:
    s = str(text or "")
    checks = [(r"[\u0980-\u09FF]", "Bengali"), (r"[\u0A80-\u0AFF]", "Gujarati"),
              (r"[\u0A00-\u0A7F]", "Punjabi"), (r"[\u0B00-\u0B7F]", "Odia"),
              (r"[\u0B80-\u0BFF]", "Tamil"), (r"[\u0C00-\u0C7F]", "Telugu"),
              (r"[\u0C80-\u0CFF]", "Kannada"), (r"[\u0D00-\u0D7F]", "Malayalam")]
    for pat, lang in checks:
        if re.search(pat, s): return lang
    if re.search(r"[\u0900-\u097F]", s):
        return "Hindi"  # Devanagari Hindi/Marathi requires lexical disambiguation.
    low = set(re.findall(r"[a-z]+", s.lower()))
    if low & {"kemon", "kibhabe", "chash", "dhaner", "poka", "bristi"}: return "Bengali"
    if low & {"ahe", "kay", "kasa", "kashi", "karave", "bija", "paus"}: return "Marathi"
    if low & {"kya", "hai", "hain", "kaise", "dhan", "gehu", "makka", "kapas", "kheti"}: return "Hindi"
    return "English"

def detect_category(question: str) -> str:
    t = str(question or "").lower()
    for category, words in CATEGORY_RULES:
        if any(keyword_present(t, w) for w in words): return category
    return "general_cultivation"

class AgriculturalAssistant:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer(EMBED_MODEL, device=self.device)
        self.chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8")) if CHUNKS_FILE.exists() else []
        self.index = faiss.read_index(str(INDEX_FILE)) if INDEX_FILE.exists() else None
        if self.index is None and self.chunks:
            vectors = self.embedder.encode([c["text"] for c in self.chunks], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
            self.index = faiss.IndexFlatIP(vectors.shape[1]); self.index.add(vectors)
        self.tokenizer = None; self.model = None
        self._load_llm()

    def _load_llm(self):
        try:
            from peft import PeftModel
            self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
            if self.tokenizer.pad_token is None: self.tokenizer.pad_token = self.tokenizer.eos_token
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype, device_map="auto" if self.device == "cuda" else None)
            if ADAPTER_DIR.exists() and any(ADAPTER_DIR.iterdir()):
                self.model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
            else:
                self.model = base
            if self.device == "cpu": self.model.to(self.device)
        except Exception as exc:
            print(f"LLM unavailable; using extractive RAG fallback: {exc}")
            self.model = self.tokenizer = None

    def retrieve(self, question: str, crop: str, top_k: int = 3, threshold: float = 0.20):
        if self.index is None or not self.chunks: return []
        qv = self.embedder.encode([question], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        scores, ids = self.index.search(qv, min(120, self.index.ntotal))
        terms = [x for x in re.findall(r"[a-z0-9\u0900-\u0d7f]+", question.lower()) if len(x) > 2]
        ranked = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0 or float(score) < threshold: continue
            item = dict(self.chunks[int(idx)]); sim = float(score); rank = sim
            hay = f"{item.get('crop','')} {item.get('topic','')} {item.get('text','')}".lower()
            if crop != "unknown" and crop in hay: rank += 0.06
            hits = sum(1 for term in terms if re.search(rf"\b{re.escape(term)}\b", hay))
            if terms: rank += 0.15 * hits / len(terms)
            item["similarity"] = sim; item["rank_score"] = rank; ranked.append(item)
        ranked.sort(key=lambda x: x["rank_score"], reverse=True)
        return ranked[:top_k]

    def answer(self, question: str, crop: str, language: str, max_words: int = 80):
        hits = self.retrieve(question, crop)
        if not hits: return ABSTAIN, [], True
        evidence = "\n\n".join(f"[{x.get('source_file','Reference')} p.{x.get('page_number','?')}] {x.get('text','')}" for x in hits[:3])
        if self.model is None or self.tokenizer is None:
            # Conservative extractive fallback: return evidence, not invented advice.
            ans = " ".join(evidence.split()[:max_words])
        else:
            prompt = (f"Answer ONLY from the supplied evidence. Respond in {language}. "
                      f"Keep the answer under {max_words} words. If evidence is insufficient, reply exactly: {ABSTAIN}")
            messages = [{"role":"system","content":prompt}, {"role":"user","content":f"Evidence:\n{evidence}\n\nQuestion: {question}"}]
            inputs = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(self.model.device)
            self.model.eval()
            ctx = self.model.disable_adapter() if hasattr(self.model, "disable_adapter") else nullcontext()
            with ctx, torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=110, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
            ans = self.tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        words = ans.split()
        if len(words) > max_words: ans = " ".join(words[:max_words])
        abstained = not ans or any(p in ans.lower() for p in ["insufficient", "cannot answer", "do not have enough"])
        return ans, hits, abstained


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    args = parser.parse_args()
    assistant = AgriculturalAssistant()
    def run(question, crop_choice, language_choice, script_choice):
        q = str(question or "").strip()
        if not q: return "unknown", "English", "Roman", "general_cultivation", "Please enter an agricultural question.", "No sources yet."
        crop = detect_crop(q) if crop_choice == "Auto-Detect" else crop_choice
        language = detect_language(q) if language_choice == "Auto-Detect" else language_choice
        script = detect_script(q) if script_choice == "Auto-Detect" else script_choice
        category = detect_category(q)
        answer, hits, abstained = assistant.answer(q, crop, language)
        if abstained: answer = "[Abstained — KVK / Kisan Call Centre fallback]\n\n" + answer
        rows = ["| # | Source | Page | Similarity* |", "|---:|---|---:|---:|"]
        for i, h in enumerate(hits, 1): rows.append(f"| {i} | {h.get('source_file','Unknown')} | {h.get('page_number','-')} | {h.get('similarity',0):.3f} |")
        rows.append("\n*Cosine similarity from the embedding index; not a probability or answer-accuracy score.*")
        return crop, language, script, category, answer, "\n".join(rows)
    with gr.Blocks(title="Agricultural SLM Assistant") as demo:
        gr.Markdown("## Agricultural SLM Assistant\nMultilingual crop/query detection with reference-grounded agricultural answers.")
        question = gr.Textbox(label="Farmer question (native or Roman script)", lines=3, placeholder="Example: dhan me leaf blast ke upay kya hai? / ধানে পাতার রোগ কীভাবে নিয়ন্ত্রণ করব?")
        with gr.Row():
            crop = gr.Dropdown(["Auto-Detect","rice","wheat","cotton","tomato","groundnut","maize","sugarcane","potato","unknown"], value="Auto-Detect", label="Crop")
            language = gr.Dropdown(["Auto-Detect","English","Hindi","Marathi","Bengali","Gujarati","Punjabi","Odia","Tamil","Telugu","Kannada","Malayalam"], value="Auto-Detect", label="Language")
            script = gr.Dropdown(["Auto-Detect","Native","Roman"], value="Auto-Detect", label="Script")
        submit = gr.Button("Analyze & Answer", variant="primary")
        with gr.Row():
            out_crop = gr.Textbox(label="Detected crop", interactive=False)
            out_lang = gr.Textbox(label="Detected language", interactive=False)
            out_script = gr.Textbox(label="Detected script", interactive=False)
            out_cat = gr.Textbox(label="Predicted category", interactive=False)
        answer = gr.Textbox(label="Grounded answer (maximum 80 words)", lines=5, interactive=False)
        sources = gr.Markdown("### Retrieved references\nSubmit a question to view sources.")
        submit.click(run, [question,crop,language,script], [out_crop,out_lang,out_script,out_cat,answer,sources])
    demo.queue(default_concurrency_limit=1).launch(share=args.share)

if __name__ == "__main__": main()
