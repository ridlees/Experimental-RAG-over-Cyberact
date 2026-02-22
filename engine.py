import os
import re
import pickle
import faiss
import numpy as np
import pymupdf4llm
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


VECTORSTORE_DIR = "vectorstores"
DATA_DIR = "data"
BI_MODEL = "BAAI/bge-base-en-v1.5"
CROSS_MODEL = "BAAI/bge-reranker-base"

def expand_acronyms(text):
    acronyms = {"ENISA": "EU Agency for Cybersecurity", "ECCF": "Certification Framework"}
    for k, v in acronyms.items():
        text = text.replace(k, f"{k} ({v})")
    return text

def parse_deep_hierarchy(lines, fname):
    records = []
    parent_store = {}
    buffer = []
    path_stack = {} 
    chunk_idx = 0

    def flush_buffer():
        nonlocal chunk_idx
        if buffer:
            text = "\n".join(buffer).strip()
            if len(text) > 10:
                levels = [fname] + [path_stack[k] for k in sorted(path_stack.keys())]
                breadcrumb = " > ".join(levels)
                
                pid = f"{fname}_{breadcrumb}_{chunk_idx}".replace(" ", "_").replace(".", "_")
                
                records.append({
                    "parent_id": pid,
                    "breadcrumb": breadcrumb,
                    "text": text,
                    "source": fname,
                    "enriched": f"[{breadcrumb}] {text} {expand_acronyms(text)}"
                })
                parent_store[pid] = text
                chunk_idx += 1
            buffer.clear()

    for line in lines:
        line_s = line.strip()
        if not line_s: continue

        art_match = re.match(r'^(Article\s+\d+[a-z]?)', line_s, re.I)
        
        num_match = re.match(r'^(\d+(?:\.\d+){0,3})\.?\s+([A-Z\s]{3,}|[A-Z].*)', line_s)
        
        md_match = re.match(r'^(#{1,4})\s+(.*)', line_s)
        
        major_match = re.match(r'^(ANNEX\s+[IVX\d]+|EXECUTIVE\s+SUMMARY|ANNEXES)', line_s, re.I)

        if art_match:
            flush_buffer()
            path_stack = {k: v for k, v in path_stack.items() if k < 3}
            path_stack[3] = art_match.group(1)
        elif num_match:
            flush_buffer()
            num_part = num_match.group(1)
            depth = len(num_part.split('.'))
            path_stack = {k: v for k, v in path_stack.items() if k < depth}
            path_stack[depth] = f"{num_part} {num_match.group(2)}" 
        elif major_match:
            flush_buffer()
            path_stack = {1: major_match.group(1)}
        elif md_match:
            flush_buffer()
            lvl = len(md_match.group(1))
            path_stack = {k: v for k, v in path_stack.items() if k < lvl}
            path_stack[lvl] = md_match.group(2).strip("#* ")
        else:
            buffer.append(line_s)

    flush_buffer()
    return records, parent_store

def process_pdfs():
    all_recs, all_parents = [], {}
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        return [], {}
    
    for p in Path(DATA_DIR).glob("*.pdf"):
        print(f"Indexing: {p.name}")
        md_text = pymupdf4llm.to_markdown(str(p))
        recs, parents = parse_deep_hierarchy(md_text.split('\n'), p.name)
        all_recs.extend(recs)
        all_parents.update(parents)
    return all_recs, all_parents

def build_tree_structure(records):
    tree = []
    def add_to_tree(node_list, path_parts, record, full_path=""):
        if not path_parts: return
        part = path_parts[0]
        current_path = f"{full_path}/{part}" if full_path else part
        
        existing_node = next((node for node in node_list if node["label"] == part), None)
        if not existing_node:
            is_leaf = len(path_parts) == 1
            val = record['parent_id'] if is_leaf else f"folder_{current_path}"
            new_node = {"label": part, "value": val, "children": []}
            node_list.append(new_node)
            existing_node = new_node
            
        if len(path_parts) > 1:
            add_to_tree(existing_node["children"], path_parts[1:], record, current_path)

    for r in records:
        add_to_tree(tree, r['breadcrumb'].split(" > "), r)
    return tree

class LegalEngine:
    def __init__(self):
        self.bi_encoder = SentenceTransformer(BI_MODEL)
        self.cross_encoder = CrossEncoder(CROSS_MODEL)
        self.index, self.bm25, self.records, self.parents = None, None, None, None
        self.full_documents = {}
        
    def load_or_build(self):
        os.makedirs(VECTORSTORE_DIR, exist_ok=True)
        full_text_path = f"{VECTORSTORE_DIR}/full_texts.pkl"
        if os.path.exists(full_text_path):
            with open(full_text_path, "rb") as f:
                self.full_documents = pickle.load(f)
            print("Loaded full documents from pickle.")
        else:
            print("Parsing full documents for Read Mode...")
            for p in Path(DATA_DIR).glob("*.pdf"):
                md_text = pymupdf4llm.to_markdown(str(p))
                md_text = md_text.replace("|", "\n|").replace("\n\n|", "\n|")
                self.full_documents[p.name] = md_text
            
            with open(full_text_path, "wb") as f:
                pickle.dump(self.full_documents, f)
            print("Full documents saved to pickle.")

        
        if os.path.exists(f"{VECTORSTORE_DIR}/records.pkl"):
            with open(f"{VECTORSTORE_DIR}/records.pkl", "rb") as f: self.records = pickle.load(f)
            with open(f"{VECTORSTORE_DIR}/parents.pkl", "rb") as f: self.parents = pickle.load(f)
            with open(f"{VECTORSTORE_DIR}/bm25.pkl", "rb") as f: self.bm25 = pickle.load(f)
            self.index = faiss.read_index(f"{VECTORSTORE_DIR}/legal.index")
        else:
            self.records, self.parents = process_pdfs()
            if not self.records: return
            emb = self.bi_encoder.encode([r["enriched"] for r in self.records], show_progress_bar=True)
            self.index = faiss.IndexFlatIP(emb.shape[1])
            self.index.add(emb.astype("float32"))
            self.bm25 = BM25Okapi([r["enriched"].lower().split() for r in self.records])
            faiss.write_index(self.index, f"{VECTORSTORE_DIR}/legal.index")
            for n, obj in [("records", self.records), ("parents", self.parents), ("bm25", self.bm25)]:
                with open(f"{VECTORSTORE_DIR}/{n}.pkl", "wb") as f: pickle.dump(obj, f)

    def search(self, query, top_k=5):
        if not self.index: return []
        q_vec = self.bi_encoder.encode(query).astype("float32").reshape(1, -1)
        _, f_ids = self.index.search(q_vec, 20)
        results = []
        for idx in f_ids[0]:
            if idx != -1:
                r = self.records[idx]
                r['parent_text'] = self.parents.get(r['parent_id'], r['text'])
                results.append(r)
        return results[:top_k]
