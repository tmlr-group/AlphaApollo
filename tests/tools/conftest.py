"""Shared pytest fixtures for medical tools tests.

All fixtures use in-memory data — no HuggingFace downloads, no GPU required,
no disk indexes pre-built. Built index fixtures use tmp_path to create
throwaway indexes during the test session.

Index format (v2.0): bm25s + NeuML/pubmedbert-base-embeddings (768-dim).
  - bm25s/ subdir: bm25s serialized index (mmap-compatible)
  - docs.pkl: List[Dict] document store (replaces bm25_corpus.pkl)
  - faiss.index: IndexFlatIP (small) or IndexIVFPQ (full PubMed)
  - embeddings_meta.pkl: {"model_name": str}

IMPORTANT: Mocking ray, tensordict, and openai at module level is required
because importing alphaapollo.core triggers ensure_verl_alias() which imports
alphaapollo.core.generation.verl (needs ray + tensordict) and
alphaapollo.core.tools.manager (needs openai). These are not installed in the
lightweight test environment. The mocks are stubs only — they do not affect
the medical tool code being tested.
"""
import sys
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# Stub heavy optional dependencies before alphaapollo.core is imported.
# This avoids ModuleNotFoundError for ray / tensordict / openai in test env.
# ---------------------------------------------------------------------------
for _mod in ("ray", "tensordict", "openai"):
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()

import json
import pickle
import pytest
from pathlib import Path


# ---------------------------------------------------------------------------
# Raw sample data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_pubmed_records():
    """Minimal PubMed-style records matching sample_pubmed.jsonl schema."""
    return [
        {"pmid": "11111111", "title": "Thrombolysis in Myocardial Infarction",
         "abstract": "Background: Myocardial infarction treatment with tPA improves outcomes."},
        {"pmid": "22222222", "title": "ACE Inhibitors and Heart Failure",
         "abstract": "ACE inhibitors reduce mortality in heart failure patients."},
        {"pmid": "33333333", "title": "Beta Blockers in Hypertension",
         "abstract": "Beta blockers effectively lower blood pressure in hypertensive patients."},
        {"pmid": "44444444", "title": "Warfarin Anticoagulation",
         "abstract": "Warfarin reduces thromboembolic events in atrial fibrillation."},
        {"pmid": "55555555", "title": "Metformin in Type 2 Diabetes",
         "abstract": "Metformin is first-line therapy for type 2 diabetes mellitus."},
    ]


@pytest.fixture
def sample_statpearls_records():
    """Minimal StatPearls-style records matching sample_statpearls.jsonl schema."""
    return [
        {"id": "sp001", "disease": "Hypertension",
         "criteria": "BP > 130/80 mmHg on two separate occasions.",
         "treatment": "Lifestyle modification; ACE inhibitor or ARB first-line for most patients."},
        {"id": "sp002", "disease": "Myocardial Infarction",
         "criteria": "Elevated troponin plus ST changes or new LBBB on ECG.",
         "treatment": "Dual antiplatelet therapy; revascularization with PCI within 90 minutes."},
        {"id": "sp003", "disease": "Type 2 Diabetes",
         "criteria": "Fasting glucose >= 126 mg/dL on two occasions or HbA1c >= 6.5%.",
         "treatment": "Metformin first-line; add GLP-1 agonist or SGLT2 inhibitor if needed."},
        {"id": "sp004", "disease": "Heart Failure",
         "criteria": "Reduced ejection fraction < 40% with symptoms of congestion.",
         "treatment": "ACE inhibitor, beta blocker, and loop diuretic; consider SGLT2 inhibitor."},
        {"id": "sp005", "disease": "Atrial Fibrillation",
         "criteria": "Irregular rhythm without distinct P waves on ECG.",
         "treatment": "Rate control with beta blockers or calcium channel blockers; anticoagulation with warfarin or DOAC."},
    ]


@pytest.fixture
def sample_drugbank_dict():
    """Minimal drug KB dict matching sample_drugbank.json schema.

    Keys are canonical drug names; values have interactions/indications/contraindications/dosage.
    """
    return {
        "Warfarin": {
            "interactions": "Aspirin, NSAIDs, amiodarone, fluconazole",
            "indications": "Atrial fibrillation, venous thromboembolism, mechanical heart valves",
            "contraindications": "Active bleeding, pregnancy (first trimester), severe hepatic disease",
            "dosage": "Individualized based on INR target (2-3 for most indications)"
        },
        "Metformin": {
            "interactions": "Contrast dye (hold before procedures), alcohol, cimetidine",
            "indications": "Type 2 diabetes mellitus, polycystic ovary syndrome",
            "contraindications": "eGFR < 30, acute kidney injury, metabolic acidosis",
            "dosage": "500-2000 mg/day in divided doses with meals"
        },
        "Lisinopril": {
            "interactions": "Potassium-sparing diuretics, NSAIDs, aliskiren",
            "indications": "Hypertension, heart failure, post-MI cardioprotection, diabetic nephropathy",
            "contraindications": "History of ACE inhibitor-induced angioedema, pregnancy",
            "dosage": "5-40 mg once daily"
        },
    }


@pytest.fixture
def sample_alias_json(tmp_path):
    """Write a minimal alias_table.json to tmp_path and return its path."""
    data = {
        "Warfarin": ["warfarin", "Coumadin", "coumadin"],
        "Acetaminophen": ["Paracetamol", "Tylenol", "APAP", "acetaminophen"],
    }
    path = tmp_path / "alias_table.json"
    path.write_text(json.dumps(data))
    return str(path)


# ---------------------------------------------------------------------------
# Index fixtures (built in-memory using tmp_path, no pre-built files needed)
# ---------------------------------------------------------------------------

EMBED_MODEL = "NeuML/pubmedbert-base-embeddings"


@pytest.fixture
def built_index_path(tmp_path, sample_pubmed_records):
    """Build a tiny bm25s + PubMedBERT (768-dim) + IndexFlatIP index.

    Index format (v2.0):
      - bm25s/              -- bm25s serialized index (mmap-compatible)
      - docs.pkl            -- List[Dict] document store
      - faiss.index         -- FAISS IndexFlatIP (768-dim)
      - embeddings_meta.pkl -- {"model_name": "NeuML/pubmedbert-base-embeddings"}

    Returns the path to the index directory as a string.
    """
    import bm25s
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer

    docs = sample_pubmed_records
    texts = [d["title"] + " " + d["abstract"] for d in docs]

    # Build bm25s index
    tokenized = bm25s.tokenize(texts)
    bm25_ret = bm25s.BM25()
    bm25_ret.index(tokenized)

    out = tmp_path / "med_search"
    out.mkdir(parents=True, exist_ok=True)
    bm25_ret.save(str(out / "bm25s"))

    # Save docs as plain list (replaces bm25_corpus.pkl)
    pickle.dump(docs, open(out / "docs.pkl", "wb"))

    # Build FAISS IndexFlatIP with PubMedBERT (768-dim)
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(texts, normalize_embeddings=True).astype(np.float32)
    dim = embeddings.shape[1]  # 768

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(out / "faiss.index"))

    pickle.dump({"model_name": EMBED_MODEL}, open(out / "embeddings_meta.pkl", "wb"))

    return str(out)


@pytest.fixture
def built_ivfpq_index_path(tmp_path, sample_pubmed_records):
    """Build a tiny bm25s + IndexIVFPQ index for testing IVF code path.

    Uses nlist=2 (minimum for 5 docs), m=64, 8 bits per PQ code.
    Returns the path to the index directory as a string.
    """
    import bm25s
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    docs = sample_pubmed_records
    texts = [d["title"] + " " + d["abstract"] for d in docs]

    # Build bm25s index
    tokenized = bm25s.tokenize(texts)
    bm25_ret = bm25s.BM25()
    bm25_ret.index(tokenized)

    out = tmp_path / "med_search_full"
    out.mkdir(parents=True, exist_ok=True)
    bm25_ret.save(str(out / "bm25s"))

    pickle.dump(docs, open(out / "docs.pkl", "wb"))

    # Build PubMedBERT embeddings
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(texts, normalize_embeddings=True).astype(np.float32)
    dim = embeddings.shape[1]  # 768

    # Build tiny IVFFlat PQ (nlist=2 for 5 docs, m=4, 2 bits)
    # Note: nbits=2 requires >= 2^2=4 training points; m=4 divides 768 evenly (768/4=192).
    # Using m=64 nbits=8 requires 256 training points — impossible with only 5 docs.
    # Using nbits=2 needs >= 4 training points — works with 5 docs.
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFPQ(quantizer, dim, 2, 4, 2)
    index.train(embeddings)
    index.add(embeddings)
    faiss.write_index(index, str(out / "faiss.index"))

    pickle.dump({"model_name": EMBED_MODEL}, open(out / "embeddings_meta.pkl", "wb"))

    return str(out)
