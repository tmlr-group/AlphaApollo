# Copyright 2026 TMLR Group
# Apache License 2.0
"""Medical retrieval tools package.

Exposes MedicalToolGroup for use by the RL environment.
MedicalRetriever is an internal implementation detail.
"""
# MedicalToolGroup is imported lazily in medical_tools.py to keep
# this package importable even without faiss/rank_bm25 installed.
