"""
InjectGuard Vector Similarity Detection Pipeline.

Detects prompt injection attacks by comparing input prompts against a
FAISS-indexed database of known malicious prompts using sentence-transformer
embeddings.
"""
