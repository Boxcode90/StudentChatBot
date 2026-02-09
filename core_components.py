"""
Core Components for Academic Syllabus RAG System
================================================
Shared infrastructure for both ingestion and runtime.

Contains:
- Data models (ChunkMetadata)
- Ollama client (embeddings + LLM)
- Vector database (Qdrant)
- Course mapper (code ↔ name)

Version: Shared v1.0
"""

import re
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import numpy as np
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class ChunkMetadata:
    """Metadata for academic chunks. Used by both ingestion and runtime."""
    chunk_id: str
    doc_id: str
    primary_course_code: Optional[str]
    course_name: Optional[str]
    credits: Optional[str]
    unit_number: Optional[str]
    unit_title: Optional[str]
    section_path: str
    hierarchy: List[str]
    content_type: str
    has_table: bool
    chunk_index: int
    word_count: int
    char_start: int
    char_end: int
    prev_chunk_id: Optional[str]
    next_chunk_id: Optional[str]


# =============================================================================
# OLLAMA CLIENT - Embeddings + LLM
# =============================================================================

class OllamaClient:
    """
    Unified Ollama interface for embeddings and text generation.
    Used by:
    - Ingestion: embedding generation
    - Runtime: embedding generation + LLM extraction
    """
    
    def __init__(
        self, 
        embedding_model: str = "nomic-embed-text",
        llm_model: str = "mistral:7b-instruct", 
        base_url: str = "http://localhost:11434"
    ):
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.base_url = base_url
        self.embedding_endpoint = f"{base_url}/api/embeddings"
        self.generate_endpoint = f"{base_url}/api/generate"
        
        self._verify_ollama()
    
    def _verify_ollama(self):
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                print(f"✓ Connected to Ollama")
        except:
            raise ConnectionError("Cannot connect to Ollama. Please run: ollama serve")
    
    def embed_single(self, text: str, retry_count: int = 3) -> Optional[List[float]]:
        """Generate single embedding. Used by both ingestion and runtime."""
        for attempt in range(retry_count):
            try:
                response = requests.post(
                    self.embedding_endpoint,
                    json={"model": self.embedding_model, "prompt": text},
                    timeout=30
                )
                if response.status_code == 200:
                    return response.json()['embedding']
            except:
                if attempt < retry_count - 1:
                    time.sleep(1)
        return None
    
    def embed_batch(self, texts: List[str], batch_size: int = 32, max_workers: int = 4, 
                    show_progress: bool = True) -> np.ndarray:
        """Batch embedding generation with parallel processing."""
        all_embeddings = []
        
        if show_progress:
            print(f"Generating embeddings for {len(texts)} chunks...")
        
        for batch_start in range(0, len(texts), batch_size):
            batch_end = min(batch_start + batch_size, len(texts))
            batch_texts = texts[batch_start:batch_end]
            
            if show_progress and len(texts) > 50:
                progress = (batch_end / len(texts)) * 100
                print(f"  Progress: {progress:.1f}%")
            
            batch_embeddings = [None] * len(batch_texts)
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(self.embed_single, text): idx 
                    for idx, text in enumerate(batch_texts)
                }
                
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        embedding = future.result()
                        batch_embeddings[idx] = embedding if embedding else [0.0] * 768
                    except:
                        batch_embeddings[idx] = [0.0] * 768
            
            all_embeddings.extend(batch_embeddings)
        
        embeddings_array = np.array(all_embeddings, dtype=np.float32)
        if show_progress:
            print(f"✓ Generated {len(embeddings_array)} embeddings\n")
        
        return embeddings_array
    
    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 400) -> str:
        """
        LLM text generation. Used ONLY by runtime for query answering.
        NOT used during ingestion.
        """
        try:
            response = requests.post(
                self.generate_endpoint,
                json={
                    "model": self.llm_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "num_ctx": 4096,
                    }
                },
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json()['response'].strip()
            else:
                return "Error generating response"
        
        except Exception as e:
            return f"Error: {str(e)}"
    
    def get_embedding_dim(self) -> int:
        """Get embedding dimension for vector DB initialization."""
        test_embedding = self.embed_single("test")
        return len(test_embedding) if test_embedding else 768


# =============================================================================
# VECTOR DATABASE
# =============================================================================

class AcademicVectorDB:
    """
    Qdrant vector database interface.
    Used by:
    - Ingestion: ingest_chunks()
    - Runtime: retrieve_by_course(), semantic_search()
    """
    
    def __init__(self, collection_name: str, embedding_dim: int, persist_path: str):
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.client = QdrantClient(path=persist_path)
        self._initialize_collection()
    
    def _initialize_collection(self):
        """Initialize or verify collection exists."""
        collections = self.client.get_collections().collections
        
        if any(c.name == self.collection_name for c in collections):
            print(f"✓ Collection '{self.collection_name}' exists")
        else:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_dim,
                    distance=Distance.COSINE,
                    on_disk=True
                ),
            )
            print(f"✓ Created new collection '{self.collection_name}'")
    
    def ingest_chunks(self, chunks: List[tuple], embeddings: np.ndarray):
        """
        Ingest chunks into vector DB.
        Used ONLY by ingestion pipeline.
        
        Args:
            chunks: List of (text, ChunkMetadata) tuples
            embeddings: numpy array of embeddings
        """
        print(f"\nIngesting {len(chunks)} chunks...")
        
        points = []
        for idx, ((text, metadata), embedding) in enumerate(zip(chunks, embeddings)):
            payload = {
                'text': text,
                'chunk_id': metadata.chunk_id,
                'primary_course_code': metadata.primary_course_code,
                'course_name': metadata.course_name,
                'credits': metadata.credits,
                'unit_number': metadata.unit_number,
                'unit_title': metadata.unit_title,
                'section_path': metadata.section_path,
                'content_type': metadata.content_type,
                'has_table': metadata.has_table,
                'chunk_index': metadata.chunk_index,
                'word_count': metadata.word_count
            }
            
            points.append(PointStruct(
                id=idx,
                vector=embedding.tolist(),
                payload=payload
            ))
        
        batch_size = 100
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i:i+batch_size],
                wait=True
            )
        
        print(f"✓ Ingestion complete")
    
    def retrieve_by_course(self, course_code: str, unit_number: Optional[str] = None, 
                          top_k: int = 30) -> List[Dict]:
        """
        Exact course code retrieval.
        Used by runtime for deterministic lookup.
        """
        must_conditions = [
            FieldCondition(
                key="primary_course_code",
                match=MatchValue(value=course_code)
            )
        ]
        
        if unit_number:
            must_conditions.append(
                FieldCondition(
                    key="unit_number",
                    match=MatchValue(value=unit_number)
                )
            )
        
        search_filter = Filter(must=must_conditions)
        
        results, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=search_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False
        )
        
        results = sorted(results, key=lambda x: x.payload.get('chunk_index', 0))
        
        return [
            {
                'text': r.payload['text'],
                'metadata': {k: v for k, v in r.payload.items() if k != 'text'},
                'relevance': 1.0
            }
            for r in results
        ]
    
    def semantic_search(self, query_embedding: np.ndarray, course_code: Optional[str] = None, 
                       top_k: int = 12) -> List[Dict]:
        """
        Semantic vector search.
        Used by runtime for open-ended queries.
        """
        search_filter = None
        if course_code:
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key="primary_course_code",
                        match=MatchValue(value=course_code)
                    )
                ]
            )
        
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding.tolist(),
            limit=top_k,
            query_filter=search_filter,
            with_payload=True
        ).points
        
        return [
            {
                'text': r.payload['text'],
                'metadata': {k: v for k, v in r.payload.items() if k != 'text'},
                'relevance': r.score
            }
            for r in results
        ]


# =============================================================================
# COURSE MAPPER
# =============================================================================

class CourseMapper:
    """
    Bidirectional course code ↔ name mapping.
    Used by:
    - Ingestion: metadata enrichment during chunking
    - Runtime: query enrichment
    """
    
    def __init__(self):
        self.code_to_name: Dict[str, str] = {}
        self.name_to_code: Dict[str, str] = {}
        self.code_to_credits: Dict[str, str] = {}
        self.name_keywords: Dict[str, str] = {}
    
    def load_mappings(self, mapping_text: str):
        """Load course mappings from text file."""
        print("Loading course mappings...")
        
        lines = mapping_text.strip().split('\n')
        count = 0
        
        for line in lines:
            line = line.strip()
            if not line or '→' not in line:
                continue
            
            parts = line.split('→')
            if len(parts) != 3:
                continue
            
            code = parts[0].strip()
            name = parts[1].strip()
            credits = parts[2].strip()
            
            self.code_to_name[code] = name
            self.name_to_code[name] = code
            self.code_to_credits[code] = credits
            
            # Build keyword index for fuzzy matching
            name_lower = name.lower()
            self.name_keywords[name_lower] = code
            
            words = re.findall(r'\b\w{4,}\b', name_lower)
            for word in words:
                if word not in self.name_keywords:
                    self.name_keywords[word] = code
            
            count += 1
        
        print(f"✓ Loaded {count} course mappings\n")
    
    def get_name_from_code(self, code: str) -> Optional[str]:
        """Get course name from code."""
        return self.code_to_name.get(code.upper())
    
    def get_credits_from_code(self, code: str) -> Optional[str]:
        """Get credits from code."""
        return self.code_to_credits.get(code.upper())
    
    def get_code_from_name(self, name: str) -> Optional[str]:
        """Get course code from name (fuzzy matching)."""
        name_clean = name.strip()
        
        # Exact match
        if name_clean in self.name_to_code:
            return self.name_to_code[name_clean]
        
        # Case-insensitive exact match
        name_lower = name_clean.lower()
        if name_lower in self.name_keywords:
            return self.name_keywords[name_lower]
        
        # Fuzzy keyword matching
        words = re.findall(r'\b\w{4,}\b', name_lower)
        candidates = defaultdict(int)
        
        for word in words:
            if word in self.name_keywords:
                candidates[self.name_keywords[word]] += 1
        
        if candidates:
            return max(candidates.items(), key=lambda x: x[1])[0]
        
        return None
    
    def enrich_query(self, query: str) -> Dict[str, Any]:
        """
        Enrich query with course metadata.
        Used by runtime for query understanding.
        """
        result = {
            'original_query': query,
            'course_code': None,
            'course_name': None,
            'enriched': False
        }
        
        # Try extracting course code from query
        code_match = re.search(r'\b([A-Z]{2,4}\s*\d{3,5})\b', query, re.IGNORECASE)
        if code_match:
            code = code_match.group(1).replace(' ', '').upper()
            name = self.get_name_from_code(code)
            if name:
                result['course_code'] = code
                result['course_name'] = name
                result['enriched'] = True
                return result
        
        # Try matching course name
        code = self.get_code_from_name(query)
        if code:
            result['course_code'] = code
            result['course_name'] = self.get_name_from_code(code)
            result['enriched'] = True
            return result
        
        # Try substring matching
        for name in self.name_to_code.keys():
            if name.lower() in query.lower():
                code = self.name_to_code[name]
                result['course_code'] = code
                result['course_name'] = name
                result['enriched'] = True
                return result
        
        return result