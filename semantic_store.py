"""
Semantic Vector Store - UNIT CONTENT ONLY
==========================================
Stores embeddings for unit topic content.
NO structured data - only semantic unit content.

Version: 1.0
"""

import numpy as np
from typing import List, Dict, Optional, Any
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from models import ChunkMetadata


class SemanticVectorStore:
    """
    Vector database for UNIT CONTENT ONLY.
    
    CRITICAL:
    - Only unit topic content is embedded
    - Retrieval is always course_code + unit_number (deterministic)
    - Semantic search used only for explanation/summary intents
    """
    
    def __init__(
        self,
        collection_name: str,
        embedding_dim: int,
        persist_path: str = "./vector_db"
    ):
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.client = QdrantClient(path=persist_path)
        self._initialize_collection()
    
    def _initialize_collection(self):
        """Initialize or verify collection exists."""
        collections = self.client.get_collections().collections
        
        if any(c.name == self.collection_name for c in collections):
            print(f"✓ Vector collection '{self.collection_name}' exists")
        else:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_dim,
                    distance=Distance.COSINE,
                    on_disk=True
                ),
            )
            print(f"✓ Created vector collection '{self.collection_name}'")
    
    def ingest_chunks(
        self,
        chunks: List[tuple],  # List of (text, ChunkMetadata)
        embeddings: np.ndarray
    ):
        """
        Ingest unit content chunks.
        
        Args:
            chunks: List of (text, ChunkMetadata) tuples
            embeddings: Corresponding embeddings
        """
        print(f"Ingesting {len(chunks)} unit content chunks...")
        
        points = []
        for idx, ((text, metadata), embedding) in enumerate(zip(chunks, embeddings)):
            payload = {
                'text': text,
                'chunk_id': metadata.chunk_id,
                'course_code': metadata.primary_course_code,
                'course_name': metadata.course_name,
                'unit_number': metadata.unit_number,
                'unit_title': metadata.unit_title,
                'section_path': metadata.section_path,
                'chunk_index': metadata.chunk_index,
                'word_count': metadata.word_count,
                'prev_chunk_id': metadata.prev_chunk_id,
                'next_chunk_id': metadata.next_chunk_id,
            }
            
            points.append(PointStruct(
                id=idx,
                vector=embedding.tolist(),
                payload=payload
            ))
        
        # Batch upsert
        batch_size = 100
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i:i+batch_size],
                wait=True
            )
        
        print(f"✓ Ingestion complete")
    
    def retrieve_unit_content(
        self,
        course_code: str,
        unit_number: str,
        top_k: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Deterministic retrieval of unit content by metadata.
        NO SEMANTIC SEARCH - pure metadata filter.
        
        Args:
            course_code: Course code (e.g., "CS3301")
            unit_number: Unit number (e.g., "I", "II")
            top_k: Max chunks to return
            
        Returns:
            List of chunks in order
        """
        search_filter = Filter(
            must=[
                FieldCondition(
                    key="course_code",
                    match=MatchValue(value=course_code)
                ),
                FieldCondition(
                    key="unit_number",
                    match=MatchValue(value=unit_number)
                )
            ]
        )
        
        results, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=search_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False
        )
        
        # Sort by chunk_index to maintain order
        results = sorted(results, key=lambda x: x.payload.get('chunk_index', 0))
        
        return [
            {
                'text': r.payload['text'],
                'metadata': {k: v for k, v in r.payload.items() if k != 'text'}
            }
            for r in results
        ]
    
    def semantic_search(
        self,
        query_embedding: np.ndarray,
        course_code: Optional[str] = None,
        unit_number: Optional[str] = None,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Semantic vector search for explanation/summary intents.
        
        Args:
            query_embedding: Query vector
            course_code: Optional course filter
            unit_number: Optional unit filter
            top_k: Number of results
            
        Returns:
            List of chunks with relevance scores
        """
        search_filter = None
        
        if course_code or unit_number:
            must_conditions = []
            
            if course_code:
                must_conditions.append(
                    FieldCondition(
                        key="course_code",
                        match=MatchValue(value=course_code)
                    )
                )
            
            if unit_number:
                must_conditions.append(
                    FieldCondition(
                        key="unit_number",
                        match=MatchValue(value=unit_number)
                    )
                )
            
            search_filter = Filter(must=must_conditions)
        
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
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        info = self.client.get_collection(self.collection_name)
        return {
            'total_points': info.points_count,
            'vector_dim': info.config.params.vectors.size,
        }