"""
Ollama Client - Embeddings + LLM
=================================
Unified interface for:
- Embedding generation (ingestion + runtime)
- LLM text generation (runtime only - formatting/explanation)

Version: 1.1 (Better timeout and error handling)
"""

import time
import requests
import numpy as np
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed


class OllamaClient:
    """
    Ollama interface.
    
    USAGE RULES:
    - Embeddings: used for unit content only
    - LLM generation: used ONLY for formatting or explanation
    - LLM NEVER retrieves, NEVER infers facts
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
        
        self._verify_connection()
    
    def _verify_connection(self):
        """Verify Ollama is running."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                print(f"✓ Connected to Ollama at {self.base_url}")
        except:
            raise ConnectionError(
                "Cannot connect to Ollama. Please run: ollama serve"
            )
    
    def embed_single(self, text: str, retry_count: int = 3) -> Optional[List[float]]:
        """Generate single embedding with retry logic."""
        for attempt in range(retry_count):
            try:
                response = requests.post(
                    self.embedding_endpoint,
                    json={
                        "model": self.embedding_model,
                        "prompt": text
                    },
                    timeout=30
                )
                
                if response.status_code == 200:
                    return response.json()['embedding']
            except:
                if attempt < retry_count - 1:
                    time.sleep(1)
        
        return None
    
    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        max_workers: int = 4,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Batch embedding generation with parallel processing.
        
        Args:
            texts: List of text strings
            batch_size: Chunks per batch
            max_workers: Parallel threads
            show_progress: Print progress
            
        Returns:
            numpy array of embeddings
        """
        all_embeddings = []
        
        if show_progress:
            print(f"Generating embeddings for {len(texts)} chunks...")
        
        for batch_start in range(0, len(texts), batch_size):
            batch_end = min(batch_start + batch_size, len(texts))
            batch_texts = texts[batch_start:batch_end]
            
            if show_progress and len(texts) > 50:
                progress = (batch_end / len(texts)) * 100
                print(f"  Progress: {progress:.1f}%")
            
            # Parallel embedding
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
                        batch_embeddings[idx] = (
                            embedding if embedding else [0.0] * 768
                        )
                    except:
                        batch_embeddings[idx] = [0.0] * 768
            
            all_embeddings.extend(batch_embeddings)
        
        embeddings_array = np.array(all_embeddings, dtype=np.float32)
        
        if show_progress:
            print(f"✓ Generated {len(embeddings_array)} embeddings\n")
        
        return embeddings_array
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 400,
        timeout: int = 120
    ) -> str:
        """
        LLM text generation.
        
        USAGE RULES:
        - ONLY for formatting structured data
        - ONLY for explanation of semantic content
        - NEVER for retrieval or fact inference
        
        Args:
            prompt: Full prompt with context
            temperature: Sampling temperature (0.0 = deterministic)
            max_tokens: Max response length
            timeout: Request timeout in seconds (default 120)
            
        Returns:
            Generated text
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
                timeout=timeout
            )
            
            if response.status_code == 200:
                return response.json()['response'].strip()
            else:
                return "I couldn't generate a response. Please try rephrasing your question or be more specific."
        
        except requests.exceptions.Timeout:
            return "The response took too long to generate. Please try a more specific question (e.g., specify the course code and unit number)."
        except requests.exceptions.RequestException as e:
            return f"Connection error: {str(e)}. Please check if Ollama is running."
        except Exception as e:
            return f"Unexpected error: {str(e)}"
    
    def get_embedding_dim(self) -> int:
        """Get embedding dimension for vector store initialization."""
        test_embedding = self.embed_single("test")
        return len(test_embedding) if test_embedding else 768