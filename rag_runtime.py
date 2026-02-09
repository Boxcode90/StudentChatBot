"""
Academic Syllabus RAG - Runtime System
======================================
Production-grade query system with sophisticated course resolution.

Features:
- Character-limited context (1500 chars max) - prevents Ollama timeouts
- Deterministic retrieval for structured queries (NO LLM)
- Semantic search for explanations (LLM)
- Full syllabus verbatim mode
- Automatic course name → code resolution

Usage:
    python rag_runtime.py

Requirements:
    - core-components.py in same directory
    - Vector DB already ingested
    - Ollama running with mistral:7b-instruct

Version: Production v2.6 - Syllabus query fix
"""

import re
import sys
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from collections import defaultdict

from core_components import (
    OllamaClient,
    AcademicVectorDB,
)


class CourseCodeResolver:
    """
    Bidirectional course code ↔ name resolver.
    Integrated from production runtime.
    """
    
    ACRONYM_MAP = {
        'OOP': 'Object Oriented Programming',
        'OOPS': 'Object Oriented Programming',
        'DSA': 'Data Structures',
        'DS': 'Data Structures',
        'OS': 'Operating Systems',
        'DBMS': 'Database Management Systems',
        'CN': 'Computer Networks',
        'SE': 'Software Engineering',
        'AI': 'Artificial Intelligence',
        'ML': 'Machine Learning',
        'AIML': 'Artificial Intelligence and Machine Learning',
        'TOC': 'Theory of Computation',
        'CD': 'Compiler Design',
        'DC': 'Distributed Computing',
        'ES': 'Embedded Systems',
        'IoT': 'Internet of Things',
        'CC': 'Cloud Computing',
        'BDA': 'Big Data Analytics',
        'DL': 'Deep Learning',
        'NLP': 'Natural Language Processing',
        'CV': 'Computer Vision',
        'DM': 'Data Mining',
        'WT': 'Web Technologies',
        'MAD': 'Mobile Application Development',
        'IS': 'Information Security',
        'CSS': 'Cryptography and Cyber Security',
    }
    
    WORD_NORMALIZATIONS = {
        'programming': 'programming',
        'programme': 'programming',
        'programs': 'programming',
        'databases': 'database',
        'networks': 'network',
        'systems': 'system',
        'principles': 'principles',
        'principle': 'principles',
        'foundations': 'foundation',
        'fundamentals': 'fundamental',
        'introduction': 'intro',
        'advanced': 'adv',
    }
    
    STRUCTURAL_KEYWORDS = {
        'list', 'show', 'display', 'get', 'fetch', 'retrieve',
        'unit', 'units', 'topic', 'topics', 'chapter', 'chapters',
        'what', 'how', 'when', 'where', 'which', 'tell', 'give',
        'credits', 'credit', 'hours', 'syllabus', 'objectives',
        'outcomes', 'outcome', 'textbook', 'textbooks', 'reference', 'references',
        'first', 'second', 'third', 'fourth', 'fifth',
        'about', 'explain', 'describe', 'summarize', 'summary',
        'name', 'code', 'course', 'exercises', 'exercise',
        'content', 'section', 'sections', 'module', 'modules'
    }
    
    def __init__(self):
        self.code_to_name: Dict[str, str] = {}
        self.name_to_code: Dict[str, str] = {}
        self.code_to_credits: Dict[str, str] = {}
        self.normalized_to_code: Dict[str, str] = {}
        self.acronym_to_code: Dict[str, str] = {}
        self.keyword_to_codes: Dict[str, List[str]] = defaultdict(list)
    
    def _generate_acronym(self, name: str) -> str:
        filler_words = {
            'the', 'and', 'of', 'in', 'to', 'for', 'with', 'a', 'an',
            'on', 'at', 'by', 'from', 'as', 'is', 'are', 'was', 'were'
        }
        words = name.lower().split()
        significant_words = [w for w in words if w not in filler_words]
        acronym = ''.join([w[0].upper() for w in significant_words if w])
        return acronym
    
    def load_mappings(self, mapping_text: str):
        lines = mapping_text.strip().split('\n')
        count = 0
        
        for line in lines:
            line = line.strip()
            if not line or '→' not in line:
                continue
            
            parts = line.split('→')
            if len(parts) != 3:
                continue
            
            code = parts[0].strip().upper()
            name = parts[1].strip()
            credits = parts[2].strip()
            
            self.code_to_name[code] = name
            self.name_to_code[name] = code
            self.code_to_credits[code] = credits
            
            normalized_name = self._normalize_name(name)
            self.normalized_to_code[normalized_name] = code
            
            keywords = self._extract_keywords(name)
            for keyword in keywords:
                self.keyword_to_codes[keyword].append(code)
            
            for acronym, expansion in self.ACRONYM_MAP.items():
                if expansion.lower() in name.lower():
                    self.acronym_to_code[acronym.upper()] = code
            
            auto_acronym = self._generate_acronym(name)
            if auto_acronym and len(auto_acronym) >= 2:
                if auto_acronym not in self.acronym_to_code:
                    self.acronym_to_code[auto_acronym] = code
            
            count += 1
        
        print(f"✓ Loaded {count} course mappings")
        print(f"✓ Indexed {len(self.acronym_to_code)} acronyms")
    
    def resolve_code(self, query: str) -> Tuple[Optional[str], Optional[str], List[str]]:
        query_upper = query.upper()
        query_lower = query.lower()
        
        code_match = re.search(r'\b([A-Z]{2,4}\s*\d{3,5})\b', query, re.IGNORECASE)
        if code_match:
            code = code_match.group(1).replace(' ', '').upper()
            if code in self.code_to_name:
                return code, self.code_to_name[code], []
            else:
                return None, None, [f"Course code {code} not found in database"]
        
        for name, code in self.name_to_code.items():
            if name.lower() == query_lower:
                return code, name, []
        
        query_words = query_upper.split()
        for word in query_words:
            if word in self.acronym_to_code:
                code = self.acronym_to_code[word]
                return code, self.code_to_name[code], []
        
        normalized_query = self._normalize_name(query)
        if normalized_query in self.normalized_to_code:
            code = self.normalized_to_code[normalized_query]
            return code, self.code_to_name[code], []
        
        query_keywords = self._extract_keywords(query)
        substantive_keywords = [
            kw for kw in query_keywords 
            if kw not in self.STRUCTURAL_KEYWORDS
        ]
        
        if substantive_keywords:
            candidates = self._score_candidates(substantive_keywords)
            
            if not candidates:
                return None, None, []
            
            top_score = candidates[0][1]
            tied = [c for c, s in candidates if s == top_score]
            
            if len(tied) > 1:
                ambiguities = [
                    f"{self.code_to_name[c]} ({c})" for c in tied
                ]
                return None, None, ambiguities
            
            if len(candidates) > 1 and top_score <= 3:
                top_candidates = [c for c, s in candidates[:min(3, len(candidates))]]
                ambiguities = [
                    f"{self.code_to_name[c]} ({c})" for c in top_candidates
                ]
                return None, None, ambiguities
            
            best_code = candidates[0][0]
            return best_code, self.code_to_name[best_code], []
        
        return None, None, []
    
    def get_name_from_code(self, code: str) -> Optional[str]:
        if not code:
            return None
        return self.code_to_name.get(code.upper())
    
    def get_credits_from_code(self, code: str) -> Optional[str]:
        if not code:
            return None
        code_upper = code.upper()
        credits = self.code_to_credits.get(code_upper)
        if not credits or credits == "0":
            return None
        return credits
    
    def _normalize_name(self, name: str) -> str:
        normalized = name.lower()
        normalized = re.sub(r'[^\w\s]', ' ', normalized)
        words = normalized.split()
        normalized_words = []
        for word in words:
            normalized_words.append(
                self.WORD_NORMALIZATIONS.get(word, word)
            )
        filler = {'the', 'and', 'of', 'in', 'to', 'for', 'with', 'a', 'an'}
        normalized_words = [w for w in normalized_words if w not in filler]
        normalized = ' '.join(normalized_words)
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        return normalized
    
    def _extract_keywords(self, text: str) -> List[str]:
        normalized = self._normalize_name(text)
        words = normalized.split()
        keywords = [w for w in words if len(w) >= 4]
        return keywords
    
    def _score_candidates(self, query_keywords: List[str]) -> List[Tuple[str, int]]:
        candidates = defaultdict(int)
        
        for keyword in query_keywords:
            if keyword in self.keyword_to_codes:
                for code in self.keyword_to_codes[keyword]:
                    candidates[code] += 2
            
            for indexed_keyword, codes in self.keyword_to_codes.items():
                if keyword in indexed_keyword or indexed_keyword in keyword:
                    for code in codes:
                        candidates[code] += 1
        
        sorted_candidates = sorted(
            candidates.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_candidates


class AcademicRAGSystem:
    """
    Production RAG system with structured/semantic lane separation.
    """
    
    def __init__(
        self,
        collection_name: str = "academic_syllabi",
        persist_path: str = "./vector_db",
        max_context_chars: int = 1500,
    ):
        self.collection_name = collection_name
        self.persist_path = persist_path
        self.max_context_chars = max_context_chars
        
        print("="*70)
        print("ACADEMIC SYLLABUS RAG SYSTEM")
        print("="*70)
        print(f"✓ Structured queries: Direct lookup (NO LLM)")
        print(f"✓ Semantic queries: LLM with context")
        print(f"✓ Course name resolution: Automatic")
        print(f"✓ Max context: {max_context_chars} chars\n")
        
        self.ollama = OllamaClient(
            embedding_model="nomic-embed-text",
            llm_model="mistral:7b-instruct"
        )
        
        self.course_resolver = CourseCodeResolver()
        
        mapping_file = Path("course_mappings.txt")
        if mapping_file.exists():
            with open(mapping_file, 'r', encoding='utf-8') as f:
                self.course_resolver.load_mappings(f.read())
        
        embedding_dim = self.ollama.get_embedding_dim()
        self.vector_db = AcademicVectorDB(
            collection_name=collection_name,
            embedding_dim=embedding_dim,
            persist_path=persist_path
        )
        
        print("✓ System ready\n")
    
    def _is_structured_query(self, query: str) -> tuple:
        query_lower = query.lower()
        
        if any(trigger in query_lower for trigger in [
            "course code for", "code for", "course code of", "code of"
        ]):
            return True, "COURSE_CODE"
        
        if any(trigger in query_lower for trigger in [
            "course name", "name of the course", "name of course",
            "course title", "title of the course", "title of course"
        ]):
            return True, "COURSE_NAME"
        
        if any(trigger in query_lower for trigger in [
            "how many credits", "credits for", "credits of",
            "credit hours for", "credit hours of"
        ]):
            return True, "CREDITS"
        
        if any(trigger in query_lower for trigger in [
            "syllabus", "full syllabus", "entire syllabus", "complete syllabus",
            "whole syllabus", "give me the syllabus"
        ]):
            return True, "FULL_SYLLABUS"
        
        return False, None
    
    def _extract_course_code(self, query: str) -> Optional[str]:
        patterns = [
            r'\b([A-Z]{2,4})\s*(\d{3,5})\b',
            r'\b([A-Z]{3})(\d{3})\b',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return f"{match.group(1)}{match.group(2)}".upper()
        return None
    
    def _extract_unit_number(self, query: str) -> Optional[str]:
        match = re.search(r'\bunit\s+([IVX0-9]+)\b', query, re.IGNORECASE)
        return match.group(1).upper() if match else None
    
    def _extract_course_name_from_query(self, query: str, query_type: str) -> str:
        """
        Extract course name from structured queries.
        Handles 'course code for X', 'syllabus for X', etc.
        """
        query_lower = query.lower()
        
        if query_type == "COURSE_CODE":
            patterns = [
                r'course\s+code\s+(?:for|of)\s+(.+)$',
                r'code\s+(?:for|of)\s+(.+)$',
                r'what\s+is\s+the\s+course\s+code\s+for\s+(.+)$',
                r'what\s+is\s+the\s+code\s+for\s+(.+)$',
            ]
        elif query_type == "FULL_SYLLABUS":
            patterns = [
                r'syllabus\s+(?:for|of)\s+(.+)$',
                r'full\s+syllabus\s+(?:for|of)\s+(.+)$',
                r'(?:give|show)\s+(?:me\s+)?(?:the\s+)?syllabus\s+(?:for|of)\s+(.+)$',
            ]
        else:
            return query
        
        for pattern in patterns:
            match = re.search(pattern, query_lower)
            if match:
                return match.group(1).strip()
        
        return query
    
    def _answer_structured_query(
        self,
        query_type: str,
        query: str,
        course_code: Optional[str],
        verbose: bool
    ) -> str:
        if verbose:
            print(f"  Query type: {query_type} (structured)")
        
        if query_type == "COURSE_CODE":
            course_name_query = self._extract_course_name_from_query(query, "COURSE_CODE")
            
            detected_code, detected_name, ambiguities = self.course_resolver.resolve_code(course_name_query)
            
            if ambiguities:
                return "Multiple courses found. Please be more specific:\n" + "\n".join(f"- {amb}" for amb in ambiguities)
            
            if detected_code:
                return f"The course code for {detected_name} is: {detected_code}"
            
            return "Course not found in database. Please check the course name."
        
        if query_type == "COURSE_NAME":
            name = self.course_resolver.get_name_from_code(course_code)
            if name:
                return f"The course name is: {name}"
            return "Course name not found in database."
        
        elif query_type == "CREDITS":
            credits = self.course_resolver.get_credits_from_code(course_code)
            if credits:
                return f"Credits: {credits}"
            return "Credits information not found."
        
        elif query_type == "FULL_SYLLABUS":
            if not course_code:
                course_name_query = self._extract_course_name_from_query(query, "FULL_SYLLABUS")
                detected_code, detected_name, ambiguities = self.course_resolver.resolve_code(course_name_query)
                
                if ambiguities:
                    return "Multiple courses found. Please specify:\n" + "\n".join(f"- {amb}" for amb in ambiguities)
                
                if detected_code:
                    course_code = detected_code
                else:
                    return "Course not found. Please specify the course code or name."
            
            chunks = self.vector_db.retrieve_by_course(
                course_code=course_code,
                top_k=200
            )
            
            if not chunks:
                return "Syllabus not found."
            
            sorted_chunks = sorted(chunks, key=lambda c: c['metadata']['chunk_index'])
            lines = ["="*70, f"COURSE: {course_code}", "="*70 + "\n"]
            for chunk in sorted_chunks:
                lines.append(chunk['text'])
                lines.append("")
            return "\n".join(lines)
        
        return "Not found."
    
    def _build_safe_context(self, chunks: List[Dict], max_chars: int = 1500) -> tuple:
        sorted_chunks = sorted(chunks, key=lambda c: c['metadata']['chunk_index'])
        
        context_parts = []
        total_chars = 0
        chunks_used = 0
        
        for chunk in sorted_chunks:
            text = chunk['text']
            text_len = len(text)
            
            if total_chars + text_len > max_chars:
                break
            
            context_parts.append(text)
            total_chars += text_len
            chunks_used += 1
        
        context = "\n\n".join(context_parts)
        return context, chunks_used
    
    def _build_minimal_prompt(self, query: str, context: str) -> str:
        return f"""Answer using ONLY the context below. If not in context, say: "Not in syllabus."

CONTEXT:
{context}

Q: {query}

A:"""
    
    def query(self, query_text: str, verbose: bool = True) -> Dict[str, Any]:
        if verbose:
            print("\n" + "="*70)
            print(f"QUERY: {query_text}")
            print("="*70 + "\n")
        
        is_structured, query_type = self._is_structured_query(query_text)
        
        if is_structured and query_type in ["COURSE_CODE", "FULL_SYLLABUS"]:
            if verbose:
                print(f"[STAGE 1] Structured Query: {query_type} lookup\n")
            
            course_code = self._extract_course_code(query_text)
            answer = self._answer_structured_query(query_type, query_text, course_code, verbose)
            
            return {
                "query": query_text,
                "answer": answer,
                "method": "structured",
                "chunks_retrieved": 0,
                "chunks_used": 0,
                "llm_used": False,
                "processing_time": 0.01
            }
        
        course_code = self._extract_course_code(query_text)
        
        if not course_code:
            detected_code, detected_name, ambiguities = self.course_resolver.resolve_code(query_text)
            if detected_code:
                course_code = detected_code
        
        unit_number = self._extract_unit_number(query_text)
        
        if verbose:
            print(f"[STAGE 1] Entity Extraction")
            print(f"  Course code: {course_code or 'None'}")
            print(f"  Unit: {unit_number or 'None'}")
            print(f"  Structured: {is_structured} ({query_type or 'N/A'})\n")
        
        if is_structured and not course_code:
            return {
                "query": query_text,
                "answer": "Please specify the course code for this query.",
                "method": "none",
                "chunks_retrieved": 0,
                "chunks_used": 0,
                "llm_used": False,
                "processing_time": 0.0
            }
        
        if is_structured:
            if verbose:
                print(f"[STAGE 2] STRUCTURED LANE (NO LLM)\n")
            
            answer = self._answer_structured_query(query_type, query_text, course_code, verbose)
            
            return {
                "query": query_text,
                "answer": answer,
                "method": "structured",
                "chunks_retrieved": 0,
                "chunks_used": 0,
                "llm_used": False,
                "processing_time": 0.01
            }
        
        if verbose:
            print(f"[STAGE 2] Retrieval: EXHAUSTIVE (Deterministic)\n")
        
        if not course_code:
            return {
                "query": query_text,
                "answer": "Please specify the course code.",
                "method": "none",
                "chunks_retrieved": 0,
                "chunks_used": 0,
                "llm_used": False,
                "processing_time": 0.0
            }
        
        chunks = self.vector_db.retrieve_by_course(
            course_code=course_code,
            unit_number=unit_number,
            top_k=30
        )
        
        if verbose:
            print(f"[STAGE 3] Retrieved {len(chunks)} chunks\n")
        
        if not chunks:
            return {
                "query": query_text,
                "answer": "Not in syllabus.",
                "method": "exhaustive",
                "chunks_retrieved": 0,
                "chunks_used": 0,
                "llm_used": False,
                "processing_time": 0.01
            }
        
        context, chunks_used = self._build_safe_context(chunks, self.max_context_chars)
        
        if verbose:
            print(f"[STAGE 4] Output: LLM EXTRACTION")
            print(f"  Context: {len(context)} chars from {chunks_used} chunks\n")
        
        prompt = self._build_minimal_prompt(query_text, context)
        
        try:
            answer = self._generate_with_timeout(prompt)
        except Exception as e:
            answer = f"Error: {str(e)}"
        
        return {
            "query": query_text,
            "answer": answer,
            "method": "exhaustive",
            "chunks_retrieved": len(chunks),
            "chunks_used": chunks_used,
            "llm_used": True,
            "processing_time": 0.5
        }
    
    def _generate_with_timeout(self, prompt: str) -> str:
        try:
            response = requests.post(
                self.ollama.generate_endpoint,
                json={
                    "model": self.ollama.llm_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.0,
                        "num_predict": 300,
                        "num_ctx": 2048,
                    }
                },
                timeout=45
            )
            
            if response.status_code == 200:
                return response.json()['response'].strip()
            else:
                return f"Error: HTTP {response.status_code}"
        
        except requests.exceptions.Timeout:
            return "Error: LLM timeout"
        except Exception as e:
            return f"Error: {str(e)}"


class InteractiveInterface:
    def __init__(self, rag_system: AcademicRAGSystem):
        self.rag = rag_system
    
    def run(self):
        print("\n" + "="*70)
        print("INTERACTIVE QUERY MODE")
        print("="*70)
        print("\nCommands:")
        print("  <your question>  - Ask about the syllabus")
        print("  quit / exit      - Exit")
        print("\nExamples:")
        print("  What is the course code for DevOps?")
        print("  Syllabus for Data Structures")
        print("  Give me the full syllabus for CS3301")
        print("  What are the objectives of CCS342?")
        print("  How many credits is PH3151?")
        print("="*70 + "\n")
        
        while True:
            try:
                user_input = input("📚 Query> ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!\n")
                    break
                
                result = self.rag.query(user_input, verbose=True)
                
                print("─"*70)
                print("ANSWER:")
                print("─"*70)
                print(result['answer'])
                print("─"*70)
                print(f"Method: {result['method']} | Retrieved: {result['chunks_retrieved']} | LLM: {result['llm_used']}")
                print("="*70 + "\n")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!\n")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}\n")


def main():
    rag = AcademicRAGSystem(
        collection_name="academic_syllabi",
        persist_path="./vector_db",
        max_context_chars=1500
    )
    
    try:
        info = rag.vector_db.client.get_collection(rag.collection_name)
        print(f"✓ Database loaded: {info.points_count} chunks\n")
    except:
        print("❌ Database not found!")
        print("Please run ingestion first:")
        print("  python ingest.py")
        sys.exit(1)
    
    interface = InteractiveInterface(rag)
    interface.run()


if __name__ == "__main__":
    import requests
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "server":
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        from pydantic import BaseModel, Field
        import threading
        import uvicorn
        
        class QueryRequest(BaseModel):
            query: str = Field(..., min_length=1)
            session_id: Optional[str] = None
            verbose: bool = False
        
        class QueryResponse(BaseModel):
            query: str
            answer: str
            method: str
            chunks_retrieved: int
            chunks_used: int
            llm_used: bool
            processing_time: float
        
        class HealthResponse(BaseModel):
            status: str
            runtime_initialized: bool
        
        app = FastAPI(title="Academic Syllabus RAG API", version="2.6.0")
        
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["http://localhost:5173", "http://localhost:3000"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        runtime_instance: Optional[AcademicRAGSystem] = None
        
        def init_runtime():
            global runtime_instance
            runtime_instance = AcademicRAGSystem(
                collection_name="academic_syllabi",
                persist_path="./vector_db",
                max_context_chars=1500
            )
        
        @app.on_event("startup")
        async def startup():
            t = threading.Thread(target=init_runtime)
            t.start()
            t.join(30)
            if runtime_instance is None:
                raise RuntimeError("Runtime initialization failed")
        
        @app.post("/query", response_model=QueryResponse)
        async def query_endpoint(req: QueryRequest):
            if runtime_instance is None:
                raise HTTPException(503, "Runtime not initialized")
            result = runtime_instance.query(req.query, verbose=req.verbose)
            return QueryResponse(**result)
        
        @app.get("/health", response_model=HealthResponse)
        async def health():
            return HealthResponse(
                status="healthy" if runtime_instance else "initializing",
                runtime_initialized=runtime_instance is not None
            )
        
        @app.get("/")
        async def root():
            return {"name": "Academic Syllabus RAG API", "version": "2.6.0", "status": "running"}
        
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        main()