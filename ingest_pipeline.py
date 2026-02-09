"""
Refactored Ingestion Pipeline - Structured + Semantic Separation
=================================================================
ONE-TIME EXECUTION: Ingests academic syllabus data.

ARCHITECTURE:
- Structured sections → StructuredAcademicStore (NO embeddings)
- Unit content → SemanticVectorStore (WITH embeddings)

Run when:
- First setup
- New syllabus documents added
- Re-indexing needed

Version: 2.0
"""

import re
import hashlib
import time
import argparse
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path

from models import (
    CourseMetadata, CourseObjectives, CourseOutcomes,
    CourseTextbooks, CourseReferences, CourseLabExercises,
    UnitInfo, Textbook, Reference, LabExercise, ChunkMetadata
)
from structured_store import StructuredAcademicStore
from semantic_store import SemanticVectorStore
from course_resolver import CourseCodeResolver
from ollama_client import OllamaClient


# =============================================================================
# MARKDOWN CLEANER
# =============================================================================

class MarkdownCleaner:
    """Clean raw markdown syllabi."""
    
    @staticmethod
    def clean(content: str) -> str:
        """Remove noise while preserving structure."""
        # Remove page markers
        content = re.sub(r'^(?:Page\s+)?\d+\s*$', '', content, flags=re.MULTILINE)
        content = re.sub(r'^\s*[-–—]\s*\d+\s*[-–—]\s*$', '', content, flags=re.MULTILINE)
        
        # Normalize whitespace
        content = re.sub(r' {2,}', ' ', content)
        content = re.sub(r'\n{4,}', '\n\n\n', content)
        content = '\n'.join(line.rstrip() for line in content.split('\n'))
        
        # Fix broken formatting
        content = re.sub(r'^\s*[•·◦]\s+', '- ', content, flags=re.MULTILINE)
        content = re.sub(r'^(#{1,6})([^\s#])', r'\1 \2', content, flags=re.MULTILINE)
        
        return content.strip()


# =============================================================================
# SYLLABUS PARSER - Extract Structured Sections
# =============================================================================

class SyllabusParser:
    """
    Parse syllabus into structured sections.
    
    Extracts:
    - Course metadata (name, credits)
    - Objectives
    - Outcomes
    - Textbooks
    - References
    - Lab exercises
    - Unit structure
    """
    
    def __init__(self, course_resolver: CourseCodeResolver):
        self.course_resolver = course_resolver
        self.course_pattern = re.compile(r'\b([A-Z]{2,4})\s*(\d{3,5})\b')
    
    def parse_document(self, content: str, doc_id: str) -> Dict[str, Any]:
        """
        Parse full document into course sections.
        
        Returns:
            {
                'courses': {
                    'CS3301': {
                        'metadata': CourseMetadata,
                        'objectives': CourseObjectives,
                        'outcomes': CourseOutcomes,
                        'textbooks': CourseTextbooks,
                        'references': CourseReferences,
                        'lab_exercises': CourseLabExercises,
                        'units': List[UnitInfo],
                        'unit_contents': {
                            'I': 'unit text...',
                            'II': 'unit text...',
                        }
                    }
                }
            }
        """
        course_sections = self._split_by_course(content)
        
        parsed_courses = {}
        
        for course_code, course_text in course_sections.items():
            parsed = self._parse_course_section(course_code, course_text)
            parsed_courses[course_code] = parsed
        
        return {'courses': parsed_courses}
    
    def _split_by_course(self, content: str) -> Dict[str, str]:
        """Split document by course code."""
        courses = {}
        lines = content.split('\n')
        
        current_course = None
        current_lines = []
        
        for line in lines:
            match = self.course_pattern.search(line)
            
            if match and (line.startswith('#') or '**' in line or len(line) < 100):
                if current_course and current_lines:
                    courses[current_course] = '\n'.join(current_lines)
                
                current_course = f"{match.group(1)}{match.group(2)}".upper()
                current_lines = [line]
            elif current_course:
                current_lines.append(line)
        
        if current_course and current_lines:
            courses[current_course] = '\n'.join(current_lines)
        
        return courses
    
    def _parse_course_section(self, course_code: str, text: str) -> Dict[str, Any]:
        """Parse single course section."""
        result = {
            'metadata': self._extract_metadata(course_code, text),
            'objectives': self._extract_objectives(course_code, text),
            'outcomes': self._extract_outcomes(course_code, text),
            'textbooks': self._extract_textbooks(course_code, text),
            'references': self._extract_references(course_code, text),
            'lab_exercises': self._extract_lab_exercises(course_code, text),
            'units': [],
            'unit_contents': {}
        }
        
        # Parse units
        units_data = self._extract_units(course_code, text)
        result['units'] = units_data['units']
        result['unit_contents'] = units_data['contents']
        
        return result
    
    def _extract_metadata(self, course_code: str, text: str) -> CourseMetadata:
        """Extract course metadata."""
        # Get name from resolver
        course_name = self.course_resolver.get_name_from_code(course_code)
        
        # Fallback: parse from text
        if not course_name:
            lines = text.split('\n')
            for line in lines[:20]:
                if course_code in line:
                    clean = re.sub(r'[#*_\[\]]', '', line)
                    clean = re.sub(r'\s+', ' ', clean).strip()
                    
                    if '-' in clean or '–' in clean or ':' in clean:
                        parts = re.split(r'[-–—:]', clean)
                        for part in parts:
                            if course_code not in part and len(part) > 3:
                                course_name = part.strip()
                                break
                    
                    if course_name:
                        break
        
        # Extract credits
        credits = self.course_resolver.get_credits_from_code(course_code)
        
        if not credits:
            for line in text.split('\n')[:30]:
                if 'L' in line and 'T' in line and 'P' in line and 'C' in line:
                    match = re.search(r'(\d+)\s+(\d+)\s+(\d+)\s+(\d+)', line)
                    if match:
                        credits = f"{match.group(1)}-{match.group(2)}-{match.group(3)}-{match.group(4)}"
                        break
        
        # Parse code structure
        structure = self.course_resolver.parse_code_structure(course_code)
        
        return CourseMetadata(
            course_code=course_code,
            course_name=course_name or "Unknown Course",
            credits=credits or "0",
            department=structure.get('department'),
            year=structure.get('year'),
            semester=structure.get('semester'),
        )
    
    def _extract_objectives(self, course_code: str, text: str) -> Optional[CourseObjectives]:
        """Extract course objectives."""
        pattern = r'\*{0,2}COURSE OBJECTIVES?\*{0,2}(.*?)(?=\*{0,2}(?:COURSE OUTCOMES?|UNIT|TEXT BOOKS?|$))'
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        
        if not match:
            return None
        
        section = match.group(1)
        objectives = []
        
        # Extract numbered or bulleted items
        lines = section.split('\n')
        current_obj = ""
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check for numbered or bulleted item
            if re.match(r'^[\d•\-]\s*\.?\s*', line):
                if current_obj:
                    objectives.append(current_obj.strip())
                current_obj = re.sub(r'^[\d•\-]\s*\.?\s*', '', line)
            else:
                current_obj += " " + line
        
        if current_obj:
            objectives.append(current_obj.strip())
        
        if objectives:
            return CourseObjectives(
                course_code=course_code,
                objectives=objectives
            )
        
        return None
    
    def _extract_outcomes(self, course_code: str, text: str) -> Optional[CourseOutcomes]:
        """Extract course outcomes."""
        pattern = r'\*{0,2}COURSE OUTCOMES?\*{0,2}(.*?)(?=\*{0,2}(?:UNIT|TEXT BOOKS?|REFERENCES|$))'
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        
        if not match:
            return None
        
        section = match.group(1)
        outcomes = []
        
        lines = section.split('\n')
        current_outcome = ""
        current_code = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check for CO code
            co_match = re.match(r'(CO\d+)\s*:?\s*(.*)', line, re.IGNORECASE)
            if co_match:
                if current_code and current_outcome:
                    outcomes.append({
                        'code': current_code,
                        'description': current_outcome.strip()
                    })
                current_code = co_match.group(1).upper()
                current_outcome = co_match.group(2)
            else:
                current_outcome += " " + line
        
        if current_code and current_outcome:
            outcomes.append({
                'code': current_code,
                'description': current_outcome.strip()
            })
        
        if outcomes:
            return CourseOutcomes(
                course_code=course_code,
                outcomes=outcomes
            )
        
        return None
    
    def _extract_textbooks(self, course_code: str, text: str) -> Optional[CourseTextbooks]:
        """Extract textbooks."""
        pattern = r'\*{0,2}TEXT\s*BOOKS?\*{0,2}(.*?)(?=\*{0,2}(?:REFERENCES|UNIT|$))'
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        
        if not match:
            return None
        
        section = match.group(1)
        textbooks = []
        
        # Parse numbered items
        items = re.split(r'\n\s*\d+\.\s*', section)
        for item in items[1:]:  # Skip first empty split
            item = item.strip()
            if len(item) < 10:
                continue
            
            # Try to parse: Title, Author, Edition, Publisher, Year
            textbooks.append(Textbook(title=item))
        
        if textbooks:
            return CourseTextbooks(
                course_code=course_code,
                textbooks=textbooks
            )
        
        return None
    
    def _extract_references(self, course_code: str, text: str) -> Optional[CourseReferences]:
        """Extract references."""
        pattern = r'\*{0,2}REFERENCES\*{0,2}(.*?)(?=\*{0,2}(?:UNIT|$))'
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        
        if not match:
            return None
        
        section = match.group(1)
        references = []
        
        # Parse numbered items
        items = re.split(r'\n\s*\d+\.\s*', section)
        for item in items[1:]:
            item = item.strip()
            if len(item) < 10:
                continue
            
            references.append(Reference(title=item))
        
        if references:
            return CourseReferences(
                course_code=course_code,
                references=references
            )
        
        return None
    
    def _extract_lab_exercises(self, course_code: str, text: str) -> Optional[CourseLabExercises]:
        """Extract lab exercises."""
        pattern = r'\*{0,2}(?:LIST OF EXERCISES|LAB EXERCISES|EXPERIMENTS)\*{0,2}(.*?)(?=\*{0,2}(?:TOTAL|$))'
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        
        if not match:
            return None
        
        section = match.group(1)
        exercises = []
        
        # Parse numbered items
        items = re.split(r'\n\s*(\d+)\.\s*', section)
        for i in range(1, len(items), 2):
            if i+1 < len(items):
                num = int(items[i])
                title = items[i+1].strip().split('\n')[0]
                exercises.append(LabExercise(number=num, title=title))
        
        if exercises:
            return CourseLabExercises(
                course_code=course_code,
                exercises=exercises
            )
        
        return None
    
    def _extract_units(self, course_code: str, text: str) -> Dict[str, Any]:
        """Extract unit structure and content."""
        unit_pattern = re.compile(
            r'\*{0,2}UNIT\s+([IVX]+)\*{0,2}\s*[:\-]?\s*(.*?)$',
            re.MULTILINE
        )
        
        units = []
        contents = {}
        
        matches = list(unit_pattern.finditer(text))
        
        for i, match in enumerate(matches):
            unit_num = match.group(1)
            unit_title = match.group(2).strip()
            
            # Extract content between this unit and next
            start = match.end()
            end = matches[i+1].start() if i+1 < len(matches) else len(text)
            content = text[start:end]
            
            # Stop at next major section
            for boundary in ['**TEXT BOOKS', '**REFERENCES', '**TOTAL']:
                if boundary in content:
                    content = content[:content.index(boundary)]
                    break
            
            units.append(UnitInfo(
                course_code=course_code,
                unit_number=unit_num,
                unit_title=unit_title
            ))
            
            contents[unit_num] = content.strip()
        
        return {'units': units, 'contents': contents}


# =============================================================================
# UNIT CHUNKER - For Semantic Content Only
# =============================================================================

class UnitChunker:
    """Chunk unit content for embedding."""
    
    def __init__(self, chunk_size: int = 400):
        self.chunk_size = chunk_size
    
    def chunk_unit_content(
        self,
        course_code: str,
        course_name: str,
        unit_number: str,
        unit_title: str,
        content: str,
        doc_id: str
    ) -> List[Tuple[str, ChunkMetadata]]:
        """Chunk single unit content."""
        chunks = []
        
        words = content.split()
        
        for i in range(0, len(words), self.chunk_size):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            chunk_id = hashlib.sha256(
                f"{doc_id}:{course_code}:{unit_number}:{i}".encode()
            ).hexdigest()[:16]
            
            metadata = ChunkMetadata(
                chunk_id=chunk_id,
                doc_id=doc_id,
                primary_course_code=course_code,
                course_name=course_name,
                unit_number=unit_number,
                unit_title=unit_title,
                section_path=f"{course_code} > Unit {unit_number}",
                chunk_index=i // self.chunk_size,
                word_count=len(chunk_words),
                char_start=i * self.chunk_size,
                char_end=(i + len(chunk_words)) * self.chunk_size,
                prev_chunk_id=None,
                next_chunk_id=None
            )
            
            chunks.append((chunk_text, metadata))
        
        # Link chunks
        for i in range(len(chunks)):
            if i > 0:
                chunks[i][1].prev_chunk_id = chunks[i-1][1].chunk_id
            if i < len(chunks) - 1:
                chunks[i][1].next_chunk_id = chunks[i+1][1].chunk_id
        
        return chunks


# =============================================================================
# INGESTION ORCHESTRATOR
# =============================================================================

class IngestionPipeline:
    """
    Complete ingestion orchestrator.
    
    ARCHITECTURE:
    1. Clean markdown
    2. Parse into structured sections
    3. Store structured data → StructuredAcademicStore
    4. Chunk unit content
    5. Embed unit content
    6. Store embeddings → SemanticVectorStore
    """
    
    def __init__(
        self,
        collection_name: str,
        persist_path: str,
        structured_store_path: str,
        mapping_file: Optional[str] = None
    ):
        print("="*70)
        print("INGESTION PIPELINE v2.0")
        print("="*70)
        print("Architecture: Structured + Semantic Separation\n")
        
        # Initialize course resolver
        self.course_resolver = CourseCodeResolver()
        if mapping_file and Path(mapping_file).exists():
            with open(mapping_file, 'r', encoding='utf-8') as f:
                self.course_resolver.load_mappings(f.read())
        
        # Initialize Ollama
        self.ollama = OllamaClient()
        
        # Initialize stores
        self.structured_store = StructuredAcademicStore(structured_store_path)
        
        embedding_dim = self.ollama.get_embedding_dim()
        self.semantic_store = SemanticVectorStore(
            collection_name=collection_name,
            embedding_dim=embedding_dim,
            persist_path=persist_path
        )
        
        # Initialize components
        self.cleaner = MarkdownCleaner()
        self.parser = SyllabusParser(self.course_resolver)
        self.chunker = UnitChunker(chunk_size=400)
        
        print("✓ Pipeline ready\n")
    
    def ingest_document(self, markdown_path: str, doc_id: Optional[str] = None):
        """Run complete ingestion."""
        start_time = time.time()
        
        print("="*70)
        print("STARTING INGESTION")
        print("="*70 + "\n")
        
        # Load
        print(f"[1/6] Loading: {markdown_path}")
        with open(markdown_path, 'r', encoding='utf-8') as f:
            raw_content = f.read()
        doc_id = doc_id or Path(markdown_path).stem
        print(f"  Size: {len(raw_content):,} chars\n")
        
        # Clean
        print(f"[2/6] Cleaning markdown...")
        cleaned = self.cleaner.clean(raw_content)
        print(f"  Cleaned: {len(cleaned):,} chars\n")
        
        # Parse
        print(f"[3/6] Parsing structured sections...")
        parsed = self.parser.parse_document(cleaned, doc_id)
        print(f"  Found {len(parsed['courses'])} courses\n")
        
        # Store structured data
        print(f"[4/6] Storing structured data...")
        for course_code, course_data in parsed['courses'].items():
            if course_data['metadata']:
                self.structured_store.store_metadata(course_data['metadata'])
            if course_data['objectives']:
                self.structured_store.store_objectives(course_data['objectives'])
            if course_data['outcomes']:
                self.structured_store.store_outcomes(course_data['outcomes'])
            if course_data['textbooks']:
                self.structured_store.store_textbooks(course_data['textbooks'])
            if course_data['references']:
                self.structured_store.store_references(course_data['references'])
            if course_data['lab_exercises']:
                self.structured_store.store_lab_exercises(course_data['lab_exercises'])
            if course_data['units']:
                self.structured_store.store_units(course_code, course_data['units'])
        print(f"  ✓ Structured data stored\n")
        
        # Chunk unit content
        print(f"[5/6] Chunking unit content...")
        all_chunks = []
        for course_code, course_data in parsed['courses'].items():
            metadata = course_data['metadata']
            for unit_num, unit_content in course_data['unit_contents'].items():
                unit_info = next(
                    (u for u in course_data['units'] if u.unit_number == unit_num),
                    None
                )
                
                if unit_info and len(unit_content) > 50:
                    chunks = self.chunker.chunk_unit_content(
                        course_code=course_code,
                        course_name=metadata.course_name,
                        unit_number=unit_num,
                        unit_title=unit_info.unit_title,
                        content=unit_content,
                        doc_id=doc_id
                    )
                    all_chunks.extend(chunks)
        print(f"  Generated {len(all_chunks)} chunks\n")
        
        # Embed and store
        if all_chunks:
            print(f"[6/6] Generating embeddings and storing...")
            texts = [c[0] for c in all_chunks]
            embeddings = self.ollama.embed_batch(texts)
            self.semantic_store.ingest_chunks(all_chunks, embeddings)
        
        elapsed = time.time() - start_time
        
        print(f"\n{'='*70}")
        print(f"✓ INGESTION COMPLETE")
        print(f"{'='*70}")
        print(f"  Time: {elapsed:.1f}s")
        print(f"  Courses: {len(parsed['courses'])}")
        print(f"  Chunks: {len(all_chunks)}")
        print(f"{'='*70}\n")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Ingest academic syllabus')
    parser.add_argument('markdown_file', type=str, help='Syllabus markdown file')
    parser.add_argument('--collection', type=str, default='academic_syllabi_v3',
                       help='Vector collection name')
    parser.add_argument('--vector-path', type=str, default='./vector_db',
                       help='Vector DB path')
    parser.add_argument('--structured-path', type=str, default='./structured_store',
                       help='Structured store path')
    parser.add_argument('--mapping-file', type=str, default='course_mappings.txt',
                       help='Course mapping file')
    
    args = parser.parse_args()
    
    if not Path(args.markdown_file).exists():
        print(f"❌ File not found: {args.markdown_file}")
        return
    
    pipeline = IngestionPipeline(
        collection_name=args.collection,
        persist_path=args.vector_path,
        structured_store_path=args.structured_path,
        mapping_file=args.mapping_file if Path(args.mapping_file).exists() else None
    )
    
    pipeline.ingest_document(args.markdown_file)


if __name__ == "__main__":
    main()