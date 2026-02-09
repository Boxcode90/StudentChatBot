"""
Structured Academic Store - NO EMBEDDINGS
==========================================
Stores objectives, outcomes, textbooks, references, lab exercises
as structured data with indexed lookup.

NO SEMANTIC SEARCH - deterministic retrieval only.

Version: 1.2 (Boundary enforcement fixes)
"""

import json
import pickle
import re
from pathlib import Path
from typing import Optional, List, Dict, Any
from models import (
    CourseMetadata, CourseObjectives, CourseOutcomes,
    CourseTextbooks, CourseReferences, CourseLabExercises,
    UnitInfo, Textbook, Reference, LabExercise
)


class StructuredAcademicStore:
    """
    Key-value store for structured syllabus data.
    Uses simple file-based storage with JSON serialization.
    
    DESIGN:
    - One file per data type per course
    - No embeddings, no vector search
    - Pure indexed lookup by course code
    """
    
    def __init__(self, persist_path: str = "./structured_store"):
        self.persist_path = Path(persist_path)
        self.persist_path.mkdir(parents=True, exist_ok=True)
        
        # In-memory cache for fast access
        self._cache: Dict[str, Dict[str, Any]] = {
            'metadata': {},
            'objectives': {},
            'outcomes': {},
            'textbooks': {},
            'references': {},
            'lab_exercises': {},
            'units': {},
        }
        
        self._load_cache()
    
    def _get_file_path(self, data_type: str, course_code: str) -> Path:
        """Get file path for specific data type and course."""
        return self.persist_path / data_type / f"{course_code}.json"
    
    def _load_cache(self):
        """Load all structured data into memory cache."""
        data_types = ['metadata', 'objectives', 'outcomes', 'textbooks', 
                     'references', 'lab_exercises', 'units']
        
        for data_type in data_types:
            type_dir = self.persist_path / data_type
            if type_dir.exists():
                for file_path in type_dir.glob("*.json"):
                    course_code = file_path.stem
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            self._cache[data_type][course_code] = data
                    except:
                        pass
    
    def _save_data(self, data_type: str, course_code: str, data: Dict[str, Any]):
        """Save data to file and cache."""
        file_path = self._get_file_path(data_type, course_code)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        self._cache[data_type][course_code] = data
    
    def _clean_book_entry(self, text: str) -> str:
        """
        FIX 1: Remove section leakage from book entries.
        
        Strategy:
        1. Stop at next section header (CO-PO mappings, etc.)
        2. Remove table rows and markdown syntax
        3. Remove footer patterns
        """
        if not text:
            return text
        
        # FIX 1: Stop at section boundaries - truncate at CO-PO headers
        # Patterns that indicate start of a new section
        section_boundaries = [
            r'\n\s*\*\*CO[\'s\-–\s]*PO',  # Bold CO-PO headers
            r'\n\s*CO[\'s\-–\s]*PO[\'s\-–\s]*&',  # Plain CO-PO headers with &
            r'\n\s*#+\s*CO',  # Markdown headers starting with CO
            r'\n\s*\|\s*CO\d+',  # Table rows starting with CO
        ]
        
        earliest_boundary = len(text)
        for pattern in section_boundaries:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                earliest_boundary = min(earliest_boundary, match.start())
        
        # Truncate at earliest boundary
        if earliest_boundary < len(text):
            text = text[:earliest_boundary]
        
        # Remove any remaining CO-PO/PSO patterns
        text = re.sub(r'\*\*CO[\'s]*[-–\s]*PO[\'s]*.*?(?=\n|$)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'PO[\'s]*Col\d+.*?(?=\n|$)', '', text, flags=re.IGNORECASE)
        
        # Remove lines with table syntax and CO/PO/PSO markers
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Skip table borders
            if re.match(r'^[\s\-\|:]+$', line):
                continue
            # Skip lines with CO/PO/PSO and pipes (table data)
            if re.search(r'\b(CO|PO|PSO)\d*\b', line, re.IGNORECASE) and '|' in line:
                continue
            # Skip correlation legend
            if re.search(r'(low|medium|high).*correlation', line, re.IGNORECASE):
                continue
            # Skip markdown table syntax
            if line.strip().startswith('|'):
                continue
            
            cleaned_lines.append(line)
        
        text = '\n'.join(cleaned_lines)
        
        # Remove footer patterns
        text = re.sub(r'Padeepz\s+App.*?(?=\n|$)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'#\s*$', '', text)
        
        # Collapse multiple newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Trim whitespace
        text = text.strip()
        
        return text
    
    def _clean_list_entry(self, text: str) -> str:
        """
        FIX 1: Clean individual list entries (objectives, outcomes).
        
        Removes table syntax and CO-PO mappings from list items.
        """
        if not text:
            return text
        
        # Remove table syntax
        text = re.sub(r'\|', '', text)
        
        # Remove CO/PO/PSO markers
        text = re.sub(r'\b(CO|PO|PSO)\d+\b', '', text)
        
        # Remove excess whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    # =========================================================================
    # COURSE METADATA
    # =========================================================================
    
    def store_metadata(self, metadata: CourseMetadata):
        """Store course metadata."""
        data = {
            'course_code': metadata.course_code,
            'course_name': metadata.course_name,
            'credits': metadata.credits,
            'department': metadata.department,
            'year': metadata.year,
            'semester': metadata.semester,
        }
        self._save_data('metadata', metadata.course_code, data)
    
    def get_metadata(self, course_code: str) -> Optional[CourseMetadata]:
        """Retrieve course metadata."""
        data = self._cache['metadata'].get(course_code)
        if not data:
            return None
        
        return CourseMetadata(
            course_code=data['course_code'],
            course_name=data['course_name'],
            credits=data['credits'],
            department=data.get('department'),
            year=data.get('year'),
            semester=data.get('semester'),
        )
    
    # =========================================================================
    # COURSE OBJECTIVES
    # =========================================================================
    
    def store_objectives(self, objectives: CourseObjectives):
        """Store course objectives."""
        data = {
            'course_code': objectives.course_code,
            'objectives': objectives.objectives,
        }
        self._save_data('objectives', objectives.course_code, data)
    
    def get_objectives(self, course_code: str) -> Optional[CourseObjectives]:
        """
        FIX 1: Retrieve course objectives with cleaning.
        """
        data = self._cache['objectives'].get(course_code)
        if not data:
            return None
        
        # Clean each objective
        cleaned_objectives = [
            self._clean_list_entry(obj) for obj in data['objectives']
        ]
        
        # Filter out empty entries
        cleaned_objectives = [obj for obj in cleaned_objectives if obj]
        
        return CourseObjectives(
            course_code=data['course_code'],
            objectives=cleaned_objectives,
        )
    
    # =========================================================================
    # COURSE OUTCOMES
    # =========================================================================
    
    def store_outcomes(self, outcomes: CourseOutcomes):
        """Store course outcomes."""
        data = {
            'course_code': outcomes.course_code,
            'outcomes': outcomes.outcomes,
        }
        self._save_data('outcomes', outcomes.course_code, data)
    
    def get_outcomes(self, course_code: str) -> Optional[CourseOutcomes]:
        """
        FIX 1: Retrieve course outcomes with cleaning.
        """
        data = self._cache['outcomes'].get(course_code)
        if not data:
            return None
        
        # Clean each outcome
        cleaned_outcomes = []
        for outcome in data['outcomes']:
            if isinstance(outcome, dict):
                cleaned = outcome.copy()
                if 'description' in cleaned:
                    cleaned['description'] = self._clean_list_entry(cleaned['description'])
                if cleaned.get('description'):  # Only keep if description is non-empty
                    cleaned_outcomes.append(cleaned)
            else:
                cleaned_text = self._clean_list_entry(str(outcome))
                if cleaned_text:
                    cleaned_outcomes.append(cleaned_text)
        
        return CourseOutcomes(
            course_code=data['course_code'],
            outcomes=cleaned_outcomes,
        )
    
    # =========================================================================
    # TEXTBOOKS
    # =========================================================================
    
    def store_textbooks(self, textbooks: CourseTextbooks):
        """Store course textbooks."""
        data = {
            'course_code': textbooks.course_code,
            'textbooks': [
                {
                    'title': tb.title,
                    'authors': tb.authors,
                    'edition': tb.edition,
                    'publisher': tb.publisher,
                    'year': tb.year,
                }
                for tb in textbooks.textbooks
            ],
        }
        self._save_data('textbooks', textbooks.course_code, data)
    
    def get_textbooks(self, course_code: str) -> Optional[CourseTextbooks]:
        """
        FIX 1: Retrieve course textbooks with boundary enforcement.
        """
        data = self._cache['textbooks'].get(course_code)
        if not data:
            return None
        
        textbooks = []
        for tb in data['textbooks']:
            # Clean title and authors from section leakage
            title = self._clean_book_entry(tb['title'])
            authors = self._clean_book_entry(tb.get('authors', '')) if tb.get('authors') else None
            
            # Skip entries that became empty after cleaning
            if not title:
                continue
            
            textbooks.append(Textbook(
                title=title,
                authors=authors,
                edition=tb.get('edition'),
                publisher=tb.get('publisher'),
                year=tb.get('year'),
            ))
        
        return CourseTextbooks(
            course_code=data['course_code'],
            textbooks=textbooks,
        )
    
    # =========================================================================
    # REFERENCES
    # =========================================================================
    
    def store_references(self, references: CourseReferences):
        """Store course references."""
        data = {
            'course_code': references.course_code,
            'references': [
                {
                    'title': ref.title,
                    'authors': ref.authors,
                    'edition': ref.edition,
                    'publisher': ref.publisher,
                    'year': ref.year,
                }
                for ref in references.references
            ],
        }
        self._save_data('references', references.course_code, data)
    
    def get_references(self, course_code: str) -> Optional[CourseReferences]:
        """
        FIX 1: Retrieve course references with boundary enforcement.
        """
        data = self._cache['references'].get(course_code)
        if not data:
            return None
        
        references = []
        for ref in data['references']:
            # Clean title and authors from section leakage
            title = self._clean_book_entry(ref['title'])
            authors = self._clean_book_entry(ref.get('authors', '')) if ref.get('authors') else None
            
            # Skip entries that became empty after cleaning
            if not title:
                continue
            
            references.append(Reference(
                title=title,
                authors=authors,
                edition=ref.get('edition'),
                publisher=ref.get('publisher'),
                year=ref.get('year'),
            ))
        
        return CourseReferences(
            course_code=data['course_code'],
            references=references,
        )
    
    # =========================================================================
    # LAB EXERCISES
    # =========================================================================
    
    def store_lab_exercises(self, exercises: CourseLabExercises):
        """Store lab exercises."""
        data = {
            'course_code': exercises.course_code,
            'exercises': [
                {
                    'number': ex.number,
                    'title': ex.title,
                    'description': ex.description,
                }
                for ex in exercises.exercises
            ],
        }
        self._save_data('lab_exercises', exercises.course_code, data)
    
    def get_lab_exercises(self, course_code: str) -> Optional[CourseLabExercises]:
        """Retrieve lab exercises."""
        data = self._cache['lab_exercises'].get(course_code)
        if not data:
            return None
        
        exercises = [
            LabExercise(
                number=ex['number'],
                title=ex['title'],
                description=ex.get('description'),
            )
            for ex in data['exercises']
        ]
        
        return CourseLabExercises(
            course_code=data['course_code'],
            exercises=exercises,
        )
    
    # =========================================================================
    # UNIT INFO (structure only, NOT content)
    # =========================================================================
    
    def store_units(self, course_code: str, units: List[UnitInfo]):
        """Store unit structure information."""
        data = {
            'course_code': course_code,
            'units': [
                {
                    'unit_number': u.unit_number,
                    'unit_title': u.unit_title,
                    'hours': u.hours,
                }
                for u in units
            ],
        }
        self._save_data('units', course_code, data)
    
    def get_units(self, course_code: str) -> Optional[List[UnitInfo]]:
        """Retrieve unit structure."""
        data = self._cache['units'].get(course_code)
        if not data:
            return None
        
        units = [
            UnitInfo(
                course_code=data['course_code'],
                unit_number=u['unit_number'],
                unit_title=u['unit_title'],
                hours=u.get('hours'),
            )
            for u in data['units']
        ]
        
        return units
    
    # =========================================================================
    # BULK OPERATIONS
    # =========================================================================
    
    def get_all_course_codes(self) -> List[str]:
        """Get all stored course codes."""
        codes = set()
        for cache_type in self._cache.values():
            codes.update(cache_type.keys())
        return sorted(list(codes))
    
    def get_course_summary(self, course_code: str) -> Dict[str, bool]:
        """Check which data types are available for a course."""
        return {
            'metadata': course_code in self._cache['metadata'],
            'objectives': course_code in self._cache['objectives'],
            'outcomes': course_code in self._cache['outcomes'],
            'textbooks': course_code in self._cache['textbooks'],
            'references': course_code in self._cache['references'],
            'lab_exercises': course_code in self._cache['lab_exercises'],
            'units': course_code in self._cache['units'],
        }