"""
Course Code Resolver - Deterministic Two-Way Mapping
====================================================
Handles course name ↔ code resolution with:
- Full names
- Acronyms (OOP, DSA, OS, DBMS, etc.)
- Aliases and variations
- Aggressive normalization
- Ambiguity detection
- Auto-generated acronyms

Version: 1.3 (Auto-acronym generation + ambiguity fixes)
"""

import re
from typing import Optional, List, Dict, Tuple
from collections import defaultdict


class CourseCodeResolver:
    """
    Bidirectional course code ↔ name resolver.
    This is IDENTIFIER RESOLUTION, not retrieval.
    """
    
    # Common acronyms and their expansions (manual - takes precedence)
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
    
    # Common word normalizations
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
    
    # Words that indicate structural queries, NOT course content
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
        
        # Normalized indexes for fuzzy matching
        self.normalized_to_code: Dict[str, str] = {}
        self.acronym_to_code: Dict[str, str] = {}
        self.keyword_to_codes: Dict[str, List[str]] = defaultdict(list)
        
        # Alias support
        self.aliases: Dict[str, List[str]] = defaultdict(list)
    
    def _generate_acronym(self, name: str) -> str:
        """
        Generate acronym from course name using first letters of significant words.
        
        Examples:
        - "History of Science and Technology" → "HST"
        - "Object Oriented Programming" → "OOP"
        - "Data Structures and Algorithms" → "DSA"
        """
        # Remove common filler words
        filler_words = {
            'the', 'and', 'of', 'in', 'to', 'for', 'with', 'a', 'an',
            'on', 'at', 'by', 'from', 'as', 'is', 'are', 'was', 'were'
        }
        
        words = name.lower().split()
        significant_words = [w for w in words if w not in filler_words]
        
        # Take first letter of each significant word
        acronym = ''.join([w[0].upper() for w in significant_words if w])
        
        return acronym
    
    def load_mappings(self, mapping_text: str):
        """
        Load course mappings from text file.
        Format: CODE → NAME → CREDITS
        
        Auto-generates acronyms for all courses.
        """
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
            
            # Store primary mappings
            self.code_to_name[code] = name
            self.name_to_code[name] = code
            self.code_to_credits[code] = credits
            
            # Build normalized index
            normalized_name = self._normalize_name(name)
            self.normalized_to_code[normalized_name] = code
            
            # Build keyword index
            keywords = self._extract_keywords(name)
            for keyword in keywords:
                self.keyword_to_codes[keyword].append(code)
            
            # Check for known acronyms (manual mappings - take precedence)
            for acronym, expansion in self.ACRONYM_MAP.items():
                if expansion.lower() in name.lower():
                    self.acronym_to_code[acronym.upper()] = code
            
            # Auto-generate acronym from course name
            auto_acronym = self._generate_acronym(name)
            if auto_acronym and len(auto_acronym) >= 2:
                # Only add if not already mapped to avoid conflicts
                if auto_acronym not in self.acronym_to_code:
                    self.acronym_to_code[auto_acronym] = code
                # If conflict exists, manual ACRONYM_MAP takes precedence
            
            count += 1
        
        print(f"✓ Loaded {count} course mappings")
        print(f"✓ Indexed {len(self.acronym_to_code)} acronyms (manual + auto-generated)")
    
    def resolve_code(self, query: str) -> Tuple[Optional[str], Optional[str], List[str]]:
        """
        Resolve course code from query.
        
        Returns:
            (course_code, course_name, ambiguities)
            
        Resolution priority:
        1. Explicit code pattern (CS3301)
        2. Exact name match
        3. Acronym match
        4. Normalized name match
        5. Keyword fuzzy match (ONLY if substantive course content words present)
        6. Ambiguity detection
        """
        query_upper = query.upper()
        query_lower = query.lower()
        
        # 1. Explicit code pattern
        code_match = re.search(r'\b([A-Z]{2,4}\s*\d{3,5})\b', query, re.IGNORECASE)
        if code_match:
            code = code_match.group(1).replace(' ', '').upper()
            if code in self.code_to_name:
                return code, self.code_to_name[code], []
            else:
                # Code pattern found but not in database
                return None, None, [f"Course code {code} not found in database"]
        
        # 2. Exact name match (case insensitive)
        for name, code in self.name_to_code.items():
            if name.lower() == query_lower:
                return code, name, []
        
        # 3. Acronym match
        query_words = query_upper.split()
        for word in query_words:
            if word in self.acronym_to_code:
                code = self.acronym_to_code[word]
                return code, self.code_to_name[code], []
        
        # 4. Normalized name match
        normalized_query = self._normalize_name(query)
        if normalized_query in self.normalized_to_code:
            code = self.normalized_to_code[normalized_query]
            return code, self.code_to_name[code], []
        
        # 5. Keyword fuzzy match - ONLY if query contains substantive course words
        query_keywords = self._extract_keywords(query)
        
        # Filter out structural keywords before fuzzy matching
        substantive_keywords = [
            kw for kw in query_keywords 
            if kw not in self.STRUCTURAL_KEYWORDS
        ]
        
        # Only proceed with fuzzy match if we have substantive course-related keywords
        if substantive_keywords:
            candidates = self._score_candidates(substantive_keywords)
            
            if not candidates:
                return None, None, []
            
            # FIX 2: Return ambiguities if multiple candidates with same score
            # OR if top score is weak suggesting uncertain match
            top_score = candidates[0][1]
            
            # Get all candidates with top score
            tied = [c for c, s in candidates if s == top_score]
            
            # If multiple courses have same score, it's ambiguous
            if len(tied) > 1:
                ambiguities = [
                    f"{self.code_to_name[c]} ({c})" for c in tied
                ]
                return None, None, ambiguities
            
            # If we have multiple candidates total and top score is weak, also flag as ambiguous
            if len(candidates) > 1 and top_score <= 3:
                # Weak match with alternatives - ask for clarification
                top_candidates = [c for c, s in candidates[:min(3, len(candidates))]]
                ambiguities = [
                    f"{self.code_to_name[c]} ({c})" for c in top_candidates
                ]
                return None, None, ambiguities
            
            # Single clear winner with strong score
            best_code = candidates[0][0]
            return best_code, self.code_to_name[best_code], []
        
        # No course identified
        return None, None, []
    
    def get_name_from_code(self, code: str) -> Optional[str]:
        """Direct code → name lookup."""
        if not code:
            return None
        return self.code_to_name.get(code.upper())
    
    def get_credits_from_code(self, code: str) -> Optional[str]:
        """Direct code → credits lookup."""
        if not code:
            return None
        code_upper = code.upper()
        credits = self.code_to_credits.get(code_upper)
        # Defensive: return None if credits is "0" or empty
        if not credits or credits == "0":
            return None
        return credits
    
    def parse_code_structure(self, code: str) -> Dict[str, Optional[str]]:
        """
        Parse course code structure.
        
        Format: XXYZZZ
        XX = Department (CS, MA, GE, etc.)
        Y = Year digit (3 = 2nd year, 4 = 3rd year, etc.)
        ZZZ = Course number
        
        Examples:
        - CS3301 → Dept: CS, Year: 2, Semester: Odd
        - MA3251 → Dept: MA, Year: 2, Semester: Even
        """
        code = code.upper().strip()
        
        match = re.match(r'^([A-Z]{2,4})(\d)(\d{2,3})$', code)
        if not match:
            return {'department': None, 'year': None, 'semester': None}
        
        dept = match.group(1)
        year_digit = int(match.group(2))
        course_num = match.group(3)
        
        # Year mapping (3→2nd year, 4→3rd year, etc.)
        year = year_digit - 1 if year_digit >= 3 else None
        
        # Semester heuristic (crude - actual rules vary)
        try:
            num = int(course_num)
            semester = 'odd' if num % 2 == 1 else 'even'
        except:
            semester = None
        
        return {
            'department': dept,
            'year': year,
            'semester': semester,
            'course_number': course_num
        }
    
    def _normalize_name(self, name: str) -> str:
        """Aggressive name normalization."""
        # Lowercase
        normalized = name.lower()
        
        # Remove punctuation
        normalized = re.sub(r'[^\w\s]', ' ', normalized)
        
        # Apply word normalizations
        words = normalized.split()
        normalized_words = []
        for word in words:
            normalized_words.append(
                self.WORD_NORMALIZATIONS.get(word, word)
            )
        
        # Remove common filler words
        filler = {'the', 'and', 'of', 'in', 'to', 'for', 'with', 'a', 'an'}
        normalized_words = [w for w in normalized_words if w not in filler]
        
        # Join and remove extra whitespace
        normalized = ' '.join(normalized_words)
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        
        return normalized
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract significant keywords (4+ chars)."""
        normalized = self._normalize_name(text)
        words = normalized.split()
        keywords = [w for w in words if len(w) >= 4]
        return keywords
    
    def _score_candidates(self, query_keywords: List[str]) -> List[Tuple[str, int]]:
        """
        Score candidate courses based on keyword overlap.
        
        Returns:
            List of (code, score) tuples sorted by score descending
        """
        candidates = defaultdict(int)
        
        for keyword in query_keywords:
            # Exact keyword match
            if keyword in self.keyword_to_codes:
                for code in self.keyword_to_codes[keyword]:
                    candidates[code] += 2  # Bonus for exact match
            
            # Partial keyword match (substring)
            for indexed_keyword, codes in self.keyword_to_codes.items():
                if keyword in indexed_keyword or indexed_keyword in keyword:
                    for code in codes:
                        candidates[code] += 1
        
        # Sort by score descending
        sorted_candidates = sorted(
            candidates.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_candidates
    
    def add_alias(self, code: str, alias: str):
        """Add manual alias for a course code."""
        code = code.upper()
        if code in self.code_to_name:
            self.aliases[code].append(alias)
            # Add to normalized index
            normalized = self._normalize_name(alias)
            self.normalized_to_code[normalized] = code