"""
Intent Parser - Multi-Intent Detection
=======================================
Parses queries into one or more intents with strict routing rules.

CRITICAL:
- Unit queries ALWAYS route to UNIT_TOPICS
- Can detect multiple intents in single query
- Returns ambiguities for clarification
- Detects "list N topics" patterns and guides users

Version: 1.4 (Better topic list detection and user guidance)
"""

import re
from typing import List, Optional, Tuple
from models import QueryIntent, ParsedQuery


class IntentParser:
    """
    Parse queries into intents with strict rules.
    
    DESIGN:
    - Detects ALL matching intents (may be multiple)
    - Unit number detection FORCES UNIT_TOPICS intent
    - Returns ambiguities when unclear
    - Provides helpful guidance for malformed queries
    """
    
    # Valid unit range
    VALID_UNITS = {'I', 'II', 'III', 'IV', 'V'}
    
    def __init__(self):
        # Intent detection patterns (ordered by priority)
        self.intent_patterns = {
            # Structured intents (MUST match before semantic)
            QueryIntent.COURSE_NAME: [
                r'(?:what is|course name|name of)\s+(?:the\s+)?course',
                r'course\s+(?:name|title)',
                r'name.*course',
            ],
            QueryIntent.CREDITS: [
                r'(?:how many|what are the|how much)\s+credits?',
                r'credits?\s+(?:for|of)',
                r'L\s*T\s*P\s*C',
                r'credit\s+hours?',
                r'\bcredits?\b',
            ],
            QueryIntent.FULL_SYLLABUS: [
                r'full\s+syllabus',
                r'complete\s+syllabus',
                r'entire\s+syllabus',
                r'whole\s+syllabus',
            ],
            QueryIntent.UNIT_LIST: [
                r'(?:list|show|what are)\s+(?:all\s+)?units',
                r'unit\s+(?:names|titles)',
                r'how many units',
                r'units\s+(?:in|for)',
            ],
            QueryIntent.COURSE_OBJECTIVES: [
                r'(?:course\s+)?objectives?',
                r'learning\s+objectives?',
                r'what\s+(?:are\s+)?(?:the\s+)?objectives?',
            ],
            QueryIntent.COURSE_OUTCOMES: [
                r'(?:course\s+)?outcomes?',
                r'learning\s+outcomes?',
                r'what\s+(?:are\s+)?(?:the\s+)?outcomes?',
                r'CO\d+',
            ],
            # Enhanced TEXTBOOKS patterns - catch all variations including slang
            QueryIntent.TEXTBOOKS: [
                r'textbooks?',
                r'text\s+books?',
                r'required\s+books?',
                r'prescribed\s+books?',
                r'\bbooks?\b',
                r'\btexts?\b',
                r'course\s+books?',
                r'study\s+(?:books?|materials?)',
            ],
            # Enhanced REFERENCES patterns - catch all variations including slang
            QueryIntent.REFERENCES: [
                r'references?',
                r'reference\s+books?',
                r'additional\s+reading',
                r'reference\s+materials?',
                r'\brefs?\b',  # catches "refs" slang
                r'refer\s+books?',
                r'recommended\s+(?:books?|reading)',
            ],
            QueryIntent.UNIT_TOPICS: [
                r'unit\s+[IVX0-9]+',
                r'(?:first|second|third|fourth|fifth)\s+unit',
                r'topics?\s+(?:in|of|for)\s+unit',
            ],
            QueryIntent.LAB_EXERCISES: [
                r'lab\s+(?:exercises?|experiments?)',
                r'practical\s+(?:exercises?|experiments?)',
                r'list\s+of\s+exercises?',
                r'lab\s+(?:work|programs?)',
            ],
            
            # Semantic intents (lower priority - only match if no structured intent)
            QueryIntent.EXPLANATION: [
                r'explain',
                r'what\s+(?:does|is).*mean',
                r'in\s+simple\s+terms',
                r'elaborate',
                r'describe',
                r'tell\s+me\s+about',
            ],
            QueryIntent.SUMMARY: [
                r'summarize',
                r'summary',
                r'brief',
                r'overview',
                r'in\s+short',
            ],
        }
    
    def parse(self, query: str, session_course: Optional[str] = None) -> ParsedQuery:
        """
        Parse query into intents and metadata.
        
        Args:
            query: Raw query text
            session_course: Active course from session (if any)
            
        Returns:
            ParsedQuery with all detected intents
        """
        query_lower = query.lower()
        
        # Extract course codes from query
        course_codes = self._extract_course_codes(query)
        
        # Check for malformed "list N topics" pattern before unit extraction
        malformed_topic_query = self._detect_malformed_topic_query(query_lower)
        if malformed_topic_query:
            return ParsedQuery(
                raw_query=query,
                intents=[QueryIntent.UNIT_TOPICS],
                course_codes=course_codes,
                unit_number=None,
                is_lab_query=False,
                ambiguities=[malformed_topic_query]
            )
        
        # Extract unit number with validation
        unit_number, is_invalid_unit = self._extract_unit(query_lower)
        
        # Invalid unit number - return early with fast refusal
        if is_invalid_unit:
            return ParsedQuery(
                raw_query=query,
                intents=[QueryIntent.UNIT_TOPICS],
                course_codes=course_codes,
                unit_number=unit_number,  # Contains the invalid unit for error message
                is_lab_query=False,
                ambiguities=[f"Unit {unit_number} does not exist. Valid units are: I, II, III, IV, V"]
            )
        
        # Unit queries require locked course
        if unit_number is not None:
            if not course_codes and not session_course:
                return ParsedQuery(
                    raw_query=query,
                    intents=[QueryIntent.UNIT_TOPICS],
                    course_codes=[],
                    unit_number=unit_number,
                    is_lab_query=False,
                    ambiguities=["Please specify the course code for this unit query"]
                )
            
            return ParsedQuery(
                raw_query=query,
                intents=[QueryIntent.UNIT_TOPICS],
                course_codes=course_codes,
                unit_number=unit_number,
                is_lab_query=self._is_lab_query(query_lower),
                ambiguities=[]
            )
        
        # Detect all matching intents
        detected_intents = self._detect_intents(query_lower)
        
        # Structured intents COMPLETELY dominate
        has_structured = any(QueryIntent.is_structured(i) for i in detected_intents)
        if has_structured:
            # Keep ONLY structured intents - discard all semantic
            detected_intents = [i for i in detected_intents if QueryIntent.is_structured(i)]
        
        # Default to GENERAL if no intent detected (last resort only)
        if not detected_intents:
            detected_intents = [QueryIntent.GENERAL]
        
        # Check for ambiguities
        ambiguities = []
        if not course_codes and not session_course:
            if any(QueryIntent.is_structured(i) for i in detected_intents):
                ambiguities.append("Please specify the course code")
        
        return ParsedQuery(
            raw_query=query,
            intents=detected_intents,
            course_codes=course_codes,
            unit_number=unit_number,
            is_lab_query=self._is_lab_query(query_lower),
            ambiguities=ambiguities
        )
    
    def _detect_malformed_topic_query(self, query_lower: str) -> Optional[str]:
        """
        Detect queries like "list 99 topics" or "show 3 topics" that are missing "unit".
        
        Returns guidance message if detected, None otherwise.
        """
        # Pattern: "list/show N topics" where N is a number
        pattern = r'(?:list|show|get|what\s+are)\s+(\d+)\s+topics?'
        match = re.search(pattern, query_lower)
        
        if match:
            number = int(match.group(1))
            
            # If it's clearly a unit number attempt (1-99 range)
            if 1 <= number <= 99:
                if 1 <= number <= 5:
                    roman = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V"}[number]
                    return f"Did you mean 'list unit {roman} topics'? Please specify the unit number."
                else:
                    return f"Did you mean to list topics from a specific unit? Valid units are: I, II, III, IV, V. Please use format: 'list unit I topics'"
        
        return None
    
    def _extract_course_codes(self, query: str) -> List[str]:
        """Extract all course codes from query."""
        codes = []
        
        # Pattern: XX3301, CS 3301, etc.
        matches = re.finditer(
            r'\b([A-Z]{2,4})\s*(\d{3,5})\b',
            query,
            re.IGNORECASE
        )
        
        for match in matches:
            code = f"{match.group(1)}{match.group(2)}".upper()
            codes.append(code)
        
        return codes
    
    def _extract_unit(self, query_lower: str) -> Tuple[Optional[str], bool]:
        """
        Extract unit number with validation.
        
        Returns:
            (unit_number, is_invalid)
            - unit_number: Roman numeral string or None
            - is_invalid: True if unit pattern detected but out of range
        
        CRITICAL: This detection routes to UNIT_TOPICS intent.
        Invalid units are detected early to prevent semantic lane routing.
        """
        # Roman numerals (detect ANY roman pattern)
        roman_match = re.search(r'\bunit\s+([IVX]+)\b', query_lower)
        if roman_match:
            roman = roman_match.group(1).upper()
            # Check if valid unit
            if roman in self.VALID_UNITS:
                return roman, False
            else:
                # Invalid roman numeral - return for fast refusal
                return roman, True
        
        # Arabic numerals (detect ANY number)
        arabic_match = re.search(r'\bunit\s+(\d+)\b', query_lower)
        if arabic_match:
            num = int(arabic_match.group(1))
            mapping = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V"}
            
            # Check if valid unit
            if num in mapping:
                return mapping[num], False
            else:
                # Invalid unit number - return for fast refusal
                return str(num), True
        
        # Word forms
        word_mapping = {
            'first unit': 'I',
            'second unit': 'II',
            'third unit': 'III',
            'fourth unit': 'IV',
            'fifth unit': 'V',
        }
        
        for phrase, roman in word_mapping.items():
            if phrase in query_lower:
                return roman, False
        
        return None, False
    
    def _detect_intents(self, query_lower: str) -> List[QueryIntent]:
        """Detect all matching intents from patterns."""
        detected = []
        
        for intent, patterns in self.intent_patterns.items():
            if any(re.search(pattern, query_lower) for pattern in patterns):
                detected.append(intent)
        
        return detected
    
    def _is_lab_query(self, query_lower: str) -> bool:
        """Check if query is lab-related."""
        lab_keywords = ['lab', 'laboratory', 'practical', 'experiment']
        return any(keyword in query_lower for keyword in lab_keywords)