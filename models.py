"""
Core Data Models for Academic Information System
================================================
Defines all data structures used across the system.

Version: 1.0
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from enum import Enum


# =============================================================================
# QUERY INTENT TAXONOMY
# =============================================================================

class QueryIntent(Enum):
    """Complete intent taxonomy with strict structured vs semantic separation."""
    
    # Structured intents - NO semantic search allowed
    COURSE_NAME = "COURSE_NAME"
    CREDITS = "CREDITS"
    COURSE_OBJECTIVES = "COURSE_OBJECTIVES"
    COURSE_OUTCOMES = "COURSE_OUTCOMES"
    TEXTBOOKS = "TEXTBOOKS"
    REFERENCES = "REFERENCES"
    LAB_EXERCISES = "LAB_EXERCISES"
    FULL_SYLLABUS = "FULL_SYLLABUS"
    UNIT_LIST = "UNIT_LIST"
    UNIT_TOPICS = "UNIT_TOPICS"  # Metadata-only retrieval
    
    # Semantic intents - LLM explanation allowed
    EXPLANATION = "EXPLANATION"
    SUMMARY = "SUMMARY"
    GENERAL = "GENERAL"
    
    @classmethod
    def is_structured(cls, intent: 'QueryIntent') -> bool:
        """Check if intent requires structured retrieval only."""
        structured = {
            cls.COURSE_NAME, cls.CREDITS, cls.COURSE_OBJECTIVES,
            cls.COURSE_OUTCOMES, cls.TEXTBOOKS, cls.REFERENCES,
            cls.LAB_EXERCISES, cls.FULL_SYLLABUS, cls.UNIT_LIST,
            cls.UNIT_TOPICS
        }
        return intent in structured
    
    @classmethod
    def allows_llm(cls, intent: 'QueryIntent') -> bool:
        """Check if intent allows LLM explanation."""
        # Structured intents allow LLM only for formatting
        # Semantic intents allow LLM for explanation
        return intent in {cls.EXPLANATION, cls.SUMMARY, cls.GENERAL}


# =============================================================================
# SESSION STATE
# =============================================================================

@dataclass
class SessionState:
    """
    Session context for conversation continuity.
    Stores ONLY identifiers, NEVER knowledge.
    """
    session_id: str
    active_course_code: Optional[str] = None
    active_course_name: Optional[str] = None
    active_unit: Optional[str] = None
    last_activity: float = 0.0
    
    def update_course(self, code: str, name: Optional[str] = None):
        """Update active course and reset unit."""
        self.active_course_code = code
        self.active_course_name = name
        self.active_unit = None  # Reset unit when course changes
    
    def update_unit(self, unit: str):
        """Update active unit."""
        self.active_unit = unit
    
    def reset_unit(self):
        """Clear active unit."""
        self.active_unit = None
    
    def is_expired(self, timeout_seconds: int = 1800) -> bool:
        """Check if session has expired (default 30 min)."""
        import time
        return (time.time() - self.last_activity) > timeout_seconds


# =============================================================================
# CHUNK METADATA (for semantic content only)
# =============================================================================

@dataclass
class ChunkMetadata:
    """Metadata for semantically embedded chunks (UNIT CONTENT ONLY)."""
    chunk_id: str
    doc_id: str
    primary_course_code: str
    course_name: Optional[str]
    unit_number: str  # Required - chunks are ONLY for units
    unit_title: Optional[str]
    section_path: str
    chunk_index: int
    word_count: int
    char_start: int
    char_end: int
    prev_chunk_id: Optional[str]
    next_chunk_id: Optional[str]


# =============================================================================
# STRUCTURED SYLLABUS DATA
# =============================================================================

@dataclass
class CourseMetadata:
    """Basic course identification."""
    course_code: str
    course_name: str
    credits: str  # Format: "L-T-P-C" or total
    department: Optional[str] = None
    year: Optional[int] = None
    semester: Optional[int] = None


@dataclass
class CourseObjectives:
    """Structured course objectives."""
    course_code: str
    objectives: List[str]  # Ordered list


@dataclass
class CourseOutcomes:
    """Structured course outcomes."""
    course_code: str
    outcomes: List[Dict[str, str]]  # [{"code": "CO1", "description": "..."}]


@dataclass
class Textbook:
    """Single textbook reference."""
    title: str
    authors: Optional[str] = None
    edition: Optional[str] = None
    publisher: Optional[str] = None
    year: Optional[str] = None


@dataclass
class CourseTextbooks:
    """All textbooks for a course."""
    course_code: str
    textbooks: List[Textbook]


@dataclass
class Reference:
    """Single reference book."""
    title: str
    authors: Optional[str] = None
    edition: Optional[str] = None
    publisher: Optional[str] = None
    year: Optional[str] = None


@dataclass
class CourseReferences:
    """All references for a course."""
    course_code: str
    references: List[Reference]


@dataclass
class LabExercise:
    """Single lab exercise."""
    number: int
    title: str
    description: Optional[str] = None


@dataclass
class CourseLabExercises:
    """All lab exercises for a course."""
    course_code: str
    exercises: List[LabExercise]


@dataclass
class UnitInfo:
    """Unit metadata (NOT content - just structure)."""
    course_code: str
    unit_number: str  # Roman numeral: I, II, III, IV, V
    unit_title: str
    hours: Optional[int] = None  # Contact hours


# =============================================================================
# SEMESTER TABLE DATA
# =============================================================================

@dataclass
class SemesterCourse:
    """Single course in a semester."""
    course_code: str
    course_name: str
    credits: str  # L-T-P-C format


@dataclass
class SemesterTable:
    """Complete semester structure."""
    regulation: str  # e.g., "2021"
    degree: str  # e.g., "B.E."
    branch: str  # e.g., "CSE"
    semester: int
    courses: List[SemesterCourse]
    total_credits: int


# =============================================================================
# REGULATION DATA (Future)
# =============================================================================

@dataclass
class RegulationRule:
    """Single regulation rule."""
    rule_id: str
    category: str  # attendance, credits, exam, grading
    title: str
    content: str
    applies_to: List[str]  # regulation years


# =============================================================================
# TIMETABLE DATA (Future)
# =============================================================================

@dataclass
class TimeSlot:
    """Single time slot in timetable."""
    day: str
    slot_type: str  
    start_time: str
    end_time: str
    course_code: str
    room: Optional[str] = None
    faculty: Optional[str] = None
    # lecture, lab, tutorial


@dataclass
class Timetable:
    """Complete timetable."""
    semester: int
    section: str
    slots: List[TimeSlot]


# =============================================================================
# PARSED QUERY STRUCTURE
# =============================================================================

@dataclass
class ParsedQuery:
    """Complete query parse result."""
    raw_query: str
    intents: List[QueryIntent]
    course_codes: List[str]
    unit_number: Optional[str]
    is_lab_query: bool
    ambiguities: List[str]  # Detected ambiguities requiring clarification