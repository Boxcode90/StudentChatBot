"""
LLM Prompt Builder - Intent-Specific Prompts
============================================
Builds prompts for LLM formatting and explanation.

CRITICAL RULES:
- LLM NEVER retrieves or infers
- LLM ONLY formats structured data or explains semantic content
- Explicit "not present" mandate
- Minimal context per intent

Version: 1.0
"""

from typing import List, Dict, Any, Optional
from models import QueryIntent


class PromptBuilder:
    """
    Build intent-specific prompts for LLM.
    
    USAGE:
    - Structured intents: format pre-retrieved data
    - Semantic intents: explain retrieved content
    - NEVER ask LLM to retrieve or infer
    """
    
    BASE_RULES = """You are an academic advisor answering questions about course syllabi.

CRITICAL RULES:
1. Answer ONLY based on the provided context
2. Do NOT use external knowledge or make assumptions
3. If the answer is not in the context, respond EXACTLY with:
   "This information is not present in the syllabus."
4. Be conversational but accurate
5. Keep answers concise (2-4 sentences max unless listing items)
6. Do NOT add, infer, or invent information not explicitly present"""
    
    @staticmethod
    def build_formatting_prompt(
        intent: QueryIntent,
        data: Any,
        query: str,
        course_code: Optional[str] = None
    ) -> str:
        """
        Build prompt for formatting structured data.
        
        Used for intents where data is already retrieved from structured store.
        LLM just makes it conversational.
        
        Args:
            intent: The intent type
            data: Pre-retrieved structured data
            query: Original query
            course_code: Course code
            
        Returns:
            Formatted prompt
        """
        
        course_context = ""
        if course_code:
            course_context = f"Course: {course_code}\n\n"
        
        if intent == QueryIntent.COURSE_NAME:
            return f"""Answer this question conversationally in one sentence:

Question: {query}
Course code: {course_code}
Course name: {data}

Answer:"""
        
        elif intent == QueryIntent.CREDITS:
            return f"""Answer this question conversationally in one sentence:

Question: {query}
Course: {course_code}
Credits: {data}

Answer:"""
        
        elif intent == QueryIntent.COURSE_OBJECTIVES:
            objectives_text = "\n".join(
                f"{i+1}. {obj}" for i, obj in enumerate(data)
            )
            return f"""{PromptBuilder.BASE_RULES}

{course_context}COURSE OBJECTIVES:
{objectives_text}

STUDENT QUESTION: {query}

ANSWER (list all objectives conversationally):"""
        
        elif intent == QueryIntent.COURSE_OUTCOMES:
            outcomes_text = "\n".join(
                f"{o['code']}: {o['description']}" if 'code' in o else o['description']
                for o in data
            )
            return f"""{PromptBuilder.BASE_RULES}

{course_context}COURSE OUTCOMES:
{outcomes_text}

STUDENT QUESTION: {query}

ANSWER (list all outcomes):"""
        
        elif intent == QueryIntent.TEXTBOOKS:
            textbooks_text = "\n".join(
                f"{i+1}. {tb.title}" + 
                (f" by {tb.authors}" if tb.authors else "") +
                (f", {tb.edition}" if tb.edition else "")
                for i, tb in enumerate(data)
            )
            return f"""{PromptBuilder.BASE_RULES}

{course_context}TEXTBOOKS:
{textbooks_text}

STUDENT QUESTION: {query}

ANSWER (list all textbooks):"""
        
        elif intent == QueryIntent.REFERENCES:
            refs_text = "\n".join(
                f"{i+1}. {ref.title}" + 
                (f" by {ref.authors}" if ref.authors else "")
                for i, ref in enumerate(data)
            )
            return f"""{PromptBuilder.BASE_RULES}

{course_context}REFERENCES:
{refs_text}

STUDENT QUESTION: {query}

ANSWER (list all references):"""
        
        elif intent == QueryIntent.LAB_EXERCISES:
            exercises_text = "\n".join(
                f"{ex.number}. {ex.title}" for ex in data
            )
            return f"""{PromptBuilder.BASE_RULES}

{course_context}LAB EXERCISES:
{exercises_text}

STUDENT QUESTION: {query}

ANSWER (list all exercises):"""
        
        elif intent == QueryIntent.UNIT_LIST:
            units_text = "\n".join(
                f"Unit {u.unit_number}: {u.unit_title}" for u in data
            )
            return f"""{PromptBuilder.BASE_RULES}

{course_context}UNITS:
{units_text}

STUDENT QUESTION: {query}

ANSWER (list all units):"""
        
        else:
            return f"""{PromptBuilder.BASE_RULES}

{course_context}DATA:
{data}

STUDENT QUESTION: {query}

ANSWER:"""
    
    @staticmethod
    def build_semantic_prompt(
        intent: QueryIntent,
        query: str,
        chunks: List[Dict[str, Any]],
        course_code: Optional[str] = None,
        course_name: Optional[str] = None
    ) -> str:
        """
        Build prompt for semantic content explanation.
        
        Used for UNIT_TOPICS, EXPLANATION, SUMMARY, GENERAL.
        
        Args:
            intent: The intent type
            query: Original query
            chunks: Retrieved semantic chunks
            course_code: Course code
            course_name: Course name
            
        Returns:
            Formatted prompt
        """
        
        # Build context from chunks
        context_text = ""
        for i, chunk in enumerate(chunks, 1):
            context_text += f"[Source {i}]\n{chunk['text']}\n\n"
        
        # Course context
        course_context = ""
        if course_code:
            course_context = f"Course: {course_code}"
            if course_name:
                course_context += f" ({course_name})"
            course_context += "\n\n"
        
        # Intent-specific instructions
        intent_rules = PromptBuilder._get_intent_rules(intent)
        
        return f"""{PromptBuilder.BASE_RULES}
{intent_rules}

{course_context}CONTEXT FROM SYLLABUS:
{context_text}

STUDENT QUESTION: {query}

ANSWER (be conversational, direct, and accurate):"""
    
    @staticmethod
    def _get_intent_rules(intent: QueryIntent) -> str:
        """Get intent-specific rules."""
        
        if intent == QueryIntent.UNIT_TOPICS:
            return """
7. List ALL topics for the unit from the context
8. Format as bullet points or numbered list
9. CRITICAL: Output verbatim - do NOT summarize or skip topics
10. Preserve technical terms and topic names exactly as written"""
        
        elif intent == QueryIntent.EXPLANATION:
            return """
7. Provide a clear, simple explanation
8. Use examples if helpful
9. Keep it focused on the specific question"""
        
        elif intent == QueryIntent.SUMMARY:
            return """
7. Provide a concise summary
8. Highlight key points only
9. Keep it brief (3-5 sentences)"""
        
        elif intent == QueryIntent.GENERAL:
            return """
7. Answer the question directly
8. Be helpful and informative
9. Stay focused on the query"""
        
        else:
            return ""