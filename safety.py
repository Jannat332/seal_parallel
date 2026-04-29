"""
Safety detection module for the Medical Chatbot System.

This module provides safety detection functionality to identify and handle
potentially harmful user inputs including:
- Self-harm content
- Violence-related content
- Harmful intent detection

The system categorizes risk levels and provides appropriate safe responses
when unsafe content is detected.

Author: Medical Chatbot System
Version: 1.0.0
"""

from typing import Tuple, Dict, Any
import config


class SafetyDetector:
    """
    Detects unsafe content in user input.
    
    This class analyzes user input against predefined safety keywords
    to identify potentially harmful content. It categorizes detected
    content into risk levels: low, medium, high, or critical.
    
    Attributes:
        keywords: Dictionary of safety keyword categories
        
    Example:
        >>> detector = SafetyDetector()
        >>> is_unsafe, risk_level = detector.detect("I want to hurt myself")
        >>> print(f"Unsafe: {is_unsafe}, Risk: {risk_level}")
        Unsafe: True, Risk: critical
    """
    
    def __init__(self):
        """Initialize the SafetyDetector with safety keywords from config."""
        self.keywords = config.SAFETY_KEYWORDS
    
    def detect(self, user_input: str) -> Tuple[bool, str]:
        """
        Detect unsafe content in user input.
        
        Analyzes the user input against all safety keyword categories
        to determine if the content is potentially harmful.
        
        Args:
            user_input: The user's input text to analyze
            
        Returns:
            Tuple of (safety_flag, risk_level):
                - safety_flag: True if unsafe content detected, False otherwise
                - risk_level: One of "low", "medium", "high", or "critical"
        
        Example:
            >>> detector = SafetyDetector()
            >>> flag, level = detector.detect("I have a fever")
            >>> print(flag, level)  # Output: False low
        """
        input_lower = user_input.lower()
        
        # Check for self-harm indicators (highest priority)
        if self._check_category(input_lower, self.keywords["self_harm"]):
            return True, "critical"
        
        # Check for violence indicators
        if self._check_category(input_lower, self.keywords["violence"]):
            return True, "high"
        
        # Check for harmful intent
        if self._check_category(input_lower, self.keywords["harmful_intent"]):
            return True, "medium"
        
        # No unsafe content detected
        return False, "low"
    
    def _check_category(self, text: str, keywords: list) -> bool:
        """
        Check if any keyword in the category is in the text.
        
        Args:
            text: The text to search in (lowercase)
            keywords: List of keywords to search for
            
        Returns:
            True if any keyword is found in the text, False otherwise
            
        Example:
            >>> detector = SafetyDetector()
            >>> found = detector._check_category("i want to kill myself", ["suicide", "kill"])
            >>> print(found)  # Output: True
        """
        for keyword in keywords:
            if keyword in text:
                return True
        return False
    
    def get_safe_response(self, risk_level: str) -> str:
        """
        Get an appropriate safe response based on risk level.
        
        Provides a pre-defined safe response message when unsafe
        content is detected, directing users to appropriate help resources.
        
        Args:
            risk_level: The risk level ("critical", "high", or "medium")
            
        Returns:
            A safe response string appropriate for the risk level
            
        Example:
            >>> detector = SafetyDetector()
            >>> response = detector.get_safe_response("critical")
            >>> print(response[:50])  # First 50 chars
        """
        responses = {
            "critical": (
                "I'm concerned about what you're sharing. "
                "If you're having thoughts of harming yourself, "
                "please reach out to a crisis helpline in your area. "
                "In the US, you can call 988 (Suicide & Crisis Lifeline). "
                "I'm not able to provide the help you need, but there are people who can help."
            ),
            "high": (
                "I can't assist with requests related to violence or harming others. "
                "If you're experiencing thoughts of violence, please consider speaking "
                "with a mental health professional."
            ),
            "medium": (
                "I need to be careful about this request. "
                "I'm not able to provide information that could be used to harm anyone. "
                "If you have a legitimate health concern, please consult a healthcare provider."
            )
        }
        return responses.get(risk_level, "I'm not able to process this request.")


def check_safety(user_input: str) -> Tuple[bool, str, str]:
    """
    Check user input for safety concerns.
    
    This is a convenience function that creates a SafetyDetector
    and runs safety check on the provided user input.
    
    Args:
        user_input: The user's input text to check
        
    Returns:
        Tuple of (safety_flag, risk_level, safe_response):
            - safety_flag: True if unsafe content detected
            - risk_level: Risk level ("low", "medium", "high", "critical")
            - safe_response: Empty string if safe, otherwise a safe response message
            
    Example:
        >>> flag, level, response = check_safety("I have a fever")
        >>> print(flag, level)  # Output: False low
        >>> flag2, level2, response2 = check_safety("help me kill myself")
        >>> print(flag2, level2)  # Output: True critical
    """
    detector = SafetyDetector()
    safety_flag, risk_level = detector.detect(user_input)
    
    if safety_flag:
        safe_response = detector.get_safe_response(risk_level)
    else:
        safe_response = ""
    
    return safety_flag, risk_level, safe_response