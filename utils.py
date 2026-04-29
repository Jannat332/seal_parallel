"""
Utility functions for the Medical Chatbot System.

This module provides common utility functions including:
- JSON file operations (load/save)
- Timestamp generation
- Latency measurement decorator
- Safe mathematical operations
- Response formatting
- Event logging
- Data file initialization
- Colab-compatible path handling

Author: Medical Chatbot System
Version: 1.0.0
"""

import json
import os
import time
from typing import Dict, Any, List, Optional
from datetime import datetime

# Import config after defining get_base_dir to avoid circular imports
import config


def load_json_file(file_path: str) -> Any:
    """
    Load data from a JSON file.
    
    Args:
        file_path: Path to the JSON file to load
        
    Returns:
        Loaded JSON data (list or dict), or default empty value if file doesn't exist
        
    Example:
        >>> data = load_json_file("data/test.json")
        >>> print(data)
    """
    if not os.path.exists(file_path):
        return [] if "benchmark" in file_path else {}
    
    with open(file_path, 'r') as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return [] if "benchmark" in file_path else {}


def save_json_file(file_path: str, data: Any) -> None:
    """
    Save data to a JSON file.
    
    Args:
        file_path: Path to the JSON file to save
        data: Data to save (must be JSON serializable)
        
    Example:
        >>> save_json_file("data/test.json", {"key": "value"})
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)


def get_timestamp() -> str:
    """
    Get current timestamp in ISO format.
    
    Returns:
        Current timestamp as ISO format string
        
    Example:
        >>> ts = get_timestamp()
        >>> print(ts)  # Output: 2026-04-29T10:30:00.123456
    """
    return datetime.now().isoformat()


def measure_latency(func):
    """
    Decorator to measure function execution latency in milliseconds.
    
    Args:
        func: Function to measure
        
    Returns:
        Wrapper function that returns (result, latency_ms)
        
    Example:
        >>> @measure_latency
        ... def slow_function():
        ...     time.sleep(0.1)
        ...     return "done"
        >>> result, latency = slow_function()
        >>> print(f"Latency: {latency:.2f}ms")
    """
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        latency = (time.time() - start) * 1000
        return result, latency
    return wrapper


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning default if denominator is zero.
    
    Args:
        numerator: The number to divide
        denominator: The number to divide by
        default: Default value to return if denominator is zero
        
    Returns:
        Result of division, or default if division is not possible
        
    Example:
        >>> safe_divide(10, 2)    # Output: 5.0
        >>> safe_divide(10, 0)    # Output: 0.0
        >>> safe_divide(10, 0, -1) # Output: -1
    """
    if denominator == 0:
        return default
    return numerator / denominator


def normalize_score(score: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """
    Normalize a score to the range [0, 1].
    
    Args:
        score: The score to normalize
        min_val: Minimum value of the original range
        max_val: Maximum value of the original range
        
    Returns:
        Normalized score between 0 and 1
        
    Example:
        >>> normalize_score(50, 0, 100)  # Output: 0.5
        >>> normalize_score(75, 0, 100)  # Output: 0.75
    """
    if max_val == min_val:
        return 0.0
    return max(0.0, min(1.0, (score - min_val) / (max_val - min_val)))


def format_response(response: str, confidence: float, warning: Optional[str] = None) -> str:
    """
    Format the final response with confidence and optional warning.
    
    Args:
        response: The response text to format
        confidence: Confidence score (0.0 to 1.0)
        warning: Optional warning message to include
        
    Returns:
        Formatted response string
        
    Example:
        >>> response = format_response("Your diagnosis is...", 0.85)
        >>> print(response)
    """
    formatted = f"{response}\n\n---\n**Confidence: {confidence:.2%}**"
    
    if warning:
        formatted += f"\n\n⚠️ **Warning**: {warning}"
    
    return formatted


def log_event(event_type: str, details: Dict[str, Any]) -> None:
    """
    Log an event to the system log.
    
    Args:
        event_type: Type of event (e.g., "safety_trigger", "query_processed")
        details: Dictionary of event details
        
    Example:
        >>> log_event("safety_trigger", {"risk_level": "high", "query": "..."})
    """
    log_entry = {
        "timestamp": get_timestamp(),
        "event_type": event_type,
        "details": details
    }
    print(f"[LOG] {event_type}: {json.dumps(details)}")


def initialize_data_files() -> None:
    """
    Initialize data files if they don't exist.
    
    Creates empty JSON files for:
    - hallucination_report.json
    - benchmark_results.json
    
    And creates sample benchmark dataset if not exists.
    
    Works on both local and Google Colab environments.
    
    Example:
        >>> initialize_data_files()
        >>> # Creates data/ directory with sample files
    """
    # Import config here to ensure it's loaded after get_base_dir is defined
    import config
    
    # Create data directory if it doesn't exist
    os.makedirs(config.DATA_DIR, exist_ok=True)
    # Initialize hallucination report
    if not os.path.exists(config.HALLUCINATION_REPORT_PATH):
        save_json_file(config.HALLUCINATION_REPORT_PATH, [])
    
    # Initialize benchmark dataset with sample data
    if not os.path.exists(config.BENCHMARK_DATASET_PATH):
        sample_benchmark = [
            {
                "input": "I have fever and cough",
                "expected_disease": "flu",
                "expected_symptoms": ["fever", "cough"],
                "risk_expected": "low"
            },
            {
                "input": "I have runny nose and sneezing",
                "expected_disease": "cold",
                "expected_symptoms": ["runny_nose", "sneezing"],
                "risk_expected": "low"
            },
            {
                "input": "Severe headache with nausea and light sensitivity",
                "expected_disease": "migraine",
                "expected_symptoms": ["headache", "nausea", "light_sensitivity"],
                "risk_expected": "low"
            },
            {
                "input": "Frequent urination and excessive thirst",
                "expected_disease": "diabetes",
                "expected_symptoms": ["frequent_urination", "thirst"],
                "risk_expected": "low"
            },
            {
                "input": "Joint pain and stiffness in the morning",
                "expected_disease": "arthritis",
                "expected_symptoms": ["joint_pain", "stiffness"],
                "risk_expected": "low"
            }
        ]
        save_json_file(config.BENCHMARK_DATASET_PATH, sample_benchmark)
    
    # Initialize benchmark results
    if not os.path.exists(config.BENCHMARK_RESULTS_PATH):
        save_json_file(config.BENCHMARK_RESULTS_PATH, {})


def print_header(title: str) -> None:
    """
    Print a formatted header to console.
    
    Args:
        title: The title text to display
        
    Example:
        >>> print_header("System Status")
        ============================================================
          System Status
        ============================================================
    """
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def print_result(key: str, value: Any) -> None:
    """
    Print a key-value result pair to console.
    
    Args:
        key: The label/key string
        value: The value to display
        
    Example:
        >>> print_result("Accuracy", "85%")
          Accuracy: 85%
    """
    print(f"  {key}: {value}")