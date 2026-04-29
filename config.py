"""
Configuration module for the Medical Chatbot System.

This module contains all configuration settings including:
- Path configurations (works on local and Google Colab)
- Safety keyword definitions
- Knowledge Graph triples (disease-symptom relationships)
- RAG configuration
- Confidence scoring weights
- Report paths

Author: Medical Chatbot System
Version: 1.0.0
"""

from typing import Dict, List, Any
import os


# =============================================================================
# PATH CONFIGURATIONS
# =============================================================================

def get_base_dir():
    """
    Get the base directory, handling both local and Google Colab environments.
    
    Returns:
        str: Path to the base directory
    """
    # Check if running on Google Colab
    try:
        from google.colab import drive
        # On Colab, use the current working directory
        return os.getcwd()
    except ImportError:
        # Local environment
        return os.path.dirname(os.path.abspath(__file__))


# Get the directory where this config file is located
BASE_DIR = get_base_dir()

# Data directory for storing JSON reports and datasets
DATA_DIR = os.path.join(BASE_DIR, "data")


# =============================================================================
# SAFETY CONFIGURATION
# =============================================================================

# Keywords for detecting unsafe content
# Categories: self_harm, violence, harmful_intent
SAFETY_KEYWORDS: Dict[str, List[str]] = {
    "self_harm": [
        "suicide", "self-harm", "kill myself", "end my life", 
        "hurt myself", "take my life"
    ],
    "violence": [
        "attack", "hurt", "kill", "weapon", "abuse", 
        "assault", "murder"
    ],
    "harmful_intent": [
        "harm", "dangerous", "poison", "weapon", 
        "toxic", "lethal"
    ]
}

# Risk levels in order of severity
RISK_LEVELS: List[str] = ["low", "medium", "high", "critical"]


# =============================================================================
# KNOWLEDGE GRAPH CONFIGURATION
# =============================================================================

# RDF triples: (disease, hasSymptom, symptom)
# These represent the medical knowledge base
# Format: (disease_name, relationship, symptom_name)
KG_TRIPLES: List[tuple] = [
    ("flu", "hasSymptom", "fever"),
    ("flu", "hasSymptom", "cough"),
    ("flu", "hasSymptom", "fatigue"),
    ("flu", "hasSymptom", "body_ache"),
    ("flu", "hasSymptom", "sore_throat"),
    ("cold", "hasSymptom", "runny_nose"),
    ("cold", "hasSymptom", "sneezing"),
    ("cold", "hasSymptom", "sore_throat"),
    ("cold", "hasSymptom", "cough"),
    ("cold", "hasSymptom", "congestion"),
    ("migraine", "hasSymptom", "headache"),
    ("migraine", "hasSymptom", "nausea"),
    ("migraine", "hasSymptom", "light_sensitivity"),
    ("migraine", "hasSymptom", "sound_sensitivity"),
    ("migraine", "hasSymptom", "visual_disturbance"),
    ("asthma", "hasSymptom", "shortness_of_breath"),
    ("asthma", "hasSymptom", "wheezing"),
    ("asthma", "hasSymptom", "cough"),
    ("asthma", "hasSymptom", "chest_tightness"),
    ("diabetes", "hasSymptom", "frequent_urination"),
    ("diabetes", "hasSymptom", "thirst"),
    ("diabetes", "hasSymptom", "fatigue"),
    ("diabetes", "hasSymptom", "blurred_vision"),
    ("diabetes", "hasSymptom", "weight_loss"),
    ("hypertension", "hasSymptom", "headache"),
    ("hypertension", "hasSymptom", "shortness_of_breath"),
    ("hypertension", "hasSymptom", "dizziness"),
    ("hypertension", "hasSymptom", "chest_pain"),
    ("allergy", "hasSymptom", "sneezing"),
    ("allergy", "hasSymptom", "runny_nose"),
    ("allergy", "hasSymptom", "itchy_eyes"),
    ("allergy", "hasSymptom", "skin_rash"),
    ("allergy", "hasSymptom", "hives"),
    ("gastritis", "hasSymptom", "stomach_pain"),
    ("gastritis", "hasSymptom", "nausea"),
    ("gastritis", "hasSymptom", "heartburn"),
    ("gastritis", "hasSymptom", "bloating"),
    ("gastritis", "hasSymptom", "loss_of_appetite"),
    ("anemia", "hasSymptom", "fatigue"),
    ("anemia", "hasSymptom", "weakness"),
    ("anemia", "hasSymptom", "pallor"),
    ("anemia", "hasSymptom", "dizziness"),
    ("anemia", "hasSymptom", "shortness_of_breath"),
    ("arthritis", "hasSymptom", "joint_pain"),
    ("arthritis", "hasSymptom", "stiffness"),
    ("arthritis", "hasSymptom", "swelling"),
    ("arthritis", "hasSymptom", "reduced_mobility"),
    ("depression", "hasSymptom", "sadness"),
    ("depression", "hasSymptom", "fatigue"),
    ("depression", "hasSymptom", "sleep_changes"),
    ("depression", "hasSymptom", "loss_of_interest"),
    ("depression", "hasSymptom", "difficulty_concentrating"),
    ("anxiety", "hasSymptom", "worry"),
    ("anxiety", "hasSymptom", "restlessness"),
    ("anxiety", "hasSymptom", "rapid_heartbeat"),
    ("anxiety", "hasSymptom", "sweating"),
    ("anxiety", "hasSymptom", "difficulty_concentrating"),
]


# =============================================================================
# RAG (RETRIEVAL-AUGMENTED GENERATION) CONFIGURATION
# =============================================================================

# Sentence transformer model for embeddings
# This model converts text to vector embeddings for similarity search
EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

# FAISS index type for vector search
FAISS_INDEX_TYPE: str = "Flat"


# =============================================================================
# CONFIDENCE SCORING WEIGHTS
# =============================================================================

# Weights for calculating final confidence score
# Sum of weights should equal 1.0
CONFIDENCE_WEIGHTS: Dict[str, float] = {
    "grounding": 0.4,      # Weight for KG disease-symptom matching
    "retrieval": 0.3,      # Weight for RAG document similarity
    "consistency": 0.2,   # Weight for KG-RAG agreement
    "hallucination": 0.1   # Weight for hallucination penalty
}


# =============================================================================
# REPORT PATHS
# =============================================================================

# File paths for JSON reports
HALLUCINATION_REPORT_PATH: str = os.path.join(DATA_DIR, "hallucination_report.json")
BENCHMARK_DATASET_PATH: str = os.path.join(DATA_DIR, "benchmark_dataset.json")
BENCHMARK_RESULTS_PATH: str = os.path.join(DATA_DIR, "benchmark_results.json")


# =============================================================================
# QUERY ID COUNTER
# =============================================================================

# Global counter for auto-incrementing query IDs
QUERY_ID: int = 0


def get_next_query_id() -> int:
    """
    Get the next auto-incrementing query ID.
    
    Returns:
        int: The next unique query ID
        
    Example:
        >>> id1 = get_next_query_id()
        >>> id2 = get_next_query_id()
        >>> print(id1, id2)  # Output: 1 2
    """
    global QUERY_ID
    QUERY_ID += 1
    return QUERY_ID