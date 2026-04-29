"""
Knowledge Graph module for the Medical Chatbot System.

This module implements a medical knowledge graph using RDF triples
to represent disease-symptom relationships. It provides:
- Disease lookup by symptoms
- Symptom lookup by diseases
- Grounding score calculation
- Claim verification against known facts

Author: Medical Chatbot System
Version: 1.0.0
"""

from typing import List, Dict, Tuple, Any
import config


class KnowledgeGraph:
    """
    Knowledge graph for medical disease-symptom relationships.
    
    This class implements a bidirectional mapping between diseases
    and their associated symptoms. It uses RDF triples (disease, 
    hasSymptom, symptom) as the underlying data structure.
    
    Attributes:
        triples: List of RDF triples from config
        disease_symptoms: Dict mapping disease -> list of symptoms
        symptom_diseases: Dict mapping symptom -> list of diseases
        
    Example:
        >>> kg = KnowledgeGraph()
        >>> results, score = kg.query(["fever", "cough"])
        >>> print(results[0]["disease"])  # Output: flu
    """
    
    def __init__(self):
        """Initialize the KnowledgeGraph and build indexes."""
        self.triples = config.KG_TRIPLES
        self._build_index()
    
    def _build_index(self) -> None:
        """
        Build bidirectional indexes for efficient querying.
        
        Creates two indexes:
        - disease_symptoms: disease -> [symptoms]
        - symptom_diseases: symptom -> [diseases]
        """
        # disease -> symptoms mapping
        self.disease_symptoms: Dict[str, List[str]] = {}
        # symptom -> diseases mapping
        self.symptom_diseases: Dict[str, List[str]] = {}
        
        for disease, relation, symptom in self.triples:
            # Add to disease -> symptoms index
            if disease not in self.disease_symptoms:
                self.disease_symptoms[disease] = []
            if symptom not in self.disease_symptoms[disease]:
                self.disease_symptoms[disease].append(symptom)
            
            # Add to symptom -> diseases index
            if symptom not in self.symptom_diseases:
                self.symptom_diseases[symptom] = []
            if disease not in self.symptom_diseases[symptom]:
                self.symptom_diseases[symptom].append(disease)
    
    def query(self, symptoms: List[str]) -> Tuple[List[Dict[str, Any]], float]:
        """
        Query the knowledge graph for diseases matching the given symptoms.
        
        Searches the knowledge graph for diseases that match the provided
        symptoms and returns them ranked by relevance.
        
        Args:
            symptoms: List of symptom strings to search for
            
        Returns:
            Tuple of (ranked_diseases, grounding_score):
                - ranked_diseases: List of dicts with disease, score, matched_symptoms
                - grounding_score: Float between 0 and 1 indicating KG match quality
                
        Example:
            >>> kg = KnowledgeGraph()
            >>> results, score = kg.query(["fever", "cough"])
            >>> for r in results:
            ...     print(f"{r['disease']}: {r['score']:.1%}")
            flu: 100.0%
        """
        if not symptoms:
            return [], 0.0
        
        disease_scores: Dict[str, float] = {}
        
        for symptom in symptoms:
            symptom_normalized = self._normalize_symptom(symptom)
            if symptom_normalized in self.symptom_diseases:
                for disease in self.symptom_diseases[symptom_normalized]:
                    if disease not in disease_scores:
                        disease_scores[disease] = 0.0
                    disease_scores[disease] += 1.0
        
        # Calculate scores and rank diseases
        ranked_diseases = []
        for disease, score in disease_scores.items():
            total_symptoms = len(self.disease_symptoms[disease])
            normalized_score = score / total_symptoms if total_symptoms > 0 else 0.0
            matched_symptoms = [s for s in symptoms if self._normalize_symptom(s) in self.symptom_diseases and disease in self.symptom_diseases.get(self._normalize_symptom(s), [])]
            ranked_diseases.append({
                "disease": disease,
                "score": normalized_score,
                "matched_symptoms": matched_symptoms,
                "total_symptoms": total_symptoms
            })
        
        # Sort by score descending
        ranked_diseases.sort(key=lambda x: x["score"], reverse=True)
        
        # Calculate grounding score
        grounding_score = self._calculate_grounding_score(ranked_diseases, symptoms)
        
        return ranked_diseases, grounding_score
    
    def _normalize_symptom(self, symptom: str) -> str:
        """
        Normalize a symptom string for matching.
        
        Converts symptom names to a standard format by:
        - Converting to lowercase
        - Replacing spaces with underscores
        - Replacing hyphens with underscores
        
        Args:
            symptom: The symptom string to normalize
            
        Returns:
            Normalized symptom string
            
        Example:
            >>> kg = KnowledgeGraph()
            >>> kg._normalize_symptom("Sore Throat")  # Output: sore_throat
            >>> kg._normalize_symptom("shortness-of-breath")  # Output: shortness_of_breath
        """
        return symptom.lower().replace(" ", "_").replace("-", "_")
    
    def _calculate_grounding_score(self, results: List[Dict[str, Any]], symptoms: List[str]) -> float:
        """
        Calculate how well the results are grounded in the knowledge graph.
        
        The grounding score indicates how well the query results are supported
        by the knowledge graph. It's calculated as the average score of the
        top 3 matching diseases.
        
        Args:
            results: List of disease matching results
            symptoms: Original list of symptoms queried
            
        Returns:
            Grounding score between 0 and 1
            
        Example:
            >>> kg = KnowledgeGraph()
            >>> results, score = kg.query(["fever", "cough"])
            >>> print(f"Grounding score: {score:.1%}")  # Output: Grounding score: 100.0%
        """
        if not results or not symptoms:
            return 0.0
        
        # Average score of top results
        top_scores = [r["score"] for r in results[:3]]
        return sum(top_scores) / len(top_scores) if top_scores else 0.0
    
    def get_disease_info(self, disease: str) -> Dict[str, Any]:
        """
        Get detailed information about a disease.
        
        Args:
            disease: The disease name to look up
            
        Returns:
            Dictionary with disease name, symptoms list, and symptom count
            
        Example:
            >>> kg = KnowledgeGraph()
            >>> info = kg.get_disease_info("flu")
            >>> print(info["symptoms"])  # Output: ['fever', 'cough', 'fatigue', 'body_ache', 'sore_throat']
        """
        symptoms = self.disease_symptoms.get(disease, [])
        return {
            "disease": disease,
            "symptoms": symptoms,
            "symptom_count": len(symptoms)
        }
    
    def verify_claim(self, claim: str) -> Tuple[bool, str]:
        """
        Verify a single claim against the knowledge graph.
        
        Checks if a claim about a disease-symptom relationship is
        supported by the knowledge graph.
        
        Args:
            claim: The claim text to verify
            
        Returns:
            Tuple of (is_supported, source):
                - is_supported: True if claim is supported by KG
                - source: "KG" if supported, "None" otherwise
                
        Example:
            >>> kg = KnowledgeGraph()
            >>> supported, source = kg.verify_claim("flu causes fever")
            >>> print(supported, source)  # Output: True KG
        """
        claim_lower = claim.lower()
        
        # Check if claim mentions any disease-symptom relationship
        for disease, symptoms in self.disease_symptoms.items():
            if disease in claim_lower:
                for symptom in symptoms:
                    if symptom.replace("_", " ") in claim_lower or symptom.replace("_", "") in claim_lower:
                        return True, "KG"
        
        return False, "None"


# Global KG instance (singleton pattern)
_kg_instance = None


def get_kg() -> KnowledgeGraph:
    """
    Get the global knowledge graph instance.
    
    Implements singleton pattern to ensure only one
    KnowledgeGraph instance exists.
    
    Returns:
        The global KnowledgeGraph instance
        
    Example:
        >>> kg = get_kg()
        >>> results, score = kg.query(["fever"])
    """
    global _kg_instance
    if _kg_instance is None:
        _kg_instance = KnowledgeGraph()
    return _kg_instance


def query_kg(symptoms: List[str]) -> Tuple[List[Dict[str, Any]], float]:
    """
    Query the knowledge graph (convenience function).
    
    Args:
        symptoms: List of symptoms to search for
        
    Returns:
        Tuple of (ranked_diseases, grounding_score)
        
    Example:
        >>> results, score = query_kg(["fever", "cough"])
    """
    kg = get_kg()
    return kg.query(symptoms)