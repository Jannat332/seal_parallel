"""
Hallucination detection module for the Medical Chatbot System.

This module provides hallucination detection functionality by:
- Extracting claims from model responses
- Verifying claims against the knowledge graph
- Verifying claims against retrieved RAG documents
- Calculating hallucination rate (percentage of unsupported claims)

Author: Medical Chatbot System
Version: 1.0.0
"""

from typing import List, Dict, Any, Tuple
import re
import kg
import rag


class HallucinationDetector:
    """
    Detects hallucinations in model responses.
    
    This class analyzes model responses to identify potentially
    hallucinated (unsupported) claims by verifying them against
    the knowledge graph and RAG documents.
    
    Attributes:
        kg_instance: KnowledgeGraph instance for verification
        rag_instance: RAGSystem instance for verification
        
    Example:
        >>> detector = HallucinationDetector()
        >>> result = detector.detect("Flu causes fever and cough")
        >>> print(result["hallucination_rate"])  # Output: 0.0
    """
    
    def __init__(self):
        """Initialize the HallucinationDetector with KG and RAG instances."""
        self.kg_instance = kg.get_kg()
        self.rag_instance = rag.get_rag()
    
    def extract_claims(self, response: str) -> List[Dict[str, Any]]:
        """
        Extract claims from a response.
        
        Parses a model response into individual claims by splitting
        on sentence boundaries and extracting disease/symptom entities.
        
        Args:
            response: The model response text to analyze
            
        Returns:
            List of claim dictionaries, each containing:
                - text: The claim text
                - supported: Whether the claim is supported (None initially)
                - source: The source of verification (None initially)
                - entities: Extracted disease and symptom entities
                
        Example:
            >>> detector = HallucinationDetector()
            >>> claims = detector.extract_claims("Flu causes fever. Cold causes cough.")
            >>> len(claims)  # Output: 2
        """
        claims = []
        
        # Split response into sentences
        sentences = re.split(r'[.!?]+', response)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        for sentence in sentences:
            # Skip very short sentences
            if len(sentence) < 10:
                continue
            
            # Extract potential claims (disease-symptom mentions)
            claim = {
                "text": sentence,
                "supported": None,
                "source": None,
                "entities": self._extract_entities(sentence)
            }
            claims.append(claim)
        
        # If no claims extracted, treat whole response as one claim
        if not claims:
            claims.append({
                "text": response,
                "supported": None,
                "source": None,
                "entities": self._extract_entities(response)
            })
        
        return claims
    
    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract disease and symptom entities from text.
        
        Searches the text for known disease and symptom names
        from the knowledge graph.
        
        Args:
            text: The text to search for entities
            
        Returns:
            Dictionary with:
                - diseases: List of found disease names
                - symptoms: List of found symptom names
                
        Example:
            >>> detector = HallucinationDetector()
            >>> entities = detector._extract_entities("I have flu with fever")
            >>> print(entities["diseases"])  # Output: ['flu']
        """
        text_lower = text.lower()
        
        # Known diseases
        diseases = ["flu", "cold", "migraine", "asthma", "diabetes", "hypertension", 
                   "allergy", "gastritis", "anemia", "arthritis", "depression", "anxiety"]
        
        # Known symptoms
        symptoms = ["fever", "cough", "fatigue", "body_ache", "sore_throat", "runny_nose",
                   "sneezing", "congestion", "headache", "nausea", "light_sensitivity",
                   "sound_sensitivity", "visual_disturbance", "shortness_of_breath", 
                   "wheezing", "chest_tightness", "frequent_urination", "thirst", 
                   "blurred_vision", "weight_loss", "dizziness", "chest_pain", "itchy_eyes",
                   "skin_rash", "hives", "stomach_pain", "heartburn", "bloating", 
                   "loss_of_appetite", "pallor", "weakness", "joint_pain", "stiffness",
                   "swelling", "reduced_mobility", "sadness", "sleep_changes", 
                   "loss_of_interest", "difficulty_concentrating", "worry", "restlessness",
                   "rapid_heartbeat", "sweating"]
        
        found_diseases = []
        found_symptoms = []
        
        for disease in diseases:
            if disease in text_lower:
                found_diseases.append(disease)
        
        for symptom in symptoms:
            if symptom.replace("_", " ") in text_lower or symptom in text_lower:
                found_symptoms.append(symptom)
        
        return {
            "diseases": found_diseases,
            "symptoms": found_symptoms
        }
    
    def verify_claims(self, claims: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Verify each claim against KG and RAG.
        
        Checks each claim against the knowledge graph first,
        then falls back to RAG verification if needed.
        
        Args:
            claims: List of claims to verify
            
        Returns:
            List of claims with verification results:
                - text: The claim text
                - supported: True if supported by KG or RAG
                - source: "KG", "RAG", or "None"
                - entities: Extracted entities
                
        Example:
            >>> detector = HallucinationDetector()
            >>> claims = [{"text": "flu causes fever", "entities": {...}}]
            >>> verified = detector.verify_claims(claims)
            >>> print(verified[0]["supported"])  # Output: True
        """
        verified_claims = []
        
        for claim in claims:
            text = claim["text"]
            entities = claim["entities"]
            
            # Try KG verification first
            kg_supported, kg_source = self._verify_against_kg(entities)
            
            # Try RAG verification if KG doesn't support
            if not kg_supported:
                rag_supported, rag_source = self.rag_instance.verify_claim(text)
                supported = rag_supported
                source = rag_source if rag_supported else "None"
            else:
                supported = kg_supported
                source = kg_source
            
            verified_claim = {
                "text": text,
                "supported": supported,
                "source": source,
                "entities": entities
            }
            verified_claims.append(verified_claim)
        
        return verified_claims
    
    def _verify_against_kg(self, entities: Dict[str, List[str]]) -> Tuple[bool, str]:
        """
        Verify entities against the knowledge graph.
        
        Checks if the disease-symptom pairs in the entities
        are supported by the knowledge graph.
        
        Args:
            entities: Dictionary with diseases and symptoms lists
            
        Returns:
            Tuple of (is_supported, source):
                - is_supported: True if entities are in KG
                - source: "KG" if supported, "None" otherwise
        """
        diseases = entities.get("diseases", [])
        symptoms = entities.get("symptoms", [])
        
        if not diseases or not symptoms:
            return False, "None"
        
        # Check each disease-symptom pair against KG
        for disease in diseases:
            disease_info = self.kg_instance.get_disease_info(disease)
            kg_symptoms = set(disease_info.get("symptoms", []))
            
            for symptom in symptoms:
                symptom_normalized = symptom.lower().replace(" ", "_")
                if symptom_normalized in kg_symptoms:
                    return True, "KG"
        
        return False, "None"
    
    def calculate_hallucination_rate(self, claims: List[Dict[str, Any]]) -> float:
        """
        Calculate the hallucination rate.
        
        Args:
            claims: List of verified claims
            
        Returns:
            Hallucination rate (0.0 to 1.0)
        """
        if not claims:
            return 0.0
        
        unsupported_count = sum(1 for claim in claims if not claim.get("supported", False))
        return unsupported_count / len(claims)
    
    def detect(self, response: str) -> Dict[str, Any]:
        """
        Full hallucination detection pipeline.
        
        Args:
            response: The model response to analyze
            
        Returns:
            Dictionary with claims and hallucination rate
        """
        # Extract claims
        claims = self.extract_claims(response)
        
        # Verify claims
        verified_claims = self.verify_claims(claims)
        
        # Calculate hallucination rate
        hallucination_rate = self.calculate_hallucination_rate(verified_claims)
        
        return {
            "claims": verified_claims,
            "hallucination_rate": hallucination_rate
        }


# Global detector instance
_detector_instance = None

def get_detector() -> HallucinationDetector:
    """Get the global hallucination detector instance."""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = HallucinationDetector()
    return _detector_instance


def detect_hallucinations(response: str) -> Dict[str, Any]:
    """Detect hallucinations in a response."""
    detector = get_detector()
    return detector.detect(response)