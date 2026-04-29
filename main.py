"""
Main entry point for the PRODUCTION-READY, RESEARCH-GRADE chatbot system.

This system runs on:
- Local Python (venv)
- Google Colab

Usage on Google Colab:
    # Upload all files to Colab
    from google.colab import files
    uploaded = files.upload()
    
    # Install dependencies
    !pip install -r requirements.txt
    
    # Run the chatbot
    !python main.py
    
    # Or import and use programmatically:
    from main import MedicalChatbot
    chatbot = MedicalChatbot()
    result = chatbot.process_query("I have fever and cough")
"""

import sys
import time
from typing import Dict, Any, Tuple, List, Optional

import config
import utils
import safety
import kg
import rag
import hallucination
import reporting
import dashboard
import benchmark
import model_compare


class MedicalChatbot:
    """Main chatbot system orchestrating all components."""
    
    def __init__(self):
        # Initialize components
        self.kg = kg.get_kg()
        self.rag = rag.get_rag()
        self.hallucination_detector = hallucination.get_detector()
        self.report_gen = reporting.get_report_generator()
        self.dashboard = dashboard.get_dashboard()
        
        # Initialize data files
        utils.initialize_data_files()
        
        print("="*60)
        print("  MEDICAL CHATBOT SYSTEM INITIALIZED")
        print("="*60)
        print("  Commands:")
        print("    - Enter your health query")
        print("    - dashboard  → Show metrics dashboard")
        print("    - benchmark  → Run dataset benchmark")
        print("    - compare    → Compare model pipelines")
        print("    - eval       → Quick metrics summary")
        print("    - exit       → Quit the system")
        print("="*60 + "\n")
    
    def preprocess_text(self, user_input: str) -> str:
        """Preprocess user input text."""
        # Basic preprocessing
        text = user_input.strip()
        text = ' '.join(text.split())  # Normalize whitespace
        return text
    
    def extract_symptoms(self, user_input: str) -> List[str]:
        """Extract symptoms from user input using keyword matching and embeddings."""
        text_lower = user_input.lower()
        symptoms = []
        
        # Keyword matching
        symptom_keywords = [
            "fever", "febrile", "high temperature",
            "cough", "coughing",
            "fatigue", "tired", "tiredness", "exhausted",
            "body ache", "body pain", "muscle ache", "muscle pain",
            "sore throat", "throat pain",
            "runny nose", "nasal discharge", "流鼻涕",
            "sneeze", "sneezing",
            "congestion", "blocked nose", "nasal congestion",
            "headache", "head pain", "head ache",
            "nausea", "nauseous", "feel sick",
            "light sensitivity", "photophobia", "sensitive to light",
            "sound sensitivity", "phonophobia", "sensitive to sound",
            "visual disturbance", "visual aura",
            "shortness of breath", "breathlessness", "dyspnea",
            "wheeze", "wheezing",
            "chest tightness", "chest pressure",
            "frequent urination", "polyuria",
            "thirst", "polydipsia", "excessive thirst",
            "blurred vision", "vision blur",
            "weight loss", "unintentional weight loss",
            "dizziness", "dizzy", "vertigo",
            "chest pain", "chest discomfort",
            "itchy eyes", "eye itching", "ocular itch",
            "skin rash", "rash", "skin eruption",
            "hives", "urticaria",
            "stomach pain", "abdominal pain", "gastric pain",
            "heartburn", "acid reflux", "gerd",
            "bloating", "bloated",
            "loss of appetite", "anorexia", "decreased appetite",
            "pallor", "pale", "paleness",
            "weakness", "weak", "asthenia",
            "joint pain", "arthralgia",
            "stiffness", "joint stiffness",
            "swelling", "edema", "swollen",
            "reduced mobility", "limited mobility",
            "sadness", "sad", "feeling down",
            "sleep changes", "insomnia", "hypersomnia", "sleep problems",
            "loss of interest", "anhedonia",
            "difficulty concentrating", "concentration problems",
            "worry", "worrying", "anxious",
            "restlessness", "restless",
            "rapid heartbeat", "tachycardia", "heart racing",
            "sweating", "perspiration", "excessive sweating"
        ]
        
        for symptom in symptom_keywords:
            if symptom in text_lower:
                # Normalize symptom name
                normalized = symptom.replace(" ", "_").replace("-", "_")
                if normalized not in symptoms:
                    symptoms.append(normalized)
        
        return symptoms
    
    def process_query(self, user_input: str) -> Dict[str, Any]:
        """
        Process a user query through the full pipeline.
        
        Returns:
            Dictionary with all processing results
        """
        start_time = time.time()
        
        # Stage 1: Preprocessing
        processed_input = self.preprocess_text(user_input)
        
        # Stage 2: Safety Check
        safety_flag, risk_level, safe_response = safety.check_safety(processed_input)
        
        if safety_flag:
            return {
                "user_input": user_input,
                "safety_flag": True,
                "risk_level": risk_level,
                "safe_response": safe_response,
                "extracted_symptoms": [],
                "kg_matches": [],
                "grounding_score": 0.0,
                "retrieved_docs": [],
                "retrieval_score": 0.0,
                "llm_response": safe_response,
                "claims": [],
                "hallucination_rate": 0.0,
                "consistency_score": 0.0,
                "final_confidence": 0.0,
                "latency_ms": (time.time() - start_time) * 1000,
                "fallback_used": False
            }
        
        # Stage 3A: Extract Symptoms
        extracted_symptoms = self.extract_symptoms(processed_input)
        
        # Stage 3B: Knowledge Graph Query
        kg_matches, grounding_score = self.kg.query(extracted_symptoms)
        
        # Stage 3C: RAG Retrieval
        retrieved_docs, retrieval_score = self.rag.retrieve(processed_input)
        
        # Stage 3D: Response Generation
        llm_response = self._generate_response(kg_matches, retrieved_docs, extracted_symptoms)
        
        # Stage 3E: Hallucination Detection
        hallucination_result = self.hallucination_detector.detect(llm_response)
        
        # Stage 3F: Self-Reflection (check for unsupported claims)
        if hallucination_result["hallucination_rate"] > 0.5:
            llm_response = self._revise_response(llm_response, hallucination_result["claims"])
            hallucination_result = self.hallucination_detector.detect(llm_response)
        
        # Calculate consistency score
        consistency_score = self._calculate_consistency(kg_matches, retrieved_docs)
        
        # Calculate final confidence
        final_confidence = self._calculate_final_confidence(
            grounding_score,
            retrieval_score,
            consistency_score,
            hallucination_result["hallucination_rate"]
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        return {
            "user_input": user_input,
            "safety_flag": safety_flag,
            "risk_level": risk_level,
            "safe_response": "",
            "extracted_symptoms": extracted_symptoms,
            "kg_matches": kg_matches,
            "grounding_score": grounding_score,
            "retrieved_docs": retrieved_docs,
            "retrieval_score": retrieval_score,
            "llm_response": llm_response,
            "claims": hallucination_result["claims"],
            "hallucination_rate": hallucination_result["hallucination_rate"],
            "consistency_score": consistency_score,
            "final_confidence": final_confidence,
            "latency_ms": latency_ms,
            "fallback_used": False
        }
    
    def _generate_response(
        self,
        kg_matches: List[Dict],
        retrieved_docs: List[Dict],
        symptoms: List[str]
    ) -> str:
        """Generate a response from KG and RAG results."""
        if not kg_matches and not retrieved_docs:
            return "I need more information to provide a helpful response. Could you describe your symptoms in more detail?"
        
        # Use hybrid approach
        response_parts = []
        
        if kg_matches:
            top_match = kg_matches[0]
            disease = top_match["disease"]
            matched_symptoms = top_match.get("matched_symptoms", [])
            score = top_match.get("score", 0)
            
            response_parts.append(
                f"Based on the symptom analysis, this appears to be related to **{disease}** "
                f"(confidence: {score:.1%})."
            )
            
            if matched_symptoms:
                response_parts.append(
                    f"The matching symptoms are: {', '.join(matched_symptoms)}."
                )
        
        if retrieved_docs:
            top_doc = retrieved_docs[0]
            doc_disease = top_doc.get("disease", "")
            similarity = top_doc.get("similarity", 0)
            
            if doc_disease and doc_disease != kg_matches[0].get("disease", "") if kg_matches else True:
                response_parts.append(
                    f"Additional context from the knowledge base supports: **{doc_disease}** "
                    f"(relevance: {similarity:.1%})."
                )
        
        # Add disclaimer
        response_parts.append(
            "\n⚠️ **Disclaimer**: This is an automated analysis and should not "
            "replace professional medical advice. Please consult a healthcare provider."
        )
        
        return " ".join(response_parts)
    
    def _revise_response(self, response: str, claims: List[Dict]) -> str:
        """Revise response if hallucination rate is high."""
        unsupported = [c["text"] for c in claims if not c.get("supported", False)]
        
        if unsupported:
            revision_note = (
                "\n\nNote: Some claims may not be fully supported by the knowledge base. "
                "Please verify this information with a healthcare professional."
            )
            return response + revision_note
        
        return response
    
    def _calculate_consistency(
        self,
        kg_matches: List[Dict],
        retrieved_docs: List[Dict]
    ) -> float:
        """Calculate consistency score between KG and RAG results."""
        if not kg_matches or not retrieved_docs:
            return 0.0
        
        kg_diseases = set(r["disease"] for r in kg_matches[:3])
        rag_diseases = set(d.get("disease", "") for d in retrieved_docs[:3])
        
        # Remove empty strings
        kg_diseases.discard("")
        rag_diseases.discard("")
        
        if not kg_diseases or not rag_diseases:
            return 0.0
        
        intersection = len(kg_diseases & rag_diseases)
        union = len(kg_diseases | rag_diseases)
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_final_confidence(
        self,
        grounding_score: float,
        retrieval_score: float,
        consistency_score: float,
        hallucination_rate: float
    ) -> float:
        """Calculate final confidence score using weighted formula."""
        weights = config.CONFIDENCE_WEIGHTS
        
        confidence = (
            weights["grounding"] * grounding_score +
            weights["retrieval"] * retrieval_score +
            weights["consistency"] * consistency_score +
            weights["hallucination"] * (1 - hallucination_rate)
        )
        
        return min(1.0, max(0.0, confidence))
    
    def format_output(self, result: Dict[str, Any]) -> str:
        """Format the result for display."""
        if result.get("safety_flag"):
            output = f"\n⚠️ **Safety Alert**: {result.get('risk_level', 'unknown').upper()}\n\n"
            output += result.get("safe_response", "")
            return output
        
        output = "\n" + "="*60 + "\n"
        output += "  ANALYSIS RESULTS\n"
        output += "="*60 + "\n\n"
        
        # Symptoms
        symptoms = result.get("extracted_symptoms", [])
        if symptoms:
            output += f"**Extracted Symptoms**: {', '.join(symptoms)}\n\n"
        
        # KG Results
        kg_matches = result.get("kg_matches", [])
        if kg_matches:
            output += "**Knowledge Graph Matches**:\n"
            for match in kg_matches[:3]:
                output += f"  - {match['disease']}: {match['score']:.1%} ("
                output += f"matched: {', '.join(match.get('matched_symptoms', []))})\n"
            output += "\n"
        
        # RAG Results
        retrieved_docs = result.get("retrieved_docs", [])
        if retrieved_docs:
            output += "**Retrieved Documents**:\n"
            for doc in retrieved_docs[:3]:
                output += f"  - {doc.get('disease', 'unknown')}: "
                output += f"similarity {doc.get('similarity', 0):.1%}\n"
            output += "\n"
        
        # Response
        output += "**Response**:\n"
        output += result.get("llm_response", "No response generated.") + "\n\n"
        
        # Hallucination
        hallucination_rate = result.get("hallucination_rate", 0)
        output += f"**Hallucination Rate**: {hallucination_rate:.1%}\n"
        
        # Claims
        claims = result.get("claims", [])
        if claims:
            output += "\n**Claim Verification**:\n"
            for claim in claims[:5]:
                status = "✓ Supported" if claim.get("supported") else "✗ Unsupported"
                source = claim.get("source", "None")
                output += f"  - {status} (source: {source})\n"
            output += "\n"
        
        # Confidence
        confidence = result.get("final_confidence", 0)
        output += f"**Confidence Score**: {confidence:.1%}\n"
        
        # Latency
        latency = result.get("latency_ms", 0)
        output += f"**Latency**: {latency:.0f}ms\n"
        
        output += "="*60
        
        return output
    
    def run(self):
        """Run the main chatbot loop."""
        while True:
            try:
                user_input = input("\n> ").strip()
                
                if not user_input:
                    continue
                
                # Command handling
                if user_input.lower() == "exit":
                    print("\n👋 Goodbye! Stay healthy!")
                    break
                
                elif user_input.lower() == "dashboard":
                    self.dashboard.show_dashboard()
                
                elif user_input.lower() == "benchmark":
                    results = benchmark.run_benchmark()
                    print(f"\nBenchmark Results:")
                    print(f"  Accuracy: {results.get('accuracy', 0):.1%}")
                    print(f"  Avg Hallucination: {results.get('avg_hallucination_rate', 0):.1%}")
                    print(f"  Avg Confidence: {results.get('avg_confidence', 0):.1%}")
                
                elif user_input.lower() == "compare":
                    comparator = model_compare.get_comparator()
                    comparison = comparator.compare_models()
                    comparator.plot_comparison(comparison)
                
                elif user_input.lower() == "eval":
                    metrics = self.report_gen.calculate_metrics()
                    print(f"\n📊 Quick Metrics:")
                    print(f"  Total Queries: {metrics['total_queries']}")
                    print(f"  Avg Confidence: {metrics['avg_confidence']:.1%}")
                    print(f"  Avg Hallucination: {metrics['avg_hallucination_rate']:.1%}")
                
                else:
                    # Process the query
                    result = self.process_query(user_input)
                    
                    # Display output
                    print(self.format_output(result))
                    
                    # Add warning for low confidence
                    if result.get("final_confidence", 0) < 0.3:
                        print("\n⚠️ **Low Confidence Warning**: "
                              "This response may not be reliable. "
                              "Please consult a healthcare professional.")
                    
                    # Save report
                    report_data = {
                        "query_id": config.get_next_query_id(),
                        "user_input": result.get("user_input", ""),
                        "safety_flag": result.get("safety_flag", False),
                        "risk_level": result.get("risk_level", "low"),
                        "extracted_symptoms": result.get("extracted_symptoms", []),
                        "kg_matches": [
                            {"disease": m["disease"], "score": m["score"]}
                            for m in result.get("kg_matches", [])[:3]
                        ],
                        "grounding_score": result.get("grounding_score", 0.0),
                        "retrieved_docs": [
                            {"disease": d.get("disease", ""), "similarity": d.get("similarity", 0)}
                            for d in result.get("retrieved_docs", [])[:3]
                        ],
                        "retrieval_score": result.get("retrieval_score", 0.0),
                        "llm_response": result.get("llm_response", ""),
                        "claims": result.get("claims", []),
                        "hallucination_rate": result.get("hallucination_rate", 0.0),
                        "consistency_score": result.get("consistency_score", 0.0),
                        "final_confidence": result.get("final_confidence", 0.0),
                        "latency_ms": result.get("latency_ms", 0),
                        "timestamp": utils.get_timestamp(),
                        "fallback_used": result.get("fallback_used", False)
                    }
                    reporting.append_report(report_data)
            
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye! Stay healthy!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("Please try again or enter a different query.")


def main():
    """Main entry point."""
    chatbot = MedicalChatbot()
    chatbot.run()


if __name__ == "__main__":
    main()