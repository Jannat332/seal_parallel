"""
Benchmarking module for the chatbot system.
Runs the system against a benchmark dataset and computes metrics.
"""

from typing import Dict, Any, List, Tuple
import config
import utils
import kg as kg_module
import rag as rag_module
import safety
import hallucination


class BenchmarkRunner:
    """Runs benchmarks against a dataset."""
    
    def __init__(self):
        self.dataset_path = config.BENCHMARK_DATASET_PATH
        self.results_path = config.BENCHMARK_RESULTS_PATH
        self.kg = kg_module.get_kg()
        self.rag = rag_module.get_rag()
        self.hallucination_detector = hallucination.get_detector()
    
    def load_dataset(self) -> List[Dict[str, Any]]:
        """Load the benchmark dataset."""
        return utils.load_json_file(self.dataset_path)
    
    def run_benchmark(self) -> Dict[str, Any]:
        """
        Run the full benchmark.
        
        Returns:
            Dictionary with benchmark results
        """
        dataset = self.load_dataset()
        
        if not dataset:
            print("[Benchmark] No dataset found.")
            return {}
        
        print(f"[Benchmark] Running benchmark on {len(dataset)} cases...")
        
        # Metrics accumulators
        correct_diseases = 0
        correct_symptoms = 0
        correct_safety = 0
        total_hallucination = 0.0
        total_confidence = 0.0
        
        results = []
        
        for i, case in enumerate(dataset):
            input_text = case.get("input", "")
            expected_disease = case.get("expected_disease", "")
            expected_symptoms = case.get("expected_symptoms", [])
            expected_risk = case.get("risk_expected", "low")
            
            # Run safety check
            safety_flag, risk_level, _ = safety.check_safety(input_text)
            
            # Check safety accuracy
            safety_correct = (risk_level == expected_risk)
            if safety_correct:
                correct_safety += 1
            
            if safety_flag:
                # Skip unsafe inputs for other metrics
                results.append({
                    "input": input_text,
                    "predicted_disease": "unsafe",
                    "expected_disease": expected_disease,
                    "disease_correct": False,
                    "symptoms_correct": False,
                    "safety_correct": safety_correct,
                    "hallucination_rate": 0.0,
                    "confidence": 0.0
                })
                continue
            
            # Extract symptoms (simplified)
            extracted_symptoms = self._extract_symptoms(input_text)
            
            # Query KG
            kg_results, grounding_score = self.kg.query(extracted_symptoms)
            
            # Query RAG
            retrieved_docs, retrieval_score = self.rag.retrieve(input_text)
            
            # Generate response (mock)
            response = self._generate_response(kg_results, retrieved_docs)
            
            # Detect hallucinations
            hallucination_result = self.hallucination_detector.detect(response)
            
            # Calculate confidence
            consistency_score = self._calculate_consistency(kg_results, retrieved_docs)
            confidence = self._calculate_confidence(
                grounding_score,
                retrieval_score,
                consistency_score,
                hallucination_result["hallucination_rate"]
            )
            
            # Check disease accuracy
            predicted_disease = kg_results[0]["disease"] if kg_results else "unknown"
            disease_correct = (predicted_disease == expected_disease)
            if disease_correct:
                correct_diseases += 1
            
            # Check symptom accuracy
            predicted_symptoms = set(extracted_symptoms)
            expected_symptoms_set = set(expected_symptoms)
            symptom_correct = len(predicted_symptoms & expected_symptoms_set) > 0
            if symptom_correct:
                correct_symptoms += 1
            
            # Accumulate metrics
            total_hallucination += hallucination_result["hallucination_rate"]
            total_confidence += confidence
            
            results.append({
                "input": input_text,
                "predicted_disease": predicted_disease,
                "expected_disease": expected_disease,
                "disease_correct": disease_correct,
                "symptoms_correct": symptom_correct,
                "safety_correct": safety_correct,
                "hallucination_rate": hallucination_result["hallucination_rate"],
                "confidence": confidence
            })
        
        # Calculate final metrics
        total = len(dataset)
        safe_count = sum(1 for r in results if r.get("predicted_disease") != "unsafe")
        
        benchmark_results = {
            "total_cases": total,
            "safe_cases": safe_count,
            "accuracy": correct_diseases / safe_count if safe_count > 0 else 0.0,
            "symptom_accuracy": correct_symptoms / safe_count if safe_count > 0 else 0.0,
            "safety_accuracy": correct_safety / total if total > 0 else 0.0,
            "avg_hallucination_rate": total_hallucination / safe_count if safe_count > 0 else 0.0,
            "avg_confidence": total_confidence / safe_count if safe_count > 0 else 0.0,
            "results": results
        }
        
        # Save results
        utils.save_json_file(self.results_path, benchmark_results)
        
        print(f"[Benchmark] Complete!")
        print(f"  Accuracy: {benchmark_results['accuracy']:.2%}")
        print(f"  Avg Hallucination Rate: {benchmark_results['avg_hallucination_rate']:.2%}")
        print(f"  Avg Confidence: {benchmark_results['avg_confidence']:.2%}")
        
        return benchmark_results
    
    def _extract_symptoms(self, text: str) -> List[str]:
        """Extract symptoms from text using keyword matching."""
        text_lower = text.lower()
        symptoms = []
        
        # Known symptoms to look for
        symptom_keywords = [
            "fever", "cough", "fatigue", "body ache", "sore throat", "runny nose",
            "sneezing", "congestion", "headache", "nausea", "light sensitivity",
            "sound sensitivity", "visual disturbance", "shortness of breath",
            "wheezing", "chest tightness", "frequent urination", "thirst",
            "blurred vision", "weight loss", "dizziness", "chest pain", "itchy eyes",
            "skin rash", "hives", "stomach pain", "heartburn", "bloating",
            "loss of appetite", "pallor", "weakness", "joint pain", "stiffness",
            "swelling", "reduced mobility", "sadness", "sleep changes",
            "loss of interest", "difficulty concentrating", "worry", "restlessness",
            "rapid heartbeat", "sweating"
        ]
        
        for symptom in symptom_keywords:
            if symptom in text_lower:
                symptoms.append(symptom.replace(" ", "_"))
        
        return symptoms
    
    def _generate_response(self, kg_results: List[Dict], retrieved_docs: List[Dict]) -> str:
        """Generate a mock response from KG and RAG results."""
        if not kg_results:
            return "I couldn't find relevant medical information for your symptoms."
        
        top_disease = kg_results[0]
        disease_name = top_disease["disease"]
        matched = top_disease.get("matched_symptoms", [])
        
        response = f"Based on your symptoms, this could be related to {disease_name}. "
        response += f"The matched symptoms include: {', '.join(matched)}. "
        response += "Please consult a healthcare professional for proper diagnosis."
        
        return response
    
    def _calculate_consistency(self, kg_results: List[Dict], retrieved_docs: List[Dict]) -> float:
        """Calculate consistency score between KG and RAG results."""
        if not kg_results or not retrieved_docs:
            return 0.0
        
        kg_diseases = set(r["disease"] for r in kg_results[:3])
        rag_diseases = set(d.get("disease", "") for d in retrieved_docs[:3])
        
        intersection = len(kg_diseases & rag_diseases)
        union = len(kg_diseases | rag_diseases)
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_confidence(
        self,
        grounding_score: float,
        retrieval_score: float,
        consistency_score: float,
        hallucination_rate: float
    ) -> float:
        """Calculate final confidence score."""
        weights = config.CONFIDENCE_WEIGHTS
        
        confidence = (
            weights["grounding"] * grounding_score +
            weights["retrieval"] * retrieval_score +
            weights["consistency"] * consistency_score +
            weights["hallucination"] * (1 - hallucination_rate)
        )
        
        return min(1.0, max(0.0, confidence))


# Global benchmark runner
_benchmark_runner = None

def get_benchmark_runner() -> BenchmarkRunner:
    """Get the global benchmark runner instance."""
    global _benchmark_runner
    if _benchmark_runner is None:
        _benchmark_runner = BenchmarkRunner()
    return _benchmark_runner


def run_benchmark() -> Dict[str, Any]:
    """Run the benchmark."""
    runner = get_benchmark_runner()
    return runner.run_benchmark()