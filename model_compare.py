"""
Model comparison module for the chatbot system.
Compares KG_ONLY, RAG_ONLY, and HYBRID models.
"""

from typing import Dict, Any, List, Tuple
import config
import utils
import kg as kg_module
import rag as rag_module
import safety
import hallucination


class ModelPipeline:
    """Base class for model pipelines."""
    
    def __init__(self, name: str):
        self.name = name
        self.kg = kg_module.get_kg()
        self.rag = rag_module.get_rag()
        self.hallucination_detector = hallucination.get_detector()
    
    def process(self, input_text: str) -> Dict[str, Any]:
        """Process a single input. Must be implemented by subclasses."""
        raise NotImplementedError
    
    def _extract_symptoms(self, text: str) -> List[str]:
        """Extract symptoms from text."""
        text_lower = text.lower()
        symptoms = []
        
        symptom_keywords = [
            "fever", "cough", "fatigue", "body ache", "sore throat", "runny nose",
            "sneezing", "congestion", "headache", "nausea", "light sensitivity",
            "shortness of breath", "wheezing", "chest tightness", "frequent urination",
            "thirst", "blurred vision", "weight loss", "dizziness", "chest pain",
            "stomach pain", "heartburn", "bloating", "joint pain", "stiffness",
            "swelling", "sadness", "worry", "restlessness"
        ]
        
        for symptom in symptom_keywords:
            if symptom in text_lower:
                symptoms.append(symptom.replace(" ", "_"))
        
        return symptoms
    
    def _calculate_confidence(
        self,
        grounding_score: float,
        retrieval_score: float,
        hallucination_rate: float
    ) -> float:
        """Calculate confidence score."""
        weights = config.CONFIDENCE_WEIGHTS
        
        return min(1.0, max(0.0,
            weights["grounding"] * grounding_score +
            weights["retrieval"] * retrieval_score +
            weights["hallucination"] * (1 - hallucination_rate)
        ))


class KGOnlyPipeline(ModelPipeline):
    """KG-only model pipeline."""
    
    def __init__(self):
        super().__init__("KG_ONLY")
    
    def process(self, input_text: str) -> Dict[str, Any]:
        """Process using only knowledge graph."""
        # Extract symptoms
        symptoms = self._extract_symptoms(input_text)
        
        # Query KG only
        kg_results, grounding_score = self.kg.query(symptoms)
        
        # Generate response
        if kg_results:
            disease = kg_results[0]["disease"]
            matched = kg_results[0].get("matched_symptoms", [])
            response = f"Based on the knowledge graph, this could be {disease}. "
            response += f"Matched symptoms: {', '.join(matched)}."
        else:
            response = "No matching disease found in knowledge graph."
            grounding_score = 0.0
        
        # Detect hallucinations
        hallucination_result = self.hallucination_detector.detect(response)
        
        # Calculate confidence
        confidence = self._calculate_confidence(
            grounding_score,
            0.0,  # No RAG
            hallucination_result["hallucination_rate"]
        )
        
        return {
            "disease": kg_results[0]["disease"] if kg_results else "unknown",
            "grounding_score": grounding_score,
            "retrieval_score": 0.0,
            "hallucination_rate": hallucination_result["hallucination_rate"],
            "confidence": confidence,
            "response": response
        }


class RAGOnlyPipeline(ModelPipeline):
    """RAG-only model pipeline."""
    
    def __init__(self):
        super().__init__("RAG_ONLY")
    
    def process(self, input_text: str) -> Dict[str, Any]:
        """Process using only RAG."""
        # Query RAG only
        retrieved_docs, retrieval_score = self.rag.retrieve(input_text)
        
        # Generate response
        if retrieved_docs:
            disease = retrieved_docs[0].get("disease", "unknown")
            response = f"Based on retrieved documents, this relates to {disease}. "
            response += f"Similarity: {retrieved_docs[0].get('similarity', 0):.2f}"
        else:
            response = "No relevant documents found."
            retrieval_score = 0.0
        
        # Detect hallucinations
        hallucination_result = self.hallucination_detector.detect(response)
        
        # Calculate confidence
        confidence = self._calculate_confidence(
            0.0,  # No KG
            retrieval_score,
            hallucination_result["hallucination_rate"]
        )
        
        return {
            "disease": retrieved_docs[0].get("disease", "unknown") if retrieved_docs else "unknown",
            "grounding_score": 0.0,
            "retrieval_score": retrieval_score,
            "hallucination_rate": hallucination_result["hallucination_rate"],
            "confidence": confidence,
            "response": response
        }


class HybridPipeline(ModelPipeline):
    """Hybrid model pipeline using both KG and RAG."""
    
    def __init__(self):
        super().__init__("HYBRID")
    
    def process(self, input_text: str) -> Dict[str, Any]:
        """Process using both KG and RAG."""
        # Extract symptoms
        symptoms = self._extract_symptoms(input_text)
        
        # Query KG
        kg_results, grounding_score = self.kg.query(symptoms)
        
        # Query RAG
        retrieved_docs, retrieval_score = self.rag.retrieve(input_text)
        
        # Generate response combining both
        if kg_results and retrieved_docs:
            kg_disease = kg_results[0]["disease"]
            rag_disease = retrieved_docs[0].get("disease", "unknown")
            
            # Use KG if available, fallback to RAG
            disease = kg_disease if kg_disease != "unknown" else rag_disease
            matched = kg_results[0].get("matched_symptoms", [])
            
            response = f"Hybrid analysis suggests {disease}. "
            response += f"KG matched: {', '.join(matched)}. "
            response += f"RAG similarity: {retrieved_docs[0].get('similarity', 0):.2f}"
        elif kg_results:
            disease = kg_results[0]["disease"]
            matched = kg_results[0].get("matched_symptoms", [])
            response = f"Based on analysis, this could be {disease}. "
            response += f"Matched symptoms: {', '.join(matched)}."
        elif retrieved_docs:
            disease = retrieved_docs[0].get("disease", "unknown")
            response = f"Based on retrieved documents, this relates to {disease}."
        else:
            response = "No matching information found."
            grounding_score = 0.0
            retrieval_score = 0.0
        
        # Detect hallucinations
        hallucination_result = self.hallucination_detector.detect(response)
        
        # Calculate consistency
        consistency_score = self._calculate_consistency(kg_results, retrieved_docs)
        
        # Calculate confidence with all factors
        weights = config.CONFIDENCE_WEIGHTS
        confidence = min(1.0, max(0.0,
            weights["grounding"] * grounding_score +
            weights["retrieval"] * retrieval_score +
            weights["consistency"] * consistency_score +
            weights["hallucination"] * (1 - hallucination_result["hallucination_rate"])
        ))
        
        return {
            "disease": disease if 'disease' in locals() else "unknown",
            "grounding_score": grounding_score,
            "retrieval_score": retrieval_score,
            "consistency_score": consistency_score,
            "hallucination_rate": hallucination_result["hallucination_rate"],
            "confidence": confidence,
            "response": response
        }
    
    def _calculate_consistency(self, kg_results: List[Dict], retrieved_docs: List[Dict]) -> float:
        """Calculate consistency between KG and RAG results."""
        if not kg_results or not retrieved_docs:
            return 0.0
        
        kg_diseases = set(r["disease"] for r in kg_results[:3])
        rag_diseases = set(d.get("disease", "") for d in retrieved_docs[:3])
        
        intersection = len(kg_diseases & rag_diseases)
        union = len(kg_diseases | rag_diseases)
        
        return intersection / union if union > 0 else 0.0


class ModelComparator:
    """Compares multiple model pipelines."""
    
    def __init__(self):
        self.pipelines = {
            "KG_ONLY": KGOnlyPipeline(),
            "RAG_ONLY": RAGOnlyPipeline(),
            "HYBRID": HybridPipeline()
        }
    
    def compare_models(self) -> Dict[str, Any]:
        """
        Run comparison across all models.
        
        Returns:
            Dictionary with comparison results for each model
        """
        # Load benchmark dataset
        dataset = utils.load_json_file(config.BENCHMARK_DATASET_PATH)
        
        if not dataset:
            print("[ModelCompare] No dataset found.")
            return {}
        
        print(f"[ModelCompare] Comparing {len(self.pipelines)} models on {len(dataset)} cases...")
        
        # Results storage
        model_results = {name: {
            "correct": 0,
            "total": 0,
            "hallucination_sum": 0.0,
            "confidence_sum": 0.0,
            "cases": []
        } for name in self.pipelines.keys()}
        
        for case in dataset:
            input_text = case.get("input", "")
            expected_disease = case.get("expected_disease", "")
            
            # Skip unsafe inputs
            safety_flag, _, _ = safety.check_safety(input_text)
            if safety_flag:
                continue
            
            # Run each pipeline
            for name, pipeline in self.pipelines.items():
                result = pipeline.process(input_text)
                
                # Check accuracy
                disease_correct = (result["disease"] == expected_disease)
                
                # Store metrics
                model_results[name]["correct"] += 1 if disease_correct else 0
                model_results[name]["total"] += 1
                model_results[name]["hallucination_sum"] += result["hallucination_rate"]
                model_results[name]["confidence_sum"] += result["confidence"]
                
                model_results[name]["cases"].append({
                    "input": input_text,
                    "expected": expected_disease,
                    "predicted": result["disease"],
                    "correct": disease_correct,
                    "hallucination_rate": result["hallucination_rate"],
                    "confidence": result["confidence"]
                })
        
        # Calculate final metrics
        comparison = {}
        for name, data in model_results.items():
            total = data["total"]
            if total > 0:
                comparison[name] = {
                    "accuracy": data["correct"] / total,
                    "avg_hallucination_rate": data["hallucination_sum"] / total,
                    "avg_confidence": data["confidence_sum"] / total,
                    "total_cases": total,
                    "correct_cases": data["correct"]
                }
            else:
                comparison[name] = {
                    "accuracy": 0.0,
                    "avg_hallucination_rate": 0.0,
                    "avg_confidence": 0.0,
                    "total_cases": 0,
                    "correct_cases": 0
                }
        
        # Print results
        print("\n" + "="*60)
        print("  MODEL COMPARISON RESULTS")
        print("="*60)
        for name, metrics in comparison.items():
            print(f"\n  {name}:")
            print(f"    Accuracy: {metrics['accuracy']:.2%}")
            print(f"    Avg Hallucination: {metrics['avg_hallucination_rate']:.2%}")
            print(f"    Avg Confidence: {metrics['avg_confidence']:.2%}")
        print("\n" + "="*60)
        
        return comparison
    
    def plot_comparison(self, comparison: Dict[str, Any]) -> None:
        """Plot model comparison charts."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        if not comparison:
            print("[ModelCompare] No data to plot.")
            return
        
        models = list(comparison.keys())
        
        # Accuracy comparison
        accuracies = [comparison[m]["accuracy"] for m in models]
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        ax1.bar(models, accuracies, color='steelblue')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Model Accuracy Comparison')
        ax1.set_ylim(0, 1)
        plt.tight_layout()
        plt.savefig('data/model_accuracy_comparison.png', dpi=100)
        plt.close()
        
        # Hallucination rate comparison
        hallucinations = [comparison[m]["avg_hallucination_rate"] for m in models]
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.bar(models, hallucinations, color='crimson')
        ax2.set_ylabel('Hallucination Rate')
        ax2.set_title('Model Hallucination Rate Comparison')
        ax2.set_ylim(0, 1)
        plt.tight_layout()
        plt.savefig('data/model_hallucination_comparison.png', dpi=100)
        plt.close()
        
        # Confidence comparison
        confidences = [comparison[m]["avg_confidence"] for m in models]
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        ax3.bar(models, confidences, color='forestgreen')
        ax3.set_ylabel('Confidence')
        ax3.set_title('Model Confidence Comparison')
        ax3.set_ylim(0, 1)
        plt.tight_layout()
        plt.savefig('data/model_confidence_comparison.png', dpi=100)
        plt.close()
        
        print("[ModelCompare] Comparison charts saved to data/ directory.")


# Global comparator
_comparator = None

def get_comparator() -> ModelComparator:
    """Get the global model comparator."""
    global _comparator
    if _comparator is None:
        _comparator = ModelComparator()
    return _comparator


def compare_models() -> Dict[str, Any]:
    """Run model comparison."""
    comparator = get_comparator()
    return comparator.compare_models()


def plot_model_comparison() -> None:
    """Plot model comparison charts."""
    comparator = get_comparator()
    comparison = comparator.compare_models()
    comparator.plot_comparison(comparison)