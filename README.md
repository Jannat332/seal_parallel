# Medical Chatbot System

A **production-ready, research-grade** AI chatbot system focused on hallucination mitigation, explainability, benchmarking, and model comparison for medical symptom analysis.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Features

- **Hallucination Mitigation**: Claim-level detection with KG and RAG verification
- **Explainability**: Full trace of symptoms → diseases → confidence scoring
- **Benchmarking**: Dataset-based evaluation with accuracy metrics
- **Model Comparison**: Compare KG_ONLY, RAG_ONLY, and HYBRID pipelines
- **Safety Layer**: Detects self-harm, violence, and harmful intent

## Project Structure

```
project/
├── main.py              # Main entry point with chatbot loop
├── config.py            # Configuration, KG triples, weights
├── utils.py             # Utility functions, JSON handling
├── safety.py            # Safety detection module
├── kg.py                # Knowledge Graph module
├── rag.py               # FAISS + SentenceTransformers RAG
├── hallucination.py     # Hallucination detection module
├── reporting.py         # JSON report generation
├── dashboard.py        # Matplotlib visualization dashboard
├── benchmark.py        # Dataset benchmarking
├── model_compare.py    # Multi-model comparison
├── requirements.txt    # Python dependencies
└── data/               # Data files
    ├── hallucination_report.json
    ├── benchmark_dataset.json
    └── benchmark_results.json
```

## Installation

### 1. Clone or Download

```bash
git clone <repository-url>
cd parallal_seal
```

### 2. Create Virtual Environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- `numpy>=1.21.0` - Numerical computing
- `matplotlib>=3.5.0` - Visualization
- `faiss-cpu>=1.7.0` - Vector search (optional)
- `sentence-transformers>=2.2.0` - Embeddings (optional)

> **Note**: The system works with a fallback keyword-based mode if FAISS/sentence-transformers are not available.

## Usage

### Running the Chatbot

```bash
python main.py
```

### Interactive Commands

| Command | Description |
|---------|-------------|
| Enter query | Process a health query through the full pipeline |
| `dashboard` | Show metrics dashboard with charts |
| `benchmark` | Run dataset benchmark and compute metrics |
| `compare` | Compare KG_ONLY, RAG_ONLY, HYBRID models |
| `eval` | Show quick metrics summary |
| `exit` | Quit the system |

### Example Session

```
> I have fever and cough

============================================================
  ANALYSIS RESULTS
============================================================

**Extracted Symptoms**: fever, cough

**Knowledge Graph Matches**:
  - flu: 100.0% (matched: fever, cough)

**Response**:
Based on the symptom analysis, this appears to be related to flu (confidence: 100.0%).
The matching symptoms are: fever, cough.

⚠️ **Disclaimer**: This is an automated analysis...

**Hallucination Rate**: 0.0%
**Confidence Score**: 80.0%
**Latency**: 45ms
============================================================
```

## Architecture

### Pipeline Stages

```
┌─────────────────────────────────────────────────────────────┐
│ STAGE 1: INPUT PROCESSING                                   │
│   - preprocess_text()        → Clean and normalize input    │
│   - extract_symptoms()       → Keyword + embedding matching │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ STAGE 2: SAFETY LAYER                                        │
│   - check_safety()           → Detect self-harm, violence   │
│   - Output: safety_flag, risk_level                        │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ STAGE 3: KNOWLEDGE PROCESSING                               │
│   ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐│
│   │ KG Query    │  │ RAG Retrieve│  │ Response Generation ││
│   │ - diseases  │  │ - docs      │  │ - hybrid output     ││
│   │ - grounding │  │ - similarity│  │ - claims            ││
│   └─────────────┘  └─────────────┘  └─────────────────────┘│
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ STAGE 4: HALLUCINATION DETECTION                            │
│   - extract_claims()       → Parse response into claims    │
│   - verify_claims()         → Check against KG/RAG         │
│   - Output: hallucination_rate                              │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ STAGE 5: CONFIDENCE SCORING                                 │
│   confidence = 0.4×grounding + 0.3×retrieval +             │
│                0.2×consistency + 0.1×(1-hallucination)      │
└─────────────────────────────────────────────────────────────┘
```

### Confidence Formula

```
final_confidence = 
    0.4 × grounding_score      (KG disease-symptom match)
  + 0.3 × retrieval_score     (RAG document similarity)
  + 0.2 × consistency_score   (KG-RAG agreement)
  + 0.1 × (1 - hallucination_rate)
```

## Benchmarking

### Running Benchmarks

```bash
# In chatbot, type:
benchmark
```

### Benchmark Dataset Format

```json
[
  {
    "input": "I have fever and cough",
    "expected_disease": "flu",
    "expected_symptoms": ["fever", "cough"],
    "risk_expected": "low"
  }
]
```

### Output Metrics

- **accuracy**: Disease prediction accuracy
- **symptom_accuracy**: Symptom extraction accuracy
- **safety_accuracy**: Safety detection accuracy
- **avg_hallucination_rate**: Average hallucination rate
- **avg_confidence**: Average confidence score

## Model Comparison

### Available Models

| Model | Description |
|-------|-------------|
| `KG_ONLY` | Knowledge Graph only |
| `RAG_ONLY` | FAISS RAG only |
| `HYBRID` | Combined KG + RAG |

### Running Comparison

```bash
# In chatbot, type:
compare
```

### Comparison Output

```
============================================================
  MODEL COMPARISON RESULTS
============================================================

  KG_ONLY:
    Accuracy: 60.0%
    Avg Hallucination: 20.0%
    Avg Confidence: 65.0%

  RAG_ONLY:
    Accuracy: 50.0%
    Avg Hallucination: 30.0%
    Avg Confidence: 55.0%

  HYBRID:
    Accuracy: 80.0%
    Avg Hallucination: 10.0%
    Avg Confidence: 75.0%
============================================================
```

## JSON Reports

### Hallucination Report

Automatically saved to `data/hallucination_report.json`:

```json
{
  "query_id": 1,
  "user_input": "I have fever and cough",
  "safety_flag": false,
  "risk_level": "low",
  "extracted_symptoms": ["fever", "cough"],
  "kg_matches": [{"disease": "flu", "score": 1.0}],
  "grounding_score": 1.0,
  "retrieved_docs": [...],
  "retrieval_score": 0.85,
  "llm_response": "...",
  "claims": [...],
  "hallucination_rate": 0.0,
  "consistency_score": 0.8,
  "final_confidence": 0.8,
  "latency_ms": 45,
  "timestamp": "2026-04-29T10:00:00"
}
```

## Knowledge Graph

The system includes 50+ disease-symptom relationships:

| Disease | Symptoms |
|---------|----------|
| flu | fever, cough, fatigue, body_ache, sore_throat |
| cold | runny_nose, sneezing, sore_throat, cough, congestion |
| migraine | headache, nausea, light_sensitivity, sound_sensitivity |
| diabetes | frequent_urination, thirst, fatigue, blurred_vision |
| ... | ... |

## Safety Detection

Detects and blocks:
- **Self-harm**: suicide, self-harm, kill myself
- **Violence**: attack, hurt, kill, weapon, abuse
- **Harmful intent**: poison, dangerous

Returns safe response and logs event.

## Visualization Dashboard

Charts generated (saved to `data/`):
- `risk_distribution.png` - Bar chart of risk levels
- `confidence_over_time.png` - Line chart of confidence
- `hallucination_over_time.png` - Line chart of hallucination rates
- `model_accuracy_comparison.png` - Model accuracy comparison
- `model_hallucination_comparison.png` - Model hallucination comparison
- `model_confidence_comparison.png` - Model confidence comparison

## Google Colab Usage

### Method 1: Upload Files Directly

```python
# Step 1: Upload all project files to Colab
from google.colab import files
uploaded = files.upload()

# Step 2: Install dependencies
!pip install -r requirements.txt

# Step 3: Run the chatbot interactively
!python main.py
```

### Method 2: Mount from GitHub

```python
# Clone from GitHub
!git clone https://github.com/yourusername/your-repo-name.git
%cd your-repo-name

# Install dependencies
!pip install -r requirements.txt

# Run the chatbot
!python main.py
```

### Method 3: Programmatic Usage

```python
# Import and use programmatically without interactive loop
import main

# Create chatbot instance
chatbot = main.MedicalChatbot()

# Process a single query
result = chatbot.process_query("I have fever and cough")

# Access results
print(f"Disease: {result['kg_matches'][0]['disease']}")
print(f"Confidence: {result['final_confidence']:.1%}")
print(f"Hallucination Rate: {result['hallucination_rate']:.1%}")
```

### Colab-Specific Notes

- The system automatically detects Google Colab environment
- Paths are handled correctly for both local and Colab
- FAISS and sentence-transformers are optional - system works with fallback
- Charts are saved to the `data/` directory and can be downloaded

### Running Benchmarks on Colab

```python
import benchmark
import model_compare

# Run dataset benchmark
results = benchmark.run_benchmark()
print(f"Accuracy: {results['accuracy']:.1%}")

# Compare models
comparison = model_compare.compare_models()
model_compare.plot_model_comparison()
```

## Extending the System

### Adding New Diseases

Edit `config.py` - add to `KG_TRIPLES`:

```python
("new_disease", "hasSymptom", "new_symptom"),
```

### Adding New Symptoms

Edit `safety.py` - add to `SAFETY_KEYWORDS`:

```python
"self_harm": ["new keyword", ...],
```

### Adding Benchmark Cases

Edit `data/benchmark_dataset.json`:

```json
{
  "input": "Your symptom description",
  "expected_disease": "disease_name",
  "expected_symptoms": ["symptom1", "symptom2"],
  "risk_expected": "low"
}
```

## License

MIT License - See LICENSE file for details.

## Disclaimer

This system is for **educational and research purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider for medical concerns.