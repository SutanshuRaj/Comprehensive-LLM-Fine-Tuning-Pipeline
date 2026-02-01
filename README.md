# LLM Fine-tuning Pipeline

An end-to-end data processing pipeline for fine-tuning LLMs on domain-specific documentation. This pipeline handles data ingestion, augmentation, embedding, training, and evaluation for building specialized AI assistants.

## Overview

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Raw Data       │────▶│  Preprocessing  │────▶│  Augmentation   │
│  (Excel/JSON)   │     │  & Embedding    │     │  (Claude API)   │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                                                        │
┌─────────────────┐     ┌─────────────────┐             │
│  Evaluation     │◀────│  Model Training │◀────────────┘
│  (LLM Judge)    │     │  (Longformer)   │
└─────────────────┘     └─────────────────┘
```

## Quick Start

### 1. Setup Environment

```bash
# Clone and install dependencies
pip install -r requirements.txt

# Copy environment template and fill in your API keys
cp .env.example .env
```

### 2. Configure for Your Domain

Edit `.env` with your credentials and domain settings:

```bash
# Required: Vector database
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=your_key

# Required for augmentation
ANTHROPIC_API_KEY=sk-ant-...

# Customize for your domain
DOMAIN_NAME=Your Domain Name
DEFAULT_COLLECTION=your_training_data
TESTCASES_COLLECTION=your_testcases
```

### 3. Run Pipeline

```bash
# Run full pipeline
python run_pipeline.py --all

# Or run specific stages
python run_pipeline.py --stage ingest
python run_pipeline.py --stage augment
python run_pipeline.py --stage train

# List available stages
python run_pipeline.py --list
```

## Pipeline Stages

### Stage 1: Data Ingestion

Convert your data (Excel, CSV, JSON) to the standard conversation format.

```bash
# Convert Excel file to conversations
python -m ingestion.conversation_loader \
    --input your_data.xlsx \
    --output conversations.json \
    --module "YourModule"

# Convert CSV with Q&A format
python -m ingestion.conversation_loader \
    --input qa_pairs.csv \
    --output conversations.json \
    --query-column "question" \
    --response-column "answer"

# Merge multiple files
python -m ingestion.conversation_loader \
    --input-dir ./data \
    --output conversations.json \
    --merge
```

**Output format:**
```json
{
  "messages": [
    {"role": "user", "content": "How do I configure...?"},
    {"role": "assistant", "content": "To configure..."}
  ],
  "metadata": {"module": "support", "complexity": "Medium"}
}
```

### Stage 2: Embedding & Storage

Embed documents using Ollama and store in Qdrant vector database.

```bash
# Requires: Ollama running with nomic-embed-text model
ollama pull nomic-embed-text

# Requires: Qdrant server
docker run -p 6333:6333 qdrant/qdrant

# Run embedding
python -m ingestion.embedder \
    --input conversations.json \
    --collection your_collection
```

### Stage 3: Data Augmentation

Generate synthetic variations using Claude API.

```bash
# Using the augmentation module
python -c "
from augmentation.augmentor import run_augmentation
from augmentation.module_config import create_config
import asyncio

config = create_config(
    name='YourModule',
    collection='your_testcases',
    domain_context='your domain description'
)

asyncio.run(run_augmentation(
    module='YourModule',
    collection='your_testcases',
    output_dir='augmentation_output',
    num_variations=100
))
"
```

**Variations applied:**
- **Language patterns**: formal, casual, technical, urgent, etc.
- **Seniority levels**: Entry-Level to Executive
- **Domain expertise**: Configurable per project
- **Educational backgrounds**: Various universities and programs

### Stage 4: Prepare Training Data

Convert augmented JSON to TSV format for training.

```bash
# Single file
python scripts/prepare_training_data.py \
    --input augmented_testcases.json \
    --output data/training

# Merge multiple files
python scripts/prepare_training_data.py \
    --input-dir ./conversations \
    --output data/training \
    --merge
```

**Output files:**
```
data/training/
├── train/
│   ├── queries.tsv       # query_id \t query_text
│   ├── collection.tsv    # doc_id \t doc_text
│   ├── qrels.tsv         # query_id \t 0 \t doc_id \t relevance
│   └── triplets.tsv      # query \t pos_doc \t neg_doc
├── eval/
│   ├── queries.tsv
│   ├── collection.tsv
│   └── qrels.tsv
└── corpus.tsv
```

### Stage 5: Model Training

Train a Longformer-based reranker using MaxSim scoring.

```bash
python train_reranker.py \
    --json data/training/triplets.json \
    --output models/reranker \
    --epochs 5 \
    --batch-size 4 \
    --grad-accum 16 \
    --checkpoint-steps 50
```

**Key features:**
- Gradient accumulation for large effective batch sizes
- Automatic checkpointing
- Best model tracking
- WandB logging (optional)
- Early stopping

### Stage 6: Evaluation

Evaluate model performance using multiple metrics.

```bash
# Retriever evaluation (BLEU, ROUGE, Recall@k)
python -m evaluation.retriever_metrics

# Reranker evaluation (LLM-based relevance)
python -m evaluation.reranker_metrics

# ColBERT evaluation (MaxSim scoring)
python -m evaluation.colbert_metrics

# LLM Judge (6-dimension scoring)
python -m evaluation.llm_judge \
    --input test_data.json \
    --output evaluation_results
```

**LLM Judge Metrics:**
| Metric | Description |
|--------|-------------|
| Factual Accuracy | Correctness of facts (0-10) |
| Query Satisfaction | How well the response answers the query |
| Completeness | Whether all aspects are addressed |
| Language Quality | Grammar, clarity, coherence |
| Conciseness | Appropriate length |
| Reasoning Logic | Quality of logical flow |

## Project Structure

```
├── config/
│   ├── settings.py          # Environment configuration
│   └── __init__.py
│
├── utils/
│   ├── embedding.py          # Embedding utilities
│   ├── checkpoint.py         # Checkpoint management
│   ├── text_processing.py    # Text cleaning
│   └── qdrant_helpers.py     # Qdrant utilities
│
├── clients/
│   ├── vllm_client.py        # vLLM inference client
│   ├── vector_search.py      # Vector search client
│   └── ollama_manager.py     # Ollama client
│
├── ingestion/
│   ├── conversation_loader.py # Flexible data loader
│   ├── summarizer.py         # Multi-provider summarizer
│   ├── embedder.py           # Qdrant embedding & upsertion
│   └── __init__.py
│
├── augmentation/
│   ├── augmentor.py          # Test case augmentation
│   ├── variations.py         # Variation definitions
│   └── module_config.py      # Module configurations
│
├── evaluation/
│   ├── llm_judge.py          # LLM-based evaluation
│   ├── retriever_metrics.py  # BLEU, ROUGE, Recall@k
│   ├── reranker_metrics.py   # LLM-based reranker evaluation
│   ├── colbert_metrics.py    # ColBERT MaxSim evaluation
│   └── __init__.py
│
├── scripts/
│   └── prepare_training_data.py  # JSON → TSV converter
│
├── reasoning_forum/
│   └── Forum_reasoning.py    # Reasoning data generation
│
├── train_reranker.py         # Model training
├── training_guides_sft.py    # SFT data from guides
├── run_pipeline.py           # Pipeline orchestrator
│
├── archive/                  # Legacy/utility scripts (not in main pipeline)
│
├── requirements.txt
├── .env.example
└── README.md
```

### Archive Folder

The `archive/` folder contains legacy scripts and utilities that are not part of the main pipeline but may be useful for reference:
- Domain-specific data ingestion scripts (HCM, SCM, Finance)
- Utility scripts for re-embedding and data migration
- Alternative data processing approaches

## Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `QDRANT_URL` | Qdrant server URL | Yes |
| `QDRANT_API_KEY` | Qdrant API key | Yes |
| `ANTHROPIC_API_KEY` | Claude API key | For augmentation |
| `PERPLEXITY_API_KEY` | Perplexity API key | For reasoning |
| `OLLAMA_URL` | Ollama server URL | For embeddings |
| `VLLM_URL` | vLLM server URL | For inference |
| `DOMAIN_NAME` | Your domain name | Recommended |
| `DEFAULT_COLLECTION` | Default Qdrant collection | Recommended |
| `TESTCASES_COLLECTION` | Test cases collection | For augmentation |

### Customizing for Your Domain

1. **Update `.env`** with your domain name:
   ```bash
   DOMAIN_NAME=Healthcare IT
   DOMAIN_EXPERTISE_AREAS=EHR,Clinical Workflows,HIPAA Compliance
   ```

2. **Create module config** in `augmentation/module_config.py`:
   ```python
   HEALTHCARE_CONFIG = ModuleConfig(
       name="Healthcare",
       collection="healthcare_testcases",
       output_dir="augmentation_output_healthcare",
       domain_context="healthcare IT systems and clinical workflows"
   )
   ```

3. **Customize augmentation prompts** by modifying `domain_context` in your config.

## Advanced Usage

### Custom Data Loading

```python
from ingestion.conversation_loader import ConversationLoader, LoaderConfig, ColumnMapping

# Custom column mapping for your data format
mapping = ColumnMapping(
    role_column="Speaker",
    content_column="Message",
    id_column="ID",
    complexity_column="Difficulty"
)

config = LoaderConfig(
    input_path="custom_data.xlsx",
    output_path="conversations.json",
    column_mapping=mapping,
    module_name="CustomModule",
    skip_sheets=["Summary", "Notes"]
)

loader = ConversationLoader(config)
conversations = loader.run()
```

### Custom Summarization

```python
from ingestion.summarizer import ConversationSummarizer, SummarizerConfig, Provider

config = SummarizerConfig(
    provider=Provider.ANTHROPIC,  # or VLLM, OLLAMA
    model="claude-3-5-sonnet-latest",
    concurrency=5,
    batch_size=10
)

summarizer = ConversationSummarizer(
    input_file="conversations.json",
    output_dir="summarized",
    config=config
)

import asyncio
asyncio.run(summarizer.run())
```

### Custom Augmentation

```python
from augmentation.augmentor import TestCaseAugmentor, ModuleConfig

config = ModuleConfig(
    name="CustomModule",
    collection="custom_testcases",
    output_dir="custom_output",
    domain_context="your specific domain description"
)

augmentor = TestCaseAugmentor(config)
testcases = augmentor.fetch_all_testcases()

import asyncio
asyncio.run(augmentor.process_testcases(
    testcases,
    cases_per_conversation=3,
    num_variations=50
))
```

### Custom Evaluation

```python
from evaluation.llm_judge import LLMJudge, DatasetEvaluator
from clients.vllm_client import VLLMClient

judge = LLMJudge(api_url="http://localhost:8000")
client = VLLMClient(api_url="http://localhost:8001")
evaluator = DatasetEvaluator(judge, client)

conversations = evaluator.load_data("test.json")

import asyncio
results = asyncio.run(evaluator.evaluate_dataset(
    conversations,
    sample_fraction=0.1,
    seed=42
))
```

## Requirements

### System Requirements

- Python 3.9+
- CUDA-capable GPU (for training)
- 16GB+ GPU memory recommended
- 32GB+ RAM for large datasets

### Python Dependencies

**Core dependencies** (installed via `pip install -r requirements.txt`):
```bash
pip install -r requirements.txt
```

**Additional dependencies for specific stages:**

| Stage | Additional Packages | Install Command |
|-------|---------------------|-----------------|
| Training | PyTorch, Transformers | `pip install torch transformers sentence-transformers` |
| Evaluation | LangChain | `pip install langchain-ollama langchain-openai` |

> **Note:** The core pipeline (ingestion, augmentation, data preparation) works without the heavy ML dependencies. Install them only when needed.

### External Services

- **Qdrant**: Vector database for embeddings
  ```bash
  docker run -d -p 6333:6333 qdrant/qdrant
  ```
- **Ollama**: Local embedding model (nomic-embed-text)
  ```bash
  ollama pull nomic-embed-text
  ```
- **vLLM**: (Optional) Fast inference server for evaluation

### API Keys

- Anthropic Claude API (for augmentation)
- Perplexity API (optional, for reasoning generation)

## Troubleshooting

### Common Issues

**Missing environment variables:**
```bash
# Check if .env is loaded
python -c "from config.settings import QDRANT_URL; print(QDRANT_URL)"
```

**Qdrant connection failed:**
```bash
# Test connection
curl http://localhost:6333/collections
```

**Ollama embeddings fail:**
```bash
# Ensure model is pulled
ollama pull nomic-embed-text

# Test embedding
curl http://localhost:11434/api/embeddings \
    -d '{"model": "nomic-embed-text", "prompt": "test"}'
```

**Out of memory during training:**
```bash
# Reduce batch size and increase gradient accumulation
python train_reranker.py --batch-size 2 --grad-accum 32
```

## Example: Setting Up for a New Domain

Here's a complete example of setting up the pipeline for a new domain (e.g., Customer Support):

```bash
# 1. Configure environment
cat > .env << EOF
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=your_key
ANTHROPIC_API_KEY=sk-ant-your-key
DOMAIN_NAME=Customer Support
DEFAULT_COLLECTION=support_data
TESTCASES_COLLECTION=support_testcases
EMBEDDING_MODEL=nomic-embed-text
EOF

# 2. Start services
docker run -d -p 6333:6333 qdrant/qdrant
ollama pull nomic-embed-text

# 3. Convert your data
python -m ingestion.conversation_loader \
    -i support_tickets.xlsx \
    -o conversations.json \
    -m "Support"

# 4. Embed and store
python -m ingestion.embedder \
    --input conversations.json \
    --collection support_data

# 5. Augment data
python -c "
from augmentation.augmentor import run_augmentation
import asyncio
asyncio.run(run_augmentation('Support', 'support_testcases', 'output'))
"

# 6. Prepare for training
python scripts/prepare_training_data.py \
    -i output/augmented_testcases.json \
    -o data/training

# 7. Train model
python train_reranker.py \
    --json data/training/train/triplets.json \
    --output models/support_reranker

# 8. Evaluate
python -m evaluation.reranker_metrics
```

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]
