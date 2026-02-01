#!/usr/bin/env python3
"""
LLM Fine-tuning Pipeline Orchestrator

A simple orchestrator that runs the end-to-end pipeline stages in sequence.
Each stage can be run independently or as part of the full pipeline.

Usage:
    # Run full pipeline
    python run_pipeline.py --all

    # Run specific stages
    python run_pipeline.py --stage ingest
    python run_pipeline.py --stage augment
    python run_pipeline.py --stage prepare
    python run_pipeline.py --stage train
    python run_pipeline.py --stage evaluate

    # Run from a specific stage onwards
    python run_pipeline.py --from augment

    # Dry run (show commands without executing)
    python run_pipeline.py --all --dry-run
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Dict, Any


# Pipeline stage definitions
STAGES = {
    "ingest": {
        "name": "Data Ingestion",
        "description": "Extract conversations from Excel/JSON/CSV sources",
        "scripts": [
            ("python -m ingestion.conversation_loader --help", "Show conversion options"),
        ],
        "outputs": [
            "conversations.json",
        ],
        "note": "Use: python -m ingestion.conversation_loader -i data.xlsx -o conversations.json"
    },
    "embed": {
        "name": "Embedding & Storage",
        "description": "Embed documents and store in Qdrant",
        "scripts": [
            ("python -m ingestion.embedder --help", "Show embedder options"),
        ],
        "requires_env": ["QDRANT_URL", "QDRANT_API_KEY"],
        "note": "Requires Qdrant server and Ollama running. Use: python -m ingestion.embedder -i data.json -c collection_name"
    },
    "augment": {
        "name": "Data Augmentation",
        "description": "Generate synthetic training data with variations",
        "scripts": [
            ("python -c \"from augmentation.augmentor import run_augmentation; import asyncio; asyncio.run(run_augmentation('default', 'testcases', 'augmentation_output'))\"", "Run augmentation"),
        ],
        "requires_env": ["ANTHROPIC_API_KEY", "QDRANT_URL"],
        "outputs": ["augmentation_output/augmented_testcases.json"],
        "note": "Requires Claude API key and Qdrant with test cases"
    },
    "synthetic": {
        "name": "Synthetic Data Generation",
        "description": "Generate Q&A pairs from guides/documents",
        "scripts": [
            ("training_guides_sft.py", "Generate SFT data from guides"),
        ],
        "requires_env": ["ANTHROPIC_API_KEY", "QDRANT_URL"],
        "note": "Requires Claude API key and Qdrant with documents"
    },
    "prepare": {
        "name": "Prepare Training Data",
        "description": "Convert JSON conversations to TSV training format",
        "scripts": [
            ("scripts/prepare_training_data.py --input augmented_testcases.json --output data/training", "Convert to training format"),
        ],
        "outputs": [
            "data/training/train/queries.tsv",
            "data/training/train/collection.tsv",
            "data/training/train/qrels.tsv",
            "data/training/train/triplets.tsv",
        ]
    },
    "train": {
        "name": "Model Training",
        "description": "Train Longformer reranker model",
        "scripts": [
            ("train_reranker.py --json data/training/train/triplets.json --output models/reranker", "Train reranker"),
        ],
        "requires_gpu": True,
        "note": "Requires GPU with sufficient memory (16GB+ recommended)"
    },
    "evaluate": {
        "name": "Evaluation",
        "description": "Evaluate model performance",
        "scripts": [
            ("python -m evaluation.retriever_metrics", "Evaluate retriever (BLEU, ROUGE, Recall@k)"),
            ("python -m evaluation.reranker_metrics", "Evaluate reranker (LLM-based)"),
        ],
        "requires_env": ["QDRANT_URL"],
        "note": "Also available: python -m evaluation.colbert_metrics for ColBERT evaluation"
    }
}

STAGE_ORDER = ["ingest", "embed", "augment", "synthetic", "prepare", "train", "evaluate"]


class PipelineRunner:
    """Orchestrates the pipeline execution."""

    def __init__(self, dry_run: bool = False, verbose: bool = True):
        self.dry_run = dry_run
        self.verbose = verbose
        self.root_dir = Path(__file__).parent.absolute()
        self.log_file = self.root_dir / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    def log(self, message: str, level: str = "INFO"):
        """Log a message to console and file."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[{timestamp}] [{level}] {message}"

        if self.verbose or level == "ERROR":
            print(formatted)

        if not self.dry_run:
            with open(self.log_file, "a") as f:
                f.write(formatted + "\n")

    def check_env_vars(self, required: List[str]) -> bool:
        """Check if required environment variables are set."""
        missing = [var for var in required if not os.getenv(var)]
        if missing:
            self.log(f"Missing environment variables: {', '.join(missing)}", "WARNING")
            return False
        return True

    def run_command(self, command: str, description: str) -> bool:
        """Run a shell command."""
        self.log(f"Running: {description}")
        self.log(f"  Command: {command}")

        if self.dry_run:
            self.log("  [DRY RUN] Skipping execution")
            return True

        try:
            # Determine if this is a python script or a shell command
            if command.startswith("python "):
                full_command = command
            elif command.endswith(".py"):
                full_command = f"python {command}"
            else:
                full_command = command

            result = subprocess.run(
                full_command,
                shell=True,
                cwd=self.root_dir,
                capture_output=True,
                text=True
            )

            if result.returncode != 0:
                self.log(f"  Command failed with code {result.returncode}", "ERROR")
                if result.stderr:
                    self.log(f"  stderr: {result.stderr[:500]}", "ERROR")
                return False

            self.log("  Completed successfully")
            return True

        except Exception as e:
            self.log(f"  Exception: {str(e)}", "ERROR")
            return False

    def run_stage(self, stage_name: str) -> bool:
        """Run a single pipeline stage."""
        if stage_name not in STAGES:
            self.log(f"Unknown stage: {stage_name}", "ERROR")
            return False

        stage = STAGES[stage_name]
        self.log(f"\n{'='*60}")
        self.log(f"STAGE: {stage['name']}")
        self.log(f"Description: {stage['description']}")
        self.log(f"{'='*60}")

        # Check requirements
        if "requires_env" in stage:
            if not self.check_env_vars(stage["requires_env"]):
                self.log("Skipping stage due to missing environment variables", "WARNING")
                return False

        if stage.get("requires_gpu"):
            self.log("Note: This stage requires GPU", "INFO")

        if "note" in stage:
            self.log(f"Note: {stage['note']}", "INFO")

        # Run scripts
        success = True
        for script_info in stage["scripts"]:
            if isinstance(script_info, tuple):
                script, description = script_info
            else:
                script = script_info
                description = script

            if not self.run_command(script, description):
                success = False
                if not self.dry_run:
                    self.log(f"Stage {stage_name} failed", "ERROR")
                    return False

        # Check outputs
        if "outputs" in stage and not self.dry_run:
            for output in stage["outputs"]:
                output_path = self.root_dir / output
                if output_path.exists():
                    self.log(f"  Output created: {output}")
                else:
                    self.log(f"  Expected output missing: {output}", "WARNING")

        return success

    def run_stages(self, stages: List[str]) -> bool:
        """Run multiple stages in order."""
        self.log(f"Starting pipeline with stages: {', '.join(stages)}")
        self.log(f"Log file: {self.log_file}")

        for stage in stages:
            if not self.run_stage(stage):
                self.log(f"Pipeline stopped at stage: {stage}", "ERROR")
                return False

        self.log("\nPipeline completed successfully!")
        return True


def main():
    parser = argparse.ArgumentParser(
        description="LLM Fine-tuning Pipeline Orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Stages available:
  ingest     - Extract conversations from Excel/JSON sources
  embed      - Embed documents and store in Qdrant
  augment    - Generate synthetic training data with variations
  synthetic  - Generate Q&A pairs from user guides
  prepare    - Convert JSON conversations to TSV training format
  train      - Train Longformer reranker model
  evaluate   - Evaluate model performance

Examples:
  python run_pipeline.py --all              # Run all stages
  python run_pipeline.py --stage prepare    # Run single stage
  python run_pipeline.py --from augment     # Run from augment onwards
  python run_pipeline.py --list             # List all stages
        """
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all pipeline stages"
    )
    parser.add_argument(
        "--stage", "-s",
        type=str,
        choices=STAGE_ORDER,
        help="Run a specific stage"
    )
    parser.add_argument(
        "--from",
        dest="from_stage",
        type=str,
        choices=STAGE_ORDER,
        help="Run from a specific stage onwards"
    )
    parser.add_argument(
        "--to",
        dest="to_stage",
        type=str,
        choices=STAGE_ORDER,
        help="Run up to a specific stage (inclusive)"
    )
    parser.add_argument(
        "--stages",
        type=str,
        nargs="+",
        choices=STAGE_ORDER,
        help="Run specific stages in order"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Reduce output verbosity"
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List all available stages"
    )

    args = parser.parse_args()

    # List stages
    if args.list:
        print("\nAvailable Pipeline Stages:")
        print("-" * 60)
        for i, stage_name in enumerate(STAGE_ORDER, 1):
            stage = STAGES[stage_name]
            print(f"\n{i}. {stage_name}: {stage['name']}")
            print(f"   {stage['description']}")
            if "requires_env" in stage:
                print(f"   Requires: {', '.join(stage['requires_env'])}")
            if stage.get("requires_gpu"):
                print("   Requires: GPU")
        return

    # Determine which stages to run
    stages_to_run = []

    if args.all:
        stages_to_run = STAGE_ORDER.copy()
    elif args.stage:
        stages_to_run = [args.stage]
    elif args.stages:
        stages_to_run = args.stages
    elif args.from_stage:
        start_idx = STAGE_ORDER.index(args.from_stage)
        end_idx = len(STAGE_ORDER)
        if args.to_stage:
            end_idx = STAGE_ORDER.index(args.to_stage) + 1
        stages_to_run = STAGE_ORDER[start_idx:end_idx]
    else:
        parser.print_help()
        return

    # Run pipeline
    runner = PipelineRunner(
        dry_run=args.dry_run,
        verbose=not args.quiet
    )

    success = runner.run_stages(stages_to_run)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
