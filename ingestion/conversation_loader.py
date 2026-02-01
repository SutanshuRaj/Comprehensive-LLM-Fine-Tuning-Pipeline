#!/usr/bin/env python3
"""
Flexible Conversation Loader

A generic loader for converting various data formats into the standard
conversation format used for LLM fine-tuning.

Supported input formats:
- Excel files with conversation columns
- JSON files with messages arrays
- CSV files with query/response columns

Output format:
{
    "messages": [
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
    ],
    "metadata": {...}
}

Usage:
    python -m ingestion.conversation_loader --input data.xlsx --output conversations.json
    python -m ingestion.conversation_loader --input data.csv --format csv --output conversations.json
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class ColumnMapping:
    """Mapping of column names in the source data."""
    role_column: str = "Role"
    content_column: str = "Response"
    # Optional metadata columns
    id_column: Optional[str] = "S.No"
    category_column: Optional[str] = None
    complexity_column: Optional[str] = "Complexity"
    type_column: Optional[str] = "Type"
    date_column: Optional[str] = "Date"
    # Additional metadata columns to extract
    extra_metadata: List[str] = field(default_factory=list)


@dataclass
class LoaderConfig:
    """Configuration for the conversation loader."""
    input_path: str
    output_path: str
    column_mapping: ColumnMapping = field(default_factory=ColumnMapping)
    module_name: str = "default"
    skip_sheets: List[str] = field(default_factory=list)
    # For CSV/JSON with simple Q&A format
    query_column: Optional[str] = None
    response_column: Optional[str] = None


class ConversationLoader:
    """
    Generic loader for converting data to conversation format.

    Supports Excel, CSV, and JSON input formats.
    """

    def __init__(self, config: LoaderConfig):
        self.config = config
        self.mapping = config.column_mapping

    def load(self) -> List[Dict]:
        """Load and convert data based on file extension."""
        path = Path(self.config.input_path)
        extension = path.suffix.lower()

        if extension in ['.xlsx', '.xls']:
            return self._load_excel()
        elif extension == '.csv':
            return self._load_csv()
        elif extension == '.json':
            return self._load_json()
        else:
            raise ValueError(f"Unsupported file format: {extension}")

    def _load_excel(self) -> List[Dict]:
        """Load conversations from Excel file with multiple sheets."""
        excel_data = pd.read_excel(self.config.input_path, sheet_name=None)
        conversations = []

        for sheet_name, df in excel_data.items():
            if sheet_name in self.config.skip_sheets:
                continue

            sheet_conversations = self._process_dataframe(df, sheet_name)
            conversations.extend(sheet_conversations)

        return conversations

    def _load_csv(self) -> List[Dict]:
        """Load conversations from CSV file."""
        df = pd.read_csv(self.config.input_path)

        # Check if it's a simple Q&A format
        if self.config.query_column and self.config.response_column:
            return self._process_qa_format(df)

        return self._process_dataframe(df)

    def _load_json(self) -> List[Dict]:
        """Load conversations from JSON file."""
        with open(self.config.input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # If already in conversation format, return as-is
        if isinstance(data, list) and data and 'messages' in data[0]:
            return data

        # If it's a list of Q&A pairs
        if isinstance(data, list) and data:
            first_item = data[0]
            if 'query' in first_item or 'question' in first_item:
                return self._convert_qa_list(data)

        return data

    def _process_dataframe(
        self,
        df: pd.DataFrame,
        sheet_name: str = "default"
    ) -> List[Dict]:
        """Process a DataFrame with role/content columns."""
        conversations = []
        current_messages = []
        current_metadata = {}
        role = "user"

        for idx, row in df.iterrows():
            # Check for empty row (conversation separator)
            role_val = row.get(self.mapping.role_column)
            content_val = row.get(self.mapping.content_column)

            if pd.isna(role_val) and pd.isna(content_val):
                if current_messages:
                    conversations.append({
                        "messages": current_messages,
                        "metadata": {
                            **current_metadata,
                            "sub_module": sheet_name,
                            "module": self.config.module_name
                        }
                    })
                    current_messages = []
                    current_metadata = {}
                continue

            if pd.isna(role_val) or pd.isna(content_val):
                continue

            # Extract metadata from first message of conversation
            if not current_messages:
                role = "user"
                current_metadata = self._extract_metadata(row)
            else:
                role = "assistant" if role == "user" else "user"

            current_messages.append({
                "role": role,
                "content": str(content_val).strip()
            })

        # Add remaining conversation
        if current_messages:
            conversations.append({
                "messages": current_messages,
                "metadata": {
                    **current_metadata,
                    "sub_module": sheet_name,
                    "module": self.config.module_name
                }
            })

        return conversations

    def _process_qa_format(self, df: pd.DataFrame) -> List[Dict]:
        """Process a DataFrame with query/response columns."""
        conversations = []

        query_col = self.config.query_column
        response_col = self.config.response_column

        for idx, row in df.iterrows():
            query = row.get(query_col)
            response = row.get(response_col)

            if pd.isna(query) or pd.isna(response):
                continue

            metadata = self._extract_metadata(row)
            metadata["module"] = self.config.module_name

            conversations.append({
                "messages": [
                    {"role": "user", "content": str(query).strip()},
                    {"role": "assistant", "content": str(response).strip()}
                ],
                "metadata": metadata
            })

        return conversations

    def _convert_qa_list(self, data: List[Dict]) -> List[Dict]:
        """Convert a list of Q&A dictionaries to conversation format."""
        conversations = []

        for item in data:
            query = item.get('query') or item.get('question') or item.get('q')
            response = item.get('response') or item.get('answer') or item.get('a')

            if not query or not response:
                continue

            # Extract any additional metadata
            metadata = {k: v for k, v in item.items()
                       if k not in ['query', 'question', 'q', 'response', 'answer', 'a']}
            metadata["module"] = self.config.module_name

            conversations.append({
                "messages": [
                    {"role": "user", "content": str(query).strip()},
                    {"role": "assistant", "content": str(response).strip()}
                ],
                "metadata": metadata
            })

        return conversations

    def _extract_metadata(self, row: pd.Series) -> Dict[str, Any]:
        """Extract metadata from a row."""
        metadata = {}

        # Standard metadata columns
        if self.mapping.id_column and not pd.isna(row.get(self.mapping.id_column)):
            metadata["id"] = row.get(self.mapping.id_column)
            if isinstance(metadata["id"], float):
                metadata["id"] = int(metadata["id"])

        if self.mapping.complexity_column and not pd.isna(row.get(self.mapping.complexity_column)):
            metadata["complexity"] = row.get(self.mapping.complexity_column)

        if self.mapping.type_column and not pd.isna(row.get(self.mapping.type_column)):
            metadata["type"] = row.get(self.mapping.type_column)

        if self.mapping.date_column and not pd.isna(row.get(self.mapping.date_column)):
            metadata["date"] = str(row.get(self.mapping.date_column))

        if self.mapping.category_column and not pd.isna(row.get(self.mapping.category_column)):
            metadata["category"] = row.get(self.mapping.category_column)

        # Extra metadata columns
        for col in self.mapping.extra_metadata:
            if col in row and not pd.isna(row.get(col)):
                metadata[col.lower().replace(" ", "_")] = row.get(col)

        return metadata

    def save(self, conversations: List[Dict]) -> None:
        """Save conversations to JSON file."""
        os.makedirs(os.path.dirname(self.config.output_path) or '.', exist_ok=True)

        with open(self.config.output_path, 'w', encoding='utf-8') as f:
            json.dump(conversations, f, ensure_ascii=False, indent=2)

    def run(self) -> List[Dict]:
        """Load data, convert to conversations, and save."""
        conversations = self.load()
        self.save(conversations)
        return conversations


def load_conversations(
    input_path: str,
    output_path: str = None,
    module_name: str = "default",
    query_column: str = None,
    response_column: str = None,
    **kwargs
) -> List[Dict]:
    """
    Convenience function to load conversations from a file.

    Args:
        input_path: Path to input file (Excel, CSV, or JSON)
        output_path: Path to save output JSON (optional)
        module_name: Name to use in metadata
        query_column: Column name for queries (for CSV Q&A format)
        response_column: Column name for responses (for CSV Q&A format)
        **kwargs: Additional column mapping options

    Returns:
        List of conversation dictionaries
    """
    mapping = ColumnMapping(**{k: v for k, v in kwargs.items()
                               if hasattr(ColumnMapping, k)})

    config = LoaderConfig(
        input_path=input_path,
        output_path=output_path or input_path.rsplit('.', 1)[0] + '_conversations.json',
        column_mapping=mapping,
        module_name=module_name,
        query_column=query_column,
        response_column=response_column
    )

    loader = ConversationLoader(config)
    return loader.run()


def main():
    parser = argparse.ArgumentParser(
        description="Convert various data formats to conversation format for LLM fine-tuning"
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input file path (Excel, CSV, or JSON)"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output JSON file path"
    )
    parser.add_argument(
        "--module", "-m",
        default="default",
        help="Module name for metadata"
    )
    parser.add_argument(
        "--format",
        choices=["auto", "excel", "csv", "json", "qa"],
        default="auto",
        help="Input format (auto-detected by default)"
    )
    parser.add_argument(
        "--query-column",
        help="Column name for queries (for Q&A format)"
    )
    parser.add_argument(
        "--response-column",
        help="Column name for responses (for Q&A format)"
    )
    parser.add_argument(
        "--role-column",
        default="Role",
        help="Column name for speaker role"
    )
    parser.add_argument(
        "--content-column",
        default="Response",
        help="Column name for message content"
    )
    parser.add_argument(
        "--skip-sheets",
        nargs="*",
        default=[],
        help="Sheet names to skip (for Excel files)"
    )

    args = parser.parse_args()

    # Determine output path
    output_path = args.output
    if not output_path:
        input_path = Path(args.input)
        output_path = str(input_path.parent / f"{input_path.stem}_conversations.json")

    # Create config
    mapping = ColumnMapping(
        role_column=args.role_column,
        content_column=args.content_column
    )

    config = LoaderConfig(
        input_path=args.input,
        output_path=output_path,
        column_mapping=mapping,
        module_name=args.module,
        skip_sheets=args.skip_sheets,
        query_column=args.query_column,
        response_column=args.response_column
    )

    # Run loader
    loader = ConversationLoader(config)

    try:
        conversations = loader.run()
        print(f"Successfully converted {len(conversations)} conversations")
        print(f"Output saved to: {output_path}")
    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
