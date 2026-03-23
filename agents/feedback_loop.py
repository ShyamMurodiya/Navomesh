"""
Feedback Loop: Stores user corrections (👎) into ChromaDB to improve future RAG responses.
Positive feedback (👍) is logged; negative feedback triggers ChromaDB re-ingestion.
"""
from __future__ import annotations
import os
import json
import uuid
import csv
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv

from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from utils.embeddings import get_embedding_function

load_dotenv()

CHROMA_DIR  = os.getenv("CHROMA_PERSIST_DIRECTORY", "./vectordb")
FEEDBACK_CSV = "./data/feedback_log.csv"
COLLECTION   = "maintenance_logs"
FEEDBACK_COLLECTION = "feedback_corrections"


def _init_feedback_csv():
    """Create feedback CSV if it doesn't exist."""
    if not os.path.exists(FEEDBACK_CSV):
        with open(FEEDBACK_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "feedback_id", "timestamp", "machine_id", "query",
                "original_prediction", "user_correction",
                "feedback_type", "stored_in_chroma"
            ])


def store_positive_feedback(
    machine_id: str,
    query: str,
    prediction: str,
) -> str:
    """Log a 👍 thumbs-up to the feedback CSV."""
    _init_feedback_csv()
    fid = f"FB-{uuid.uuid4().hex[:8].upper()}"
    row = [
        fid,
        datetime.now().isoformat(),
        machine_id,
        query,
        prediction,
        "",         # no correction needed
        "positive",
        "No",
    ]
    with open(FEEDBACK_CSV, "a", newline="") as f:
        csv.writer(f).writerow(row)
    return fid


def store_negative_feedback(
    machine_id: str,
    query: str,
    original_prediction: str,
    user_correction: str,
) -> str:
    """
    Store a 👎 thumbs-down + user correction into ChromaDB and feedback CSV.
    The correction document is added to the feedback_corrections collection
    so future RAG queries can retrieve the correct answer.
    """
    _init_feedback_csv()
    fid = f"FB-{uuid.uuid4().hex[:8].upper()}"

    # Build correction document
    correction_text = (
        f"[HUMAN CORRECTION] Machine: {machine_id} | "
        f"Query: '{query}' | "
        f"Original AI prediction: '{original_prediction}' | "
        f"Correct answer: '{user_correction}' | "
        f"Date: {datetime.now().isoformat()}"
    )

    doc = Document(
        page_content=correction_text,
        metadata={
            "feedback_id": fid,
            "machine_id": machine_id,
            "type": "human_correction",
            "timestamp": datetime.now().isoformat(),
        }
    )

    # Store in ChromaDB feedback collection
    try:
        ef = get_embedding_function()
        vs = Chroma(
            collection_name=FEEDBACK_COLLECTION,
            embedding_function=ef,
            persist_directory=CHROMA_DIR,
        )
        vs.add_documents([doc])
        stored = "Yes"
    except Exception:
        stored = "Failed"

    # Log to CSV
    row = [
        fid,
        datetime.now().isoformat(),
        machine_id,
        query,
        original_prediction,
        user_correction,
        "negative",
        stored,
    ]
    with open(FEEDBACK_CSV, "a", newline="") as f:
        csv.writer(f).writerow(row)

    return fid


def get_feedback_summary() -> dict:
    """Return basic stats from the feedback CSV."""
    _init_feedback_csv()
    positive = 0
    negative = 0
    try:
        with open(FEEDBACK_CSV, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["feedback_type"] == "positive":
                    positive += 1
                else:
                    negative += 1
    except Exception:
        pass

    total = positive + negative
    accuracy = round((positive / total) * 100, 1) if total > 0 else 0.0
    return {
        "total_feedbacks": total,
        "positive":        positive,
        "negative":        negative,
        "accuracy_pct":    accuracy,
    }
