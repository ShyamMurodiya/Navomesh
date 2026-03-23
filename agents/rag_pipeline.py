"""
RAG Pipeline: LangChain + ChromaDB + Ollama LLM
Embeds machine logs, retrieves relevant context, and generates structured JSON predictions.
"""
from __future__ import annotations
import os
import json
import re
import pandas as pd
from typing import Optional
from dotenv import load_dotenv

import chromadb
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document

from utils.embeddings import get_embedding_function

load_dotenv()

CHROMA_DIR   = os.getenv("CHROMA_PERSIST_DIRECTORY", "./vectordb")
OLLAMA_URL   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
COLLECTION   = "maintenance_logs"


# ── PROMPT TEMPLATES ──────────────────────────────────────────────────────────
PREDICTION_PROMPT_EN = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert industrial maintenance AI assistant.
Based on the machine sensor data and maintenance logs below, answer the question.
Always respond in valid JSON format only.

Context:
{context}

Question: {question}

Respond ONLY with this JSON structure:
{{
  "prediction": "brief failure prediction or status",
  "confidence": "XX%",
  "reason": "detailed reasoning based on sensor data",
  "recommended_action": "specific maintenance action",
  "urgency": "Immediate / Within 24h / This Week / Routine"
}}
"""
)

PREDICTION_PROMPT_HI = PromptTemplate(
    input_variables=["context", "question"],
    template="""आप एक विशेषज्ञ औद्योगिक रखरखाव AI सहायक हैं।
नीचे दिए गए मशीन सेंसर डेटा और रखरखाव लॉग के आधार पर प्रश्न का उत्तर दें।
हमेशा केवल वैध JSON प्रारूप में उत्तर दें।

संदर्भ:
{context}

प्रश्न: {question}

केवल इस JSON संरचना में उत्तर दें:
{{
  "prediction": "संक्षिप्त विफलता भविष्यवाणी या स्थिति",
  "confidence": "XX%",
  "reason": "सेंसर डेटा के आधार पर विस्तृत कारण",
  "recommended_action": "विशिष्ट रखरखाव कार्य",
  "urgency": "तत्काल / 24 घंटे में / इस सप्ताह / नियमित"
}}
"""
)


def _build_vectorstore(persist_dir: str) -> Chroma:
    ef = get_embedding_function()
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=ef,
        persist_directory=persist_dir,
    )


def ingest_logs(csv_path: str = "./data/maintenance_logs.csv") -> int:
    """
    Read maintenance CSV, convert rows to Documents, embed and store in ChromaDB.
    Returns number of documents ingested.
    """
    df = pd.read_csv(csv_path)
    ef = get_embedding_function()

    docs: list[Document] = []
    for _, row in df.iterrows():
        content = (
            f"Machine ID: {row['machine_id']}, Name: {row['machine_name']}, "
            f"Type: {row['machine_type']}, Location: {row['location']}, "
            f"Air Temp: {row['air_temperature_k']}K, "
            f"Process Temp: {row['process_temperature_k']}K, "
            f"RPM: {row['rotational_speed_rpm']}, Torque: {row['torque_nm']}Nm, "
            f"Tool Wear: {row['tool_wear_min']}min, "
            f"Failure: {row['failure_type']}, Risk: {row['risk_level']}, "
            f"Operating Hours: {row['operating_hours']}, "
            f"Vibration: {row['vibration_mms']}mm/s, Power: {row['power_kw']}kW, "
            f"Timestamp: {row['timestamp']}"
        )
        doc = Document(
            page_content=content,
            metadata={
                "machine_id": str(row["machine_id"]),
                "machine_name": str(row["machine_name"]),
                "risk_level": str(row["risk_level"]),
                "failure_type": str(row["failure_type"]),
                "timestamp": str(row["timestamp"]),
            }
        )
        docs.append(doc)

    vs = Chroma(
        collection_name=COLLECTION,
        embedding_function=ef,
        persist_directory=CHROMA_DIR,
    )
    vs.add_documents(docs)
    return len(docs)


def get_retriever(k: int = 5):
    """Return a retriever from the persisted ChromaDB vector store."""
    vs = _build_vectorstore(CHROMA_DIR)
    return vs.as_retriever(search_kwargs={"k": k})


def _cold_start_fallback(machine_type: str, retriever) -> str:
    """
    Cold-start handler: if no logs for a specific machine,
    retrieve similar-type machine data.
    """
    fallback_query = f"machine type {machine_type} maintenance logs sensor data"
    docs = retriever.get_relevant_documents(fallback_query)
    return "\n".join([d.page_content for d in docs[:3]])


def query_rag(
    question: str,
    machine_id: Optional[str] = None,
    language: str = "English",
) -> dict:
    """
    Main RAG query function.
    Args:
        question: Natural language question from user
        machine_id: Optional machine ID to focus context
        language: 'English' or 'Hindi'
    Returns:
        Parsed JSON dict with prediction, confidence, reason, etc.
    """
    try:
        llm = Ollama(base_url=OLLAMA_URL, model=OLLAMA_MODEL, temperature=0.1)
        retriever = get_retriever(k=5)

        # If machine_id given, prepend it to question for targeted retrieval
        focused_query = f"Machine {machine_id}: {question}" if machine_id else question

        prompt = PREDICTION_PROMPT_HI if language == "Hindi" else PREDICTION_PROMPT_EN

        chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True,
        )

        result = chain.invoke({"query": focused_query})
        answer = result.get("result", "{}")

        # Extract JSON from the response
        json_match = re.search(r'\{[\s\S]*\}', answer)
        if json_match:
            parsed = json.loads(json_match.group())
        else:
            parsed = {
                "prediction": answer,
                "confidence": "N/A",
                "reason": "Could not parse structured response.",
                "recommended_action": "Manual inspection recommended.",
                "urgency": "Routine",
            }

        parsed["source_docs"] = len(result.get("source_documents", []))
        return parsed

    except Exception as e:
        return {
            "prediction": "LLM unavailable",
            "confidence": "0%",
            "reason": f"Error: {str(e)}. Ensure Ollama is running locally.",
            "recommended_action": "Start Ollama service: ollama serve",
            "urgency": "Check System",
            "source_docs": 0,
        }
