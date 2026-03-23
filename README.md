# GenAI Predictive Maintenance Agent

> 🏭 A production-quality, **100% offline-first** AI-powered factory maintenance intelligence platform.

---

## 📋 Features

| Feature | Description |
|---|---|
| 🗺️ Factory Heatmap | Color-coded grid (Green/Amber/Red) with machine drill-down |
| 🤖 RAG Intelligence | LangChain + ChromaDB + Ollama LLM with JSON predictions |
| 🎙️ Voice Input | Whisper transcription (offline) |
| 📊 Risk Scheduler | Composite 6-factor risk scoring + prioritized schedule |
| 💰 Budget Optimizer | Greedy knapsack: best repairs within ₹ budget |
| 📋 Work Orders | Machine-type-specific tools, safety steps, technician assignment |
| 🔩 Inventory Alerts | Low/critical stock detection with reorder cost calculation |
| ⚡ Energy & Carbon | kWh waste + CO₂ scorer (Indian CEA 2023 emission factor) |
| 📄 Shift Report PDF | Downloadable PDF with alerts, machine status, work orders |
| 🔄 Feedback Loop | 👍/👎 corrections stored to ChromaDB for self-learning |
| 🌐 Multilingual | English / Hindi toggle |
| 🧊 Cold Start | Fallback to similar machine-type data if no logs exist |

---

## ⚙️ Tech Stack

- **LLM**: Ollama (`llama3.2:3b`) — 100% local
- **Framework**: LangChain (RetrievalQA)
- **Vector DB**: ChromaDB (persistent)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **UI**: Streamlit
- **Charts**: Plotly
- **Voice**: OpenAI Whisper (local)
- **PDF**: reportlab

---

## 🚀 Setup & Run

### 1. Install Ollama & pull model
```bash
# Install Ollama: https://ollama.ai
ollama pull llama3.2:3b
ollama serve
```

### 2. Create Python environment
```bash
cd Navomesh
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run ui/app.py
```

### 4. First run
1. Click **"🔄 Load & Embed Logs"** in the sidebar to initialize ChromaDB
2. Navigate to any page

---

## 📁 Project Structure

```
Navomesh/
├── data/
│   ├── maintenance_logs.csv     # 12 machines × 5 days sensor logs
│   └── inventory.csv            # 20 spare parts with stock levels
├── vectordb/                    # ChromaDB persistent storage
├── agents/
│   ├── rag_pipeline.py          # LangChain RAG with Ollama LLM
│   ├── scheduler.py             # Risk scoring & maintenance scheduler
│   ├── budget_optimizer.py      # Greedy knapsack optimizer
│   ├── work_order_generator.py  # Structured maintenance work orders
│   └── feedback_loop.py        # Self-learning feedback system
├── ui/
│   └── app.py                   # Main Streamlit application
├── utils/
│   ├── embeddings.py            # HuggingFace embedding wrapper
│   ├── energy_calculator.py     # kWh + CO₂ scorer
│   └── pdf_generator.py        # PDF report generator
├── .env                         # Configuration
├── requirements.txt
└── README.md
```

---

## 🔧 Configuration (`.env`)

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:3b
CHROMA_PERSIST_DIRECTORY=./vectordb
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

> **Note**: PyAudio requires system dependencies. On macOS: `brew install portaudio`
> On Ubuntu: `sudo apt-get install portaudio19-dev`
