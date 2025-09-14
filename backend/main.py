# main.py
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from backend.data_processing import load_and_clean_data
from backend.agents import PortfolioAgent, FraudDetectionAgent, NarrativeAgent
from backend.rag_setup import load_rag_documents, add_docs_with_ids, qa_chain, vectorstore

# App init
app = FastAPI(title="SuperMate MVP")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load & clean data
DATA_CSV = "data/mufg.csv"
df = load_and_clean_data(DATA_CSV)

user_context = {
    "portfolio": float(df['Current_Savings'].sum()) if 'Current_Savings' in df.columns else 0.0,
    "risk_tolerance": 0.5,
    "transactions": df[['Transaction_Amount']] if 'Transaction_Amount' in df.columns else df
}

# Load RAG docs into Milvus (if empty)
chunks = load_rag_documents(DATA_CSV)
add_docs_with_ids(vectorstore, chunks, start_id=1)

# Init agents
portfolio_agent = PortfolioAgent()
fraud_agent = FraudDetectionAgent()
narrative_agent = NarrativeAgent()

# Simple keyword router
def keyword_router(q: str):
    ql = q.lower()
    if any(k in ql for k in ["portfolio","retirement","savings","projection","returns","contribution","pension"]):
        return "portfolio"
    if any(k in ql for k in ["fraud","suspicious","unauthorized","anomaly","chargeback","scam"]):
        return "fraud"
    if any(k in ql for k in ["story","narrative","future-self","imagine","what if","scenario"]):
        return "narrative"
    return "rag"

class Query(BaseModel):
    question: str

@app.post("/chat")
async def chat(q: Query):
    route = keyword_router(q.question)
    if route == "portfolio":
        proj = portfolio_agent.run(user_context["portfolio"], user_context["risk_tolerance"])
        narrative = narrative_agent.run(proj)
        return {"answer": narrative}
    elif route == "fraud":
        return {"answer": fraud_agent.run(user_context["transactions"])}
    elif route == "narrative":
        return {"answer": narrative_agent.run('placeholder projection')}
    else:
        # RAG fallback
        answer = qa_chain.run(q.question)
        return {"answer": answer}

# n8n-friendly webhook endpoint (n8n can forward to /chat or call /chat then add logging/actions)
@app.post("/webhook/chat")
async def chat_webhook(payload: dict):
    question = payload.get("question") or payload.get("text") or payload.get("message")
    if not question:
        return {"error": "no question provided"}
    res = await chat(Query(question=question))
    # example: you could add DB logging or Slack here (done in n8n normally)
    return res

# small static UI to test quickly
@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <!doctype html>
    <html>
    <head><meta charset="utf-8"/><title>SuperMate RAG Chat</title></head>
    <body style="font-family:Arial,Helvetica,sans-serif;max-width:900px;margin:2rem auto">
      <h2>SuperMate RAG Chat (Prototype)</h2>
      <textarea id="q" rows="4" style="width:100%"></textarea><br/>
      <button onclick="send()">Ask</button>
      <div id="resp" style="white-space:pre-wrap;margin-top:1rem;border:1px solid #ddd;padding:1rem;border-radius:8px;background:#fafafa;min-height:120px"></div>
      <script>
        async function send(){
          const q = document.getElementById('q').value;
          document.getElementById('resp').textContent = '...';
          const res = await fetch('/chat', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question:q})});
          const j = await res.json();
          document.getElementById('resp').textContent = JSON.stringify(j, null, 2);
        }
      </script>
    </body>
    </html>
    """

# Run with:
# uvicorn main:app --reload --port 8000
