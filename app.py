from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.agent import SwiggyCareAgent
from src.tools import tool_classify_ticket, tool_search_policy

app = FastAPI(
    title="Swiggy Care Copilot API",
    description="End-to-end support copilot combining ticket classification, policy RAG, and refund-risk prediction.",
    version="1.0.0",
)

agent = SwiggyCareAgent()


class TicketRequest(BaseModel):
    text: str = Field(..., min_length=3, examples=["My order ORD000010 is delayed by 55 minutes and I want a refund."])


class PolicyRequest(BaseModel):
    query: str = Field(..., min_length=3, examples=["When is a customer eligible for a refund on a late delivery?"])
    top_k: int = Field(default=2, ge=1, le=5)


@app.get("/health")
def health():
    return {"status": "ok", "service": "swiggy-care-copilot"}


@app.post("/classify")
def classify(req: TicketRequest):
    return tool_classify_ticket(req.text)


@app.post("/policy")
def policy(req: PolicyRequest):
    return tool_search_policy(req.query, top_k=req.top_k)


@app.post("/chat")
def chat(req: TicketRequest):
    return agent.handle_message(req.text)