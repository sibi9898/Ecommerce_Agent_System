from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from crew_engine import run_ecommerce_crew
from guardrails import validate_user_input
from tools import (
    CART_FILE,
    FAQ_FILE,
    ORDERS_FILE,
    PRODUCTS_FILE,
    extract_docx_text,
    initialize_sample_data,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_sample_data()
    yield


app = FastAPI(title="E-Commerce Multi-Agent Support API", lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    response: str


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest):
    is_safe, clean_or_err = validate_user_input(payload.query)
    if not is_safe:
        raise HTTPException(status_code=400, detail=clean_or_err)

    initialize_sample_data()
    try:
        answer = run_ecommerce_crew(clean_or_err)
        return ChatResponse(response=answer)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/state")
def get_store_state():
    initialize_sample_data()
    return {
        "products": pd.read_excel(PRODUCTS_FILE).fillna("").to_dict(orient="records") if PRODUCTS_FILE.exists() else [],
        "cart": pd.read_excel(CART_FILE).fillna("").to_dict(orient="records") if CART_FILE.exists() else [],
        "orders": pd.read_excel(ORDERS_FILE).fillna("").to_dict(orient="records") if ORDERS_FILE.exists() else [],
        "faq": extract_docx_text(FAQ_FILE) if FAQ_FILE.exists() else "FAQ_Document.docx not found in data/.",
    }