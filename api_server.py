# api_server.py
import time
import threading
from typing import Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_runtime import ProductionRuntime

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: Optional[str] = None
    verbose: bool = False

class QueryResponse(BaseModel):
    session_id: str
    query: str
    answer: str
    intents: list[str] = []
    course_code: Optional[str] = None
    processing_time: float

class NewSessionResponse(BaseModel):
    session_id: str
    message: str

class HealthResponse(BaseModel):
    status: str
    runtime_initialized: bool
    uptime_seconds: float

class NewsItem(BaseModel):
    id: str
    title: str
    content: str
    date: str
    category: str

class NewsResponse(BaseModel):
    news: list[NewsItem]

app = FastAPI(
    title="Academic Syllabus RAG API",
    version="2.5.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

runtime: Optional[ProductionRuntime] = None
startup_time = 0.0

def initialize_runtime():
    global runtime
    runtime = ProductionRuntime(
        collection_name="academic_syllabi_v3",
        vector_path="./vector_db",
        structured_path="./structured_store",
        mapping_file="course_mappings.txt" if Path("course_mappings.txt").exists() else None
    )

@app.on_event("startup")
async def startup():
    global startup_time
    startup_time = time.time()
    t = threading.Thread(target=initialize_runtime)
    t.start()
    t.join(30)

    if runtime is None:
        raise RuntimeError("Runtime initialization failed")

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    if runtime is None:
        raise HTTPException(503, "Runtime not initialized")

    result = runtime.query(
        query_text=req.query,
        session_id=req.session_id,
        verbose=req.verbose
    )
    
    return QueryResponse(
        session_id=result.get("session_id", ""),
        query=result.get("query", req.query),
        answer=result.get("answer", ""),
        intents=result.get("intents", []),
        course_code=result.get("course_code"),
        processing_time=result.get("processing_time", 0.0)
    )

@app.post("/session/new", response_model=NewSessionResponse)
async def new_session():
    if runtime is None:
        raise HTTPException(503, "Runtime not initialized")
    
    session = runtime.session_manager.create_session()
    return NewSessionResponse(
        session_id=session.session_id,
        message="Session created"
    )

@app.get("/news", response_model=NewsResponse)
async def get_news():
    mock_news = [
        NewsItem(
            id="1",
            title="Exam Schedule Released",
            content="The final exam schedule for Semester 6 has been released. Check the academic portal.",
            date="2024-02-09",
            category="Academic"
        ),
        NewsItem(
            id="2",
            title="Tech Fest 2024",
            content="Annual tech fest registration is now open. Participate in coding competitions and workshops.",
            date="2024-02-08",
            category="Events"
        ),
        NewsItem(
            id="3",
            title="Library Extended Hours",
            content="Library will remain open until 11 PM during exam weeks.",
            date="2024-02-07",
            category="Facilities"
        )
    ]
    
    return NewsResponse(news=mock_news)

@app.get("/health", response_model=HealthResponse)
async def health():
    uptime = time.time() - startup_time
    return HealthResponse(
        status="healthy" if runtime else "initializing",
        runtime_initialized=runtime is not None,
        uptime_seconds=round(uptime, 2)
    )

@app.get("/")
async def root():
    return {
        "name": "Academic Syllabus RAG API",
        "version": "2.5.0",
        "status": "running"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=True)