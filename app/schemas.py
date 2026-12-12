from typing import List, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: Optional[int] = Field(None, ge=1, le=20)
    documents: Optional[List[str]] = Field(
        None, description="Restrict retrieval to these document names"
    )


class Citation(BaseModel):
    id: int
    document: str
    page: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    citations: List[Citation]   # passages the answer actually cites
    retrieved: List[Citation]   # everything retrieved (what the LLM saw)


class UploadResponse(BaseModel):
    document: str
    chunks: int


class DocumentInfo(BaseModel):
    name: str
    chunks: int
