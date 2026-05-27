import pydantic
from typing import Optional


class Paper(pydantic.BaseModel):
    id: str
    title: str
    abstract: str
    year: Optional[int] = None
    authors: list[str] = []
    source: str = "arxiv"


class IngestInput(pydantic.BaseModel):
    papers: list[Paper]
    source_id: str = "arxiv"


class IngestResult(pydantic.BaseModel):
    ingested: int
    skipped: int = 0


class SearchResult(pydantic.BaseModel):
    papers: list[Paper]
    contexts: list[str]
    sources: list[str]


class QueryResult(pydantic.BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int
    gaps: list[str] = []


class GapDetectionResult(pydantic.BaseModel):
    gaps: list[str]
    based_on_papers: list[str]


class QueryRequest(pydantic.BaseModel):
    question: str
    top_k: int = 5
    detect_gaps: bool = True


class IngestRequest(pydantic.BaseModel):
    query: str = "large language model AI"
    max_results: int = 500
