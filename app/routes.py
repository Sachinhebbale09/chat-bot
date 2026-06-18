from __future__ import annotations

import re
from fastapi import APIRouter, HTTPException, Depends, Header, UploadFile, File
from pydantic import BaseModel, Field, validator

from rag.generator import generate_answer
from rag.loader import SUPPORTED_EXTENSIONS
from rag.service import KnowledgeBaseService
from utils.config import settings
from utils.logger import logger

router = APIRouter()
_kb_service = None

def get_kb_service():
    global _kb_service
    if _kb_service is None:
        _kb_service = KnowledgeBaseService()
    return _kb_service


def verify_auth(x_api_key: str | None = Header(None)) -> None:
    if not settings.API_SECRET_KEY:
        return
    if x_api_key != settings.API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized.")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    
    @validator('query')
    def sanitize_query(cls, v):
        # Remove potentially dangerous characters
        if not v or not v.strip():
            raise ValueError("Query cannot be empty")
        # Basic sanitization - remove null bytes and control characters
        v = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', v)
        # Trim whitespace
        v = v.strip()
        if len(v) < 1:
            raise ValueError("Query cannot be empty after sanitization")
        return v


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict] = []
    suggestions: list[str] = []


class UploadResponse(BaseModel):
    status: str
    file_name: str
    title: str = ""
    chunks_created: int = 0


@router.get("/health")
def health_check() -> dict:
    """Health check endpoint with detailed status."""
    try:
        service = get_kb_service()
        health = service.health()
        
        # Add additional health information
        health.update({
            "version": "1.0.0",
            "status": "healthy" if health.get("status") != "degraded" else "degraded",
            "timestamp": None  # Will be set by middleware
        })
        
        return health
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "documents": 0,
            "chunks": 0,
            "embeddings": 0,
            "version": "1.0.0",
            "timestamp": None
        }


@router.post("/upload", response_model=UploadResponse, dependencies=[Depends(verify_auth)])
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="File name is required.")

    ext = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    try:
        content = await file.read()
        result = get_kb_service().upload_document(file_name=file.filename, content=content)
        return UploadResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Upload failed: %s", e)
        raise HTTPException(status_code=500, detail="Document upload failed.")


@router.post("/upload/batch", dependencies=[Depends(verify_auth)])
async def upload_documents_batch(files: list[UploadFile] = File(...)):
    """Upload multiple documents at once."""
    results = []
    
    for file in files:
        if not file.filename:
            results.append({"file_name": "unknown", "status": "error", "error": "File name is required."})
            continue
        
        ext = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
        if ext not in SUPPORTED_EXTENSIONS:
            results.append({"file_name": file.filename, "status": "error", "error": f"Unsupported file type. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}"})
            continue
        
        try:
            content = await file.read()
            result = get_kb_service().upload_document(file_name=file.filename, content=content)
            results.append({"file_name": file.filename, "status": result.get("status", "indexed"), "chunks_created": result.get("chunks_created", 0)})
        except ValueError as e:
            results.append({"file_name": file.filename, "status": "error", "error": str(e)})
        except Exception as e:
            logger.exception("Upload failed for %s: %s", file.filename, e)
            results.append({"file_name": file.filename, "status": "error", "error": "Document upload failed."})
    
    return {"results": results, "total": len(results), "successful": sum(1 for r in results if r.get("status") != "error")}


@router.get("/documents", dependencies=[Depends(verify_auth)])
def list_documents() -> list[dict]:
    return get_kb_service().list_documents()


@router.delete("/documents/{file_name}", dependencies=[Depends(verify_auth)])
def delete_document(file_name: str) -> dict:
    try:
        return get_kb_service().delete_document(file_name)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Delete failed: %s", e)
        raise HTTPException(status_code=500, detail="Document deletion failed.")


@router.post("/query", response_model=QueryResponse, dependencies=[Depends(verify_auth)])
def query_knowledge_base(req: QueryRequest) -> QueryResponse:
    try:
        result = generate_answer(service=get_kb_service(), user_query=req.query.strip())
        return QueryResponse(
            answer=result["answer"],
            sources=result.get("sources", []),
            suggestions=result.get("suggestions", []),
        )
    except Exception as e:
        logger.exception("Query failed: %s", e)
        raise HTTPException(status_code=502, detail="Failed to process query.")
