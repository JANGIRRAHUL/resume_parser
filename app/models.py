"""
Data Models for Resume Parsing Service

Pydantic models for request/response validation and data transfer.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class ResumeStagedEvent(BaseModel):
    """Event payload for resume.staged events from Service Bus"""
    resume_metadata_id: str
    blob_url: str
    tenant_id: str
    source: str
    candidate_id: Optional[str] = None


class ParsedResumeData(BaseModel):
    """Structured resume data to be posted to Storage Service"""
    resumeMetadataId: str
    structuredJson: Dict[str, Any]
    skills: List[str]
    experienceYears: Optional[int] = None
    educationLevel: Optional[str] = None
    jobTitles: List[str]
    companies: List[str]
    parsingVersion: str
    fallbackUsed: bool = False


class ProcessingStatusUpdate(BaseModel):
    """Status update payload for resume processing"""
    status: str
    errorMessage: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: datetime
    service: str = "docling-parsing-service"
    version: str = "1.0.0"


class MetricsResponse(BaseModel):
    """Service metrics response"""
    total_tokens_used: int
    total_cost: float
    total_resumes_processed: int
    average_processing_time: float
    uptime_seconds: float


class DirectParseRequest(BaseModel):
    """Request model for direct parsing endpoint"""
    resume_metadata_id: str


class DirectParseResponse(BaseModel):
    """Response model for direct parsing endpoint"""
    success: bool
    resume_metadata_id: str
    data: Optional[ParsedResumeData] = None
    error: Optional[str] = None


class UploadResumeResponse(BaseModel):
    """Response model for file upload endpoint"""
    success: bool
    filename: str
    complete_profile: Optional[Dict[str, Any]] = None
    processing_time_seconds: Optional[float] = None
    extraction_cost_usd: Optional[float] = None
    tokens_used: Optional[int] = None
    error: Optional[str] = None
