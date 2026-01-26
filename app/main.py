"""
Resume Parsing Service - FastAPI Application

This service is responsible for parsing resumes using Docling, OCR, and Azure GPT-4o.
It subscribes to Azure Service Bus events, downloads resumes from Blob Storage,
parses them to extract structured data, and posts results to the Storage Service.

Architecture:
- FastAPI web server for health checks, metrics, and direct API
- Azure Service Bus subscriber for event-driven processing
- Integrated Docling + OCR + LLM pipeline for comprehensive parsing
- Azure Blob Storage client for file downloads
- HTTP client for API communication with Storage Service

Flow:
1. Receive 'resume.staged' event from Service Bus (or direct API call)
2. Download resume from Azure Blob Storage
3. Process with IntegratedResumeProcessor:
   - Docling for document conversion
   - OCR for header/contact extraction
   - Section header fixing
   - Markdown generation
4. Extract structured data with Azure GPT-4o:
   - Personal information
   - Work experience
   - Education
   - Skills
   - Projects
   - Certifications
5. POST parsed data to Storage Service
6. Storage Service updates status and emits 'resume.parsed' event

Author: QubitHire Team
Date: 2025
"""

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import logging
from datetime import datetime
import time
import sys
from pathlib import Path
import tempfile
import os

# Try to import from app package first, fallback to direct imports

try:
    from app.config import get_settings
    from app.models import (
        HealthResponse,
        MetricsResponse,
        DirectParseRequest,
        DirectParseResponse,
        ParsedResumeData,
        UploadResumeResponse
    )
    from app.service_bus_subscriber import ServiceBusSubscriber
    from app.docling_service import DoclingService
    from app.api_client import ApiClient
    from app.blob_client import BlobStorageClient
except ModuleNotFoundError:
    # Fallback for running from app directory
    from config import get_settings
    from models import (
        HealthResponse,
        MetricsResponse,
        DirectParseRequest,
        DirectParseResponse,
        ParsedResumeData,
        UploadResumeResponse
    )
    from service_bus_subscriber import ServiceBusSubscriber
    from docling_service import DoclingService
    from api_client import ApiClient
    from blob_client import BlobStorageClient

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

settings = get_settings()

# Global instances
service_bus_subscriber = None
start_time = time.time()
total_resumes_processed = 0
total_processing_time = 0.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager for the FastAPI app.
    
    Startup:
    - Initialize and start Service Bus subscriber (if configured)
    
    Shutdown:
    - Gracefully stop Service Bus subscriber
    """
    global service_bus_subscriber
    
    logger.info(f"Starting {settings.service_name} v{settings.service_version}...")
    
    # Start Service Bus subscriber only if configured
    if settings.enable_service_bus and settings.azure_service_bus_connection_string:
        try:
            service_bus_subscriber = ServiceBusSubscriber()
            await service_bus_subscriber.start()
            logger.info("Service Bus subscriber started successfully")
        except Exception as e:
            logger.error(f"Failed to start Service Bus subscriber: {e}")
            logger.warning("Service will run without Service Bus (direct API only)")
    else:
        logger.warning("Azure Service Bus not configured or disabled - running in direct API mode only")
        logger.info("Use POST /parse-resume endpoint for testing")
    
    yield
    
    # Shutdown
    logger.info(f"Shutting down {settings.service_name}...")
    if service_bus_subscriber:
        await service_bus_subscriber.stop()


# Create FastAPI application
app = FastAPI(
    title=settings.service_name,
    description="Resume parsing service using Docling, OCR, and Azure GPT-4o",
    version=settings.service_version,
    lifespan=lifespan,
)


@app.get("/", tags=["General"])
async def root():
    """
    Root endpoint - Service information.
    """
    return {
        "service": settings.service_name,
        "version": settings.service_version,
        "status": "running",
        "description": "Resume parsing service with Docling + OCR + LLM extraction",
        "endpoints": {
            "health": "/health",
            "metrics": "/metrics",
            "direct_parse": "/parse-resume?resume_metadata_id={id}",
            "upload_resume": "/upload-resume (POST with file)"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    
    Returns service status and timestamp.
    """
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow(),
        service=settings.service_name,
        version=settings.service_version
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["Monitoring"])
async def metrics():
    """
    Metrics endpoint for monitoring.
    
    Returns:
    - Total tokens used (LLM)
    - Total cost (LLM)
    - Total resumes processed
    - Average processing time
    - Uptime
    """
    global total_resumes_processed, total_processing_time, start_time
    
    uptime = time.time() - start_time
    avg_time = total_processing_time / total_resumes_processed if total_resumes_processed > 0 else 0.0
    
    # Get LLM metrics if available
    llm_tokens = 0
    llm_cost = 0.0
    
    if service_bus_subscriber and service_bus_subscriber.docling_service.llm_extractor:
        llm_extractor = service_bus_subscriber.docling_service.llm_extractor
        llm_tokens = llm_extractor.total_tokens_used
        llm_cost = llm_extractor.total_cost
    
    return MetricsResponse(
        total_tokens_used=llm_tokens,
        total_cost=llm_cost,
        total_resumes_processed=total_resumes_processed,
        average_processing_time=avg_time,
        uptime_seconds=uptime
    )


@app.post("/parse-resume", response_model=DirectParseResponse, tags=["Parsing"])
async def parse_resume_direct(resume_metadata_id: str = Query(..., description="ID of the resume metadata record")):
    """
    Direct endpoint to parse a resume by ID (for testing without Service Bus).
    
    This endpoint allows you to trigger resume parsing directly without waiting for
    Service Bus events. Useful for development and testing.
    
    Args:
        resume_metadata_id: ID of the resume metadata record to parse
        
    Returns:
        Parsed resume data or error information
    """
    global total_resumes_processed, total_processing_time
    
    logger.info(f"Direct parsing requested for resume: {resume_metadata_id}")
    
    start = time.time()
    
    try:
        # Initialize services
        docling_service = DoclingService()
        api_client = ApiClient()
        blob_client = BlobStorageClient()
        
        # Step 1: Get resume metadata from API
        logger.info("Fetching resume metadata...")
        response = await api_client.get_resume_metadata(resume_metadata_id)
        
        # Extract data from response
        metadata = response.get('data', response)
        blob_url = metadata.get('blobUrl')
        
        if not blob_url:
            raise HTTPException(
                status_code=400,
                detail="Resume metadata does not contain blob URL"
            )
        
        logger.info(f"Found blob URL: {blob_url}")
        
        # Step 2: Update status to PARSING
        await api_client.update_processing_status(resume_metadata_id, "PARSING")
        
        # Step 3: Download blob
        logger.info("Downloading resume from blob storage...")
        try:
            blob_content, mime_type = await blob_client.download_blob(blob_url)
            logger.info(f"Downloaded {len(blob_content)} bytes, type: {mime_type}")
        except Exception as e:
            logger.error(f"Failed to download blob: {e}")
            await api_client.update_processing_status(
                resume_metadata_id,
                "FAILED",
                error_message=f"Failed to download resume: {str(e)}"
            )
            raise HTTPException(
                status_code=500,
                detail=f"Failed to download resume from blob storage: {str(e)}"
            )
        
        # Step 4: Parse the resume
        logger.info("Parsing resume...")
        parsed_data = await docling_service.parse_resume_complete(
            file_content=blob_content,
            mime_type=mime_type,
            resume_metadata_id=resume_metadata_id
        )
        
        # Step 5: Prepare data for Storage Service
        parsed_resume_data = ParsedResumeData(
            resumeMetadataId=resume_metadata_id,
            structuredJson=parsed_data["structured_json"],
            skills=parsed_data["skills"],
            experienceYears=parsed_data.get("experience_years"),
            educationLevel=parsed_data.get("education_level"),
            jobTitles=parsed_data.get("job_titles", []),
            companies=parsed_data.get("companies", []),
            parsingVersion=settings.docling_version,
            fallbackUsed=parsed_data.get("fallback_used", False)
        )
        
        # Step 6: POST to Storage Service
        logger.info("Posting parsed data to Storage Service...")
        result = await api_client.post_parsed_data(parsed_resume_data)
        
        # Update metrics
        elapsed = time.time() - start
        total_resumes_processed += 1
        total_processing_time += elapsed
        
        logger.info(f"Resume parsing completed successfully in {elapsed:.2f}s: {resume_metadata_id}")
        
        return DirectParseResponse(
            success=True,
            resume_metadata_id=resume_metadata_id,
            data=parsed_resume_data
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to parse resume: {e}", exc_info=True)
        
        # Try to update status
        try:
            await api_client.update_processing_status(
                resume_metadata_id,
                "FAILED",
                error_message=str(e)
            )
        except:
            pass
        
        return DirectParseResponse(
            success=False,
            resume_metadata_id=resume_metadata_id,
            error=str(e)
        )


@app.post("/upload-resume", response_model=UploadResumeResponse, tags=["Parsing"])
async def upload_resume(file: UploadFile = File(...)):
    """
    Upload a resume file and get parsed structured data.
    
    This endpoint allows direct file upload (PDF) and returns the complete
    structured profile including personal info, work experience, education,
    projects, skills, certifications, and more.
    
    Args:
        file: PDF resume file to parse
        
    Returns:
        Complete structured profile in the format:
        - personal_info
        - summary
        - work_experience
        - education
        - projects
        - skills
        - certifications
        - achievements
        - languages
        - interests
        - volunteer_experience
        - publications
        - declaration
        - contact_preferences
        - extraction_metadata
    """
    global total_resumes_processed, total_processing_time
    
    logger.info(f"File upload received: {file.filename}")
    
    # Validate file type
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )
    
    start = time.time()
    temp_file_path = None
    
    try:
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
            temp_file_path = temp_file.name
            content = await file.read()
            temp_file.write(content)
            logger.info(f"Saved uploaded file to: {temp_file_path} ({len(content)} bytes)")
        
        # Initialize docling service
        docling_service = DoclingService()
        
        # Parse the resume - this returns the complete_profile structure
        logger.info("Parsing resume...")
        parsed_data = await docling_service.parse_resume_complete(
            file_content=content,
            mime_type="application/pdf",
            resume_metadata_id=f"upload_{int(time.time())}"
        )
        
        # Extract the complete profile from parsed_data
        complete_profile = parsed_data.get("structured_json", {})
        
        # Update metrics
        elapsed = time.time() - start
        total_resumes_processed += 1
        total_processing_time += elapsed
        
        # Extract metadata
        extraction_metadata = complete_profile.get('extraction_metadata', {})
        
        logger.info(f"Resume parsing completed successfully in {elapsed:.2f}s")
        
        return UploadResumeResponse(
            success=True,
            filename=file.filename,
            complete_profile=complete_profile,
            processing_time_seconds=elapsed,
            extraction_cost_usd=extraction_metadata.get('total_cost_usd'),
            tokens_used=extraction_metadata.get('total_tokens_used')
        )
        
    except Exception as e:
        logger.error(f"Failed to parse uploaded resume: {e}", exc_info=True)
        
        elapsed = time.time() - start
        
        return UploadResumeResponse(
            success=False,
            filename=file.filename,
            processing_time_seconds=elapsed,
            error=str(e)
        )
    
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
                logger.info(f"Cleaned up temporary file: {temp_file_path}")
            except Exception as e:
                logger.warning(f"Failed to delete temporary file: {e}")


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """
    Global exception handler for unhandled errors.
    """
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc)
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    # Run the service
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level=settings.log_level.lower()
    )
