"""
API Client for Storage Service Communication

Handles HTTP communication with the Storage Service API for:
- Posting parsed resume data
- Updating processing status
- Fetching resume metadata
"""

import httpx
import logging
from typing import Dict, Any, Optional
from app.config import get_settings
from app.models import ParsedResumeData, ProcessingStatusUpdate

logger = logging.getLogger(__name__)
settings = get_settings()


class ApiClient:
    """
    HTTP client for communicating with the Storage Service API.
    
    Handles all API operations related to resume processing:
    - GET resume metadata
    - POST parsed data
    - UPDATE processing status
    """
    
    def __init__(self):
        self.base_url = settings.api_gateway_url
        self.timeout = settings.api_gateway_timeout
        logger.info(f"API Client initialized for {self.base_url}")
    
    async def get_resume_metadata(self, resume_metadata_id: str) -> Dict[str, Any]:
        """
        Fetch resume metadata from Storage Service.
        
        Args:
            resume_metadata_id: ID of the resume metadata record
            
        Returns:
            Resume metadata dictionary
            
        Raises:
            httpx.HTTPError: If the request fails
        """
        url = f"{self.base_url}/api/resume-metadata/{resume_metadata_id}"
        
        logger.info(f"Fetching resume metadata from: {url}")
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(url)
                response.raise_for_status()
                
                data = response.json()
                logger.info(f"Successfully fetched metadata for resume: {resume_metadata_id}")
                return data
                
        except httpx.TimeoutException as e:
            logger.error(f"Timeout fetching resume metadata: {e}")
            raise
        except httpx.HTTPError as e:
            logger.error(f"HTTP error fetching resume metadata: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error fetching resume metadata: {e}")
            raise
    
    async def post_parsed_data(self, parsed_data: ParsedResumeData) -> Dict[str, Any]:
        """
        Post parsed resume data to Storage Service.
        
        Args:
            parsed_data: ParsedResumeData object containing structured resume data
            
        Returns:
            API response dictionary
            
        Raises:
            httpx.HTTPError: If the request fails
        """
        url = f"{self.base_url}/api/v1/candidates/enhanced-parsed-data"
        
        logger.info(f"Posting parsed data to: {url}")
        logger.debug(f"Payload: {parsed_data.model_dump()}")
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    url,
                    json=parsed_data.model_dump(),
                    headers={"Content-Type": "application/json"}
                )
                response.raise_for_status()
                
                result = response.json()
                logger.info(f"Successfully posted parsed data for resume: {parsed_data.resumeMetadataId}")
                return result
                
        except httpx.TimeoutException as e:
            logger.error(f"Timeout posting parsed data: {e}")
            raise
        except httpx.HTTPError as e:
            logger.error(f"HTTP error posting parsed data: {e}")
            logger.error(f"Response: {e.response.text if hasattr(e, 'response') else 'No response'}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error posting parsed data: {e}")
            raise
    
    async def update_processing_status(
        self,
        resume_metadata_id: str,
        status: str,
        error_message: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Update the processing status of a resume.
        
        Args:
            resume_metadata_id: ID of the resume metadata record
            status: New status (e.g., 'PARSING', 'PARSED', 'FAILED')
            error_message: Optional error message if status is FAILED
            
        Returns:
            API response dictionary
            
        Raises:
            httpx.HTTPError: If the request fails
        """
        url = f"{self.base_url}/api/resume-metadata/{resume_metadata_id}/status"
        
        logger.info(f"Updating status to '{status}' for resume: {resume_metadata_id}")
        
        payload = ProcessingStatusUpdate(
            status=status,
            errorMessage=error_message
        )
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.patch(
                    url,
                    json=payload.model_dump(exclude_none=True),
                    headers={"Content-Type": "application/json"}
                )
                response.raise_for_status()
                
                result = response.json()
                logger.info(f"Successfully updated status for resume: {resume_metadata_id}")
                return result
                
        except httpx.TimeoutException as e:
            logger.error(f"Timeout updating status: {e}")
            raise
        except httpx.HTTPError as e:
            logger.error(f"HTTP error updating status: {e}")
            logger.error(f"Response: {e.response.text if hasattr(e, 'response') else 'No response'}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error updating status: {e}")
            raise
