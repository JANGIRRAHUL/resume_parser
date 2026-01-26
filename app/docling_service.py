"""
Docling Service - Complete Resume Processing Pipeline

Integrates all processing components:
1. HybridResumeExtractor - Docling + OCR for comprehensive text extraction
2. ResumeDocumentProcessor - Section header fixing and markdown generation
3. IntegratedResumeProcessor - Combined processing pipeline
4. LLM_cleaning.py - Azure GPT-4o for structured data extraction

This service orchestrates the complete resume parsing workflow.
"""

import sys
import os
import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import json

try:
    from app.integrated_resume_processor import IntegratedResumeProcessor
    from app.LLM_cleaning import AzureGPT4oExtractor, AzureGPT4oConfig
    from app.config import get_settings
except ImportError:
    # Fallback for running from app directory
    from integrated_resume_processor import IntegratedResumeProcessor
    from LLM_cleaning import AzureGPT4oExtractor, AzureGPT4oConfig
    from config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class DoclingService:
    """
    Complete resume parsing service integrating all processing components.
    
    Pipeline:
    1. Save file content to temporary file
    2. Process with IntegratedResumeProcessor (Docling + OCR + Section fixing)
    3. Extract structured data with Azure GPT-4o
    4. Return complete structured output
    """
    
    def __init__(self):
        # Initialize integrated processor
        self.processor = IntegratedResumeProcessor()
        
        # Initialize Azure GPT-4o extractor
        self.llm_extractor = None
        if settings.azure_openai_endpoint and settings.azure_openai_api_key:
            config = AzureGPT4oConfig(
                endpoint=settings.azure_openai_endpoint,
                api_key=settings.azure_openai_api_key,
                deployment_name=settings.azure_openai_deployment_name,
                api_version=settings.azure_openai_api_version
            )
            self.llm_extractor = AzureGPT4oExtractor(config)
            logger.info("Azure GPT-4o extractor initialized")
        else:
            logger.warning("Azure OpenAI credentials not configured - LLM extraction disabled")
        
        logger.info("Docling Service initialized")
    
    async def parse_resume_complete(
        self,
        file_content: bytes,
        mime_type: str,
        resume_metadata_id: str
    ) -> Dict[str, Any]:
        """
        Complete resume parsing pipeline.
        
        Args:
            file_content: Binary content of the resume file
            mime_type: MIME type of the file
            resume_metadata_id: ID for tracking/logging
            
        Returns:
            Dictionary containing:
            - structured_json: Complete LLM-extracted data
            - skills: List of skills
            - experience_years: Total years of experience
            - education_level: Highest education level
            - job_titles: List of job titles
            - companies: List of companies
            - contact_info: Extracted contact information
            - markdown: Cleaned markdown text
            - fallback_used: Whether fallback parsing was used
            
        Raises:
            Exception: If parsing fails
        """
        temp_file_path = None
        
        try:
            # Step 1: Save to temporary file
            logger.info(f"Creating temporary file for resume: {resume_metadata_id}")
            temp_file_path = await self._save_to_temp_file(file_content, mime_type)
            
            # Step 2: Process with IntegratedResumeProcessor
            logger.info(f"Processing resume with IntegratedResumeProcessor: {resume_metadata_id}")
            
            temp_output_dir = tempfile.mkdtemp()
            
            processing_results = self.processor.process_resume_complete(
                pdf_path=str(temp_file_path),
                output_dir=temp_output_dir,
                save_intermediate=settings.save_intermediate_files,
                extract_contact_with_ocr=settings.enable_ocr_extraction
            )
            
            corrected_markdown = processing_results.get('corrected_markdown', '')
            contact_info = processing_results.get('contact_info', {})
            
            logger.info(f"Docling processing complete. Markdown length: {len(corrected_markdown)} chars")
            
            # Step 3: Extract structured data with LLM
            structured_data = {}
            skills = []
            experience_years = None
            education_level = None
            job_titles = []
            companies = []
            
            if self.llm_extractor and corrected_markdown:
                logger.info(f"Extracting structured data with Azure GPT-4o: {resume_metadata_id}")
                
                try:
                    # Use the complete profile extraction method
                    # This handles all sections internally and returns the complete structure
                    embedded_links = contact_info.get('links', [])
                    
                    complete_profile = self.llm_extractor.extract_complete_profile(
                        markdown_content=corrected_markdown,
                        contact_info=contact_info,
                        embedded_links=embedded_links
                    )
                    
                    # Use the complete profile as structured_data
                    structured_data = complete_profile
                    
                    # Extract derived fields for backwards compatibility
                    work_experiences = complete_profile.get('work_experience', [])
                    education = complete_profile.get('education', [])
                    skills_data = complete_profile.get('skills', {})
                    
                    # Extract skills list
                    if isinstance(skills_data, dict):
                        skills = []
                        for category_skills in skills_data.values():
                            if isinstance(category_skills, list):
                                skills.extend(category_skills)
                    elif isinstance(skills_data, list):
                        skills = skills_data
                    
                    # Calculate derived fields
                    experience_years = self._calculate_total_experience(work_experiences)
                    education_level = self._determine_education_level(education)
                    job_titles = self._extract_job_titles(work_experiences)
                    companies = self._extract_companies(work_experiences)
                    
                    logger.info(f"LLM extraction complete. Tokens: {self.llm_extractor.total_tokens_used}, Cost: ${self.llm_extractor.total_cost:.4f}")
                    
                except Exception as llm_error:
                    logger.error(f"LLM extraction failed: {llm_error}", exc_info=True)
                    # Continue with partial data
                    structured_data = {
                        'error': str(llm_error),
                        'contact_info': contact_info,
                        'markdown': corrected_markdown
                    }
            else:
                # No LLM configured - return basic structure
                structured_data = {
                    'contact_info': contact_info,
                    'markdown': corrected_markdown,
                    'note': 'LLM extraction not configured'
                }
            
            # Step 4: Prepare final response
            result = {
                'structured_json': structured_data,
                'skills': skills,
                'experience_years': experience_years,
                'education_level': education_level,
                'job_titles': job_titles,
                'companies': companies,
                'contact_info': contact_info,
                'markdown': corrected_markdown,
                'fallback_used': False,
                'statistics': processing_results.get('statistics', {})
            }
            
            logger.info(f"Resume parsing completed successfully: {resume_metadata_id}")
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to parse resume {resume_metadata_id}: {e}")
            raise
            
        finally:
            # Cleanup temporary file
            if temp_file_path and Path(temp_file_path).exists():
                try:
                    Path(temp_file_path).unlink()
                    logger.debug(f"Cleaned up temporary file: {temp_file_path}")
                except Exception as cleanup_error:
                    logger.warning(f"Failed to cleanup temp file: {cleanup_error}")
    
    async def _save_to_temp_file(self, content: bytes, mime_type: str) -> Path:
        """
        Save file content to a temporary file.
        
        Args:
            content: Binary file content
            mime_type: MIME type to determine extension
            
        Returns:
            Path to temporary file
        """
        # Determine file extension
        extension_map = {
            'application/pdf': '.pdf',
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document': '.docx',
            'application/msword': '.doc',
            'text/plain': '.txt'
        }
        
        extension = extension_map.get(mime_type, '.pdf')
        
        # Create temporary file
        temp_fd, temp_path = tempfile.mkstemp(suffix=extension)
        
        try:
            # Write content
            with os.fdopen(temp_fd, 'wb') as f:
                f.write(content)
            
            logger.debug(f"Saved {len(content)} bytes to temporary file: {temp_path}")
            
            return Path(temp_path)
            
        except Exception as e:
            # Cleanup on error
            try:
                os.close(temp_fd)
            except:
                pass
            raise
    
    def _calculate_total_experience(self, work_experiences: List[Dict]) -> Optional[int]:
        """Calculate total years of experience from work history."""
        if not work_experiences:
            return None
        
        try:
            total_months = 0
            for exp in work_experiences:
                if isinstance(exp, dict):
                    duration = exp.get('duration_months', 0)
                    if isinstance(duration, (int, float)):
                        total_months += duration
            
            return int(total_months / 12) if total_months > 0 else None
        except Exception as e:
            logger.warning(f"Failed to calculate experience: {e}")
            return None
    
    def _determine_education_level(self, education: List[Dict]) -> Optional[str]:
        """Determine highest education level."""
        if not education:
            return None
        
        try:
            levels = ['High School', 'Associate', 'Bachelor', 'Master', 'PhD', 'Doctorate']
            highest = None
            
            for edu in education:
                if isinstance(edu, dict):
                    degree = edu.get('degree', '')
                    for level in levels:
                        if level.lower() in degree.lower():
                            if highest is None or levels.index(level) > levels.index(highest):
                                highest = level
            
            return highest
        except Exception as e:
            logger.warning(f"Failed to determine education level: {e}")
            return None
    
    def _extract_job_titles(self, work_experiences: List[Dict]) -> List[str]:
        """Extract all job titles from work experience."""
        if not work_experiences:
            return []
        
        try:
            titles = []
            for exp in work_experiences:
                if isinstance(exp, dict):
                    title = exp.get('title', '')
                    if title:
                        titles.append(title)
            
            return titles
        except Exception as e:
            logger.warning(f"Failed to extract job titles: {e}")
            return []
    
    def _extract_companies(self, work_experiences: List[Dict]) -> List[str]:
        """Extract all company names from work experience."""
        if not work_experiences:
            return []
        
        try:
            companies = []
            for exp in work_experiences:
                if isinstance(exp, dict):
                    company = exp.get('company', '')
                    if company:
                        companies.append(company)
            
            return companies
        except Exception as e:
            logger.warning(f"Failed to extract companies: {e}")
            return []
