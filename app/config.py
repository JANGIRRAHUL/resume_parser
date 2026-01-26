"""
Configuration Settings for Resume Parsing Service

Uses pydantic-settings to load configuration from environment variables.
"""

from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Azure Service Bus Configuration
    azure_service_bus_connection_string: str = ""
    azure_service_bus_resume_topic: str = "resume-events"
    azure_service_bus_subscription: str = "parsing-service-sub"
    
    # Azure Storage Configuration
    azure_storage_connection_string: str = ""
    azure_storage_resume_container: str = "resumes"
    azure_storage_jd_container: str = "job-descriptions"
    
    # Azure OpenAI Configuration (for LLM_cleaning.py)
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment_name: str = "gpt-4o"
    azure_openai_api_version: str = "2024-08-01-preview"
    azure_openai_embedding_deployment: str = "text-embedding-3-large"
    
    # Remote Docling Service (optional)
    remote_docling_service_url: str = ""
    
    # API Gateway / Storage Service Configuration
    api_gateway_url: str = "http://localhost:3000"
    api_gateway_timeout: int = 30
    
    # Service Configuration
    service_name: str = "docling-parsing-service"
    service_version: str = "1.0.0"
    log_level: str = "INFO"
    
    # Docling Configuration
    docling_version: str = "1.0.0"
    docling_fallback_enabled: bool = True
    docling_use_cpu_only: bool = False
    docling_timeout: int = 300
    
    # Processing Configuration
    max_concurrent_processing: int = 5
    enable_ocr_extraction: bool = True
    save_intermediate_files: bool = False
    
    # Feature Flags
    enable_service_bus: bool = True
    enable_direct_api: bool = True
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"  # Ignore extra fields in .env


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.
    
    Uses lru_cache to ensure settings are loaded only once.
    """
    return Settings()
