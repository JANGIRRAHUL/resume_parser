"""
Blob Storage Client for Azure Storage Operations

Handles downloading resume files from Azure Blob Storage.
"""

from azure.storage.blob import BlobServiceClient
from app.config import get_settings
import logging
from typing import Tuple

logger = logging.getLogger(__name__)
settings = get_settings()


class BlobStorageClient:
    """
    Client for Azure Blob Storage operations.
    
    Handles:
    - Downloading blobs by URL
    - Downloading blobs by container and path
    - MIME type detection
    """
    
    def __init__(self):
        self.connection_string = settings.azure_storage_connection_string
        self.blob_service_client = BlobServiceClient.from_connection_string(
            self.connection_string
        )
        logger.info("Blob Storage client initialized")
    
    async def download_blob(self, blob_url: str) -> Tuple[bytes, str]:
        """
        Download a blob from Azure Storage using full URL.
        
        Args:
            blob_url: Full URL to the blob
            Format: https://account.blob.core.windows.net/container/path/to/blob
            
        Returns:
            Tuple of (blob_content, mime_type)
            
        Raises:
            Exception: If download fails
        """
        try:
            # Parse blob URL to get container and blob name
            # Format: https://account.blob.core.windows.net/container/path/to/blob
            parts = blob_url.split('/')
            container_name = parts[3]
            blob_path = '/'.join(parts[4:])
            
            logger.info(f"Downloading blob: {blob_path} from container: {container_name}")
            
            # Get blob client
            blob_client = self.blob_service_client.get_blob_client(
                container=container_name,
                blob=blob_path
            )
            
            # Download blob
            download_stream = blob_client.download_blob()
            blob_content = download_stream.readall()
            
            # Get properties for MIME type
            properties = blob_client.get_blob_properties()
            mime_type = properties.content_settings.content_type or "application/octet-stream"
            
            logger.info(f"Successfully downloaded blob: {len(blob_content)} bytes, type: {mime_type}")
            
            return blob_content, mime_type
            
        except Exception as e:
            logger.error(f"Failed to download blob from {blob_url}: {e}")
            raise
    
    async def download_blob_by_path(
        self,
        container_name: str,
        blob_path: str
    ) -> Tuple[bytes, str]:
        """
        Download a blob using container name and blob path.
        
        Args:
            container_name: Name of the container
            blob_path: Path to the blob within the container
            
        Returns:
            Tuple of (blob_content, mime_type)
            
        Raises:
            Exception: If download fails
        """
        try:
            logger.info(f"Downloading blob: {blob_path} from container: {container_name}")
            
            blob_client = self.blob_service_client.get_blob_client(
                container=container_name,
                blob=blob_path
            )
            
            download_stream = blob_client.download_blob()
            blob_content = download_stream.readall()
            
            properties = blob_client.get_blob_properties()
            mime_type = properties.content_settings.content_type or "application/octet-stream"
            
            logger.info(f"Successfully downloaded blob: {len(blob_content)} bytes")
            
            return blob_content, mime_type
            
        except Exception as e:
            logger.error(f"Failed to download blob {blob_path} from {container_name}: {e}")
            raise
    
    async def upload_blob(
        self,
        container_name: str,
        blob_name: str,
        data: bytes,
        content_type: str = "application/octet-stream"
    ) -> str:
        """
        Upload data to Azure Blob Storage.
        
        Args:
            container_name: Name of the container
            blob_name: Name/path for the blob
            data: Binary data to upload
            content_type: MIME type of the content
            
        Returns:
            URL of the uploaded blob
            
        Raises:
            Exception: If upload fails
        """
        try:
            logger.info(f"Uploading blob: {blob_name} to container: {container_name}")
            
            blob_client = self.blob_service_client.get_blob_client(
                container=container_name,
                blob=blob_name
            )
            
            blob_client.upload_blob(
                data,
                overwrite=True,
                content_settings={
                    "content_type": content_type
                }
            )
            
            blob_url = blob_client.url
            logger.info(f"Successfully uploaded blob: {blob_url}")
            
            return blob_url
            
        except Exception as e:
            logger.error(f"Failed to upload blob {blob_name}: {e}")
            raise
