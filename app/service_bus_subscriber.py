"""
Service Bus Subscriber for Resume Parsing Events

Listens to Azure Service Bus for resume.staged events and processes them.
Integrates with all processing components:
- Blob Storage for file downloads
- Docling Service for parsing
- API Client for status updates
"""

import asyncio
import logging
import json
from azure.servicebus.aio import ServiceBusClient
from azure.servicebus import ServiceBusMessage

from app.config import get_settings
from app.models import ResumeStagedEvent, ParsedResumeData
from app.blob_client import BlobStorageClient
from app.docling_service import DoclingService
from app.api_client import ApiClient

logger = logging.getLogger(__name__)
settings = get_settings()


class ServiceBusSubscriber:
    """
    Service Bus subscriber for resume parsing events.
    
    Listens for 'resume.staged' events and triggers the parsing pipeline.
    Handles message processing with retry logic and dead-letter queue.
    """
    
    def __init__(self):
        self.connection_string = settings.azure_service_bus_connection_string
        self.topic_name = settings.azure_service_bus_resume_topic
        self.subscription_name = settings.azure_service_bus_subscription
        
        self.client = None
        self.receiver = None
        self.running = False
        
        # Initialize service clients
        self.blob_client = BlobStorageClient()
        self.docling_service = DoclingService()
        self.api_client = ApiClient()
        
        logger.info(f"Service Bus Subscriber initialized for topic: {self.topic_name}")
    
    async def start(self):
        """
        Start the Service Bus subscriber.
        
        Connects to Azure Service Bus and starts listening for messages.
        """
        try:
            self.client = ServiceBusClient.from_connection_string(
                self.connection_string
            )
            
            self.receiver = self.client.get_subscription_receiver(
                topic_name=self.topic_name,
                subscription_name=self.subscription_name,
                max_wait_time=5
            )
            
            self.running = True
            
            # Start message processing loop
            asyncio.create_task(self._process_messages())
            
            logger.info("Service Bus subscriber started successfully")
            
        except Exception as e:
            logger.error(f"Failed to start Service Bus subscriber: {e}")
            raise
    
    async def stop(self):
        """
        Stop the Service Bus subscriber.
        
        Closes all connections gracefully.
        """
        logger.info("Stopping Service Bus subscriber...")
        
        self.running = False
        
        if self.receiver:
            await self.receiver.close()
        
        if self.client:
            await self.client.close()
        
        logger.info("Service Bus subscriber stopped")
    
    async def _process_messages(self):
        """
        Main message processing loop.
        
        Continuously listens for messages and processes them.
        Handles reconnection on errors.
        """
        logger.info("Starting message processing loop...")
        
        while self.running:
            try:
                async for message in self.receiver:
                    try:
                        await self._handle_message(message)
                        await self.receiver.complete_message(message)
                        logger.info(f"Message {message.message_id} completed successfully")
                        
                    except Exception as e:
                        logger.error(f"Error processing message {message.message_id}: {e}")
                        
                        # Move to dead letter queue after retries
                        if message.delivery_count >= 3:
                            logger.error(f"Moving message {message.message_id} to dead-letter queue")
                            await self.receiver.dead_letter_message(
                                message,
                                reason="MaxDeliveryCountExceeded",
                                error_description=str(e)
                            )
                        else:
                            # Abandon the message for retry
                            await self.receiver.abandon_message(message)
                
            except Exception as e:
                logger.error(f"Error in message processing loop: {e}")
                await asyncio.sleep(5)  # Wait before retrying
                
                # Reconnect if the receiver is closed
                if not self.running:
                    break
                try:
                    if self.receiver:
                        await self.receiver.close()
                    self.receiver = self.client.get_subscription_receiver(
                        topic_name=self.topic_name,
                        subscription_name=self.subscription_name,
                        max_wait_time=5
                    )
                    logger.info("Service Bus receiver reconnected")
                except Exception as reconnect_error:
                    logger.error(f"Failed to reconnect receiver: {reconnect_error}")
                    await asyncio.sleep(5)
    
    async def _handle_message(self, message):
        """
        Handle an individual Service Bus message.
        
        Parses the message and routes to appropriate handler.
        
        Args:
            message: Service Bus message
        """
        logger.info(f"Processing message: {message.message_id}")
        
        try:
            # Parse message body
            body = json.loads(str(message))
            event_data = body.get("data", {})
            event_type = body.get("eventType", "")
            
            logger.info(f"Event type: {event_type}")
            
            if event_type == "resume.staged":
                await self._process_resume_staged(event_data)
            else:
                logger.warning(f"Unknown event type: {event_type}")
        
        except Exception as e:
            logger.error(f"Failed to handle message: {e}")
            raise
    
    async def _process_resume_staged(self, event_data: dict):
        """
        Process a resume.staged event.
        
        Complete pipeline:
        1. Update status to PARSING
        2. Download blob from Azure Storage
        3. Parse with Docling
        4. Extract structured fields with LLM
        5. Post results to Storage Service
        
        Args:
            event_data: Event payload data
        """
        try:
            event = ResumeStagedEvent(**event_data)
            
            logger.info(f"Processing resume.staged event for: {event.resume_metadata_id}")
            
            # Step 1: Update status to PARSING
            await self.api_client.update_processing_status(
                event.resume_metadata_id,
                "PARSING"
            )
            
            # Step 2: Download blob from Azure Storage
            logger.info(f"Downloading blob from: {event.blob_url}")
            blob_content, mime_type = await self.blob_client.download_blob(event.blob_url)
            
            # Step 3: Parse with Docling and extract structured data
            logger.info(f"Parsing resume with Docling (type: {mime_type})")
            parsed_data = await self.docling_service.parse_resume_complete(
                file_content=blob_content,
                mime_type=mime_type,
                resume_metadata_id=event.resume_metadata_id
            )
            
            # Step 4: Prepare data for Storage Service
            logger.info("Preparing parsed data for Storage Service")
            parsed_resume_data = ParsedResumeData(
                resumeMetadataId=event.resume_metadata_id,
                structuredJson=parsed_data["structured_json"],
                skills=parsed_data["skills"],
                experienceYears=parsed_data.get("experience_years"),
                educationLevel=parsed_data.get("education_level"),
                jobTitles=parsed_data.get("job_titles", []),
                companies=parsed_data.get("companies", []),
                parsingVersion=settings.docling_version,
                fallbackUsed=parsed_data.get("fallback_used", False)
            )
            
            # Step 5: POST to Storage Service
            logger.info("Posting parsed data to Storage Service")
            result = await self.api_client.post_parsed_data(parsed_resume_data)
            
            logger.info(f"Resume parsing completed successfully: {event.resume_metadata_id}")
            
        except Exception as e:
            logger.error(f"Failed to process resume.staged event: {e}")
            
            # Update status to FAILED
            try:
                await self.api_client.update_processing_status(
                    event.resume_metadata_id,
                    "FAILED",
                    error_message=str(e)
                )
            except Exception as status_error:
                logger.error(f"Failed to update error status: {status_error}")
            
            raise
