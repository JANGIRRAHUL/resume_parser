# Resume Parsing Service

A comprehensive resume parsing service built with FastAPI, Docling, OCR, and Azure GPT-4o. This service provides event-driven resume processing with Azure Service Bus integration and direct API access for testing.

## 🚀 Features

- **Complete Resume Parsing Pipeline**
  - Docling for document conversion and structure extraction
  - OCR (EasyOCR + Tesseract) for header and contact information
  - Section header detection and fixing
  - Clean markdown generation

- **AI-Powered Data Extraction**
  - Azure GPT-4o for structured data extraction
  - Work experience, education, skills, projects, certifications
  - Contact information extraction
  - Token usage tracking and cost calculation

- **Event-Driven Architecture**
  - Azure Service Bus integration for scalable processing
  - Subscribe to `resume.staged` events
  - Automatic retry and dead-letter queue handling

- **Direct API Access**
  - REST API for direct resume parsing
  - Health checks and metrics endpoints
  - Swagger/OpenAPI documentation

- **Azure Integration**
  - Azure Blob Storage for file downloads
  - Azure Service Bus for event messaging
  - Azure OpenAI for LLM extraction

## 📋 Prerequisites

- Python 3.11+
- Azure subscription with:
  - Azure Service Bus namespace
  - Azure Storage Account
  - Azure OpenAI Service
- Tesseract OCR installed (for pytesseract)
- GPU recommended (for faster processing)

## 🔧 Installation

### 1. Clone the repository
```bash
cd /path/to/Docling
```

### 2. Create and activate virtual environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
cd app
pip install -r requirements.txt
```

### 4. Install Tesseract OCR
**Ubuntu/Debian:**
```bash
sudo apt-get install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

**Windows:**
Download and install from: https://github.com/UB-Mannheim/tesseract/wiki

### 5. Configure environment variables
```bash
cp .env.example .env
# Edit .env with your Azure credentials
```

## ⚙️ Configuration

Edit the `.env` file with your Azure credentials:

```env
# Azure Service Bus
AZURE_SERVICE_BUS_CONNECTION_STRING=your-connection-string
AZURE_SERVICE_BUS_RESUME_TOPIC=resume-events
AZURE_SERVICE_BUS_SUBSCRIPTION=parsing-service-sub

# Azure Storage
AZURE_STORAGE_CONNECTION_STRING=your-connection-string
AZURE_STORAGE_RESUME_CONTAINER=resumes

# Azure OpenAI
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o

# API Gateway
API_GATEWAY_URL=http://localhost:3000
```

## 🚀 Running the Service

### Production Mode
```bash
# From parent directory
cd /path/to/Docling
source docling/bin/activate  # Activate virtual environment
python -m app.main
```

### Development Mode (with auto-reload)
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The service will be available at:
- API: http://localhost:8000
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## 📡 API Endpoints

### Health Check
```bash
GET /health
```

### Service Metrics
```bash
GET /metrics
```
Returns:
- Total tokens used (LLM)
- Total cost
- Total resumes processed
- Average processing time
- Uptime

### Direct Resume Parsing (by ID)
```bash
POST /parse-resume?resume_metadata_id={id}
```

Example using curl:
```bash
curl -X POST "http://localhost:8000/parse-resume?resume_metadata_id=abc123"
```

This endpoint:
- Fetches resume metadata from Storage Service
- Downloads from Azure Blob Storage
- Processes and returns parsed data
- Posts results to Storage Service

### Upload Resume (Direct File Upload)
```bash
POST /upload-resume
```

Upload a PDF resume file and get the complete structured profile:
```bash
# Using curl
curl -X POST "http://localhost:8000/upload-resume" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/resume.pdf"

# Using httpie
http --form POST http://localhost:8000/upload-resume file@resume.pdf
```

Returns complete profile with:
- Personal information (name, email, phone, social links)
- Work experience with responsibilities and achievements
- Education details
- Projects with technologies used
- Skills (categorized)
- Certifications
- Achievements, languages, interests
- Volunteer experience and publications
- Extraction metadata (tokens used, cost, model)

## 🔄 Processing Flow

### Via Service Bus (Production)
```
1. User uploads resume → Storage Service
2. Storage Service saves to Blob Storage → Creates metadata → Publishes resume.staged event
3. Parsing Service receives event
4. Downloads resume from Blob Storage
5. Processes with Docling + OCR + LLM
6. Posts structured data to Storage Service
7. Storage Service updates status → Publishes resume.parsed event
```

### Via Direct API (Testing/Development)

**Option 1: Parse by ID**
```
1. POST /parse-resume?resume_metadata_id={id}
2. Fetches metadata from Storage Service
3. Downloads resume from Blob Storage
4. Processes with Docling + OCR + LLM
5. Posts structured data to Storage Service
6. Returns parsed data
```

**Option 2: Upload File**
```
1. POST /upload-resume (multipart/form-data)
2. Receives PDF file directly
3. Processes with Docling + OCR + LLM
4. Returns complete structured profile
5. No Storage Service interaction (standalone)
```

## 🏗️ Architecture

### Components

```
app/                                   # Self-contained service
├── main.py                            # FastAPI application and lifecycle
├── config.py                          # Configuration settings
├── models.py                          # Pydantic models
│
├── service_bus_subscriber.py          # Azure Service Bus integration
├── blob_client.py                     # Azure Blob Storage client
├── api_client.py                      # Storage Service HTTP client
├── docling_service.py                 # Complete parsing orchestrator
│
├── integrated_resume_processor.py     # Main processing pipeline
├── hybrid_resume_extractor.py         # Docling + OCR extractor
├── resume_processing_pipeline.py      # Section fixing and markdown
├── LLM_cleaning.py                    # Azure GPT-4o extraction
├── section_detector.py                # Section detection logic
├── correct_section_headers.py         # Header normalization
├── contact_info_extration.py          # Contact extraction
├── date_normalizer.py                 # Date parsing utilities
├── docling_text_cleaner.py            # Text cleaning
│
├── Prompts/                           # LLM prompt templates
│   └── prompts.py
│
├── requirements.txt                   # Python dependencies
├── .env.example                       # Configuration template
├── Dockerfile                         # Container configuration
├── docker-compose.yml                 # Docker orchestration
├── README.md                          # This file
└── QUICKSTART.md                      # Quick start guide
```

### Processing Pipeline

1. **Document Conversion** (Docling)
   - PDF/DOCX to structured document
   - Table extraction
   - Image handling

2. **OCR Enhancement** (EasyOCR + Tesseract)
   - Header region extraction
   - Contact information detection
   - Phone, email, LinkedIn extraction

3. **Structure Fixing**
   - Section header detection
   - Parent reference correction
   - Hierarchy validation

4. **Markdown Generation**
   - Clean, structured markdown
   - Proper formatting
   - Section preservation

5. **LLM Extraction** (Azure GPT-4o)
   - Work experience
   - Education
   - Skills
   - Projects
   - Certifications
   - Personal information

6. **Data Transformation**
   - Convert to database format
   - Date normalization
   - Field mapping

## 📊 Monitoring

### Logs
The service uses structured logging with the following format:
```
%(asctime)s - %(name)s - %(levelname)s - %(message)s
```

Configure log level in `.env`:
```env
LOG_LEVEL=INFO  # DEBUG, INFO, WARNING, ERROR
```

### Metrics
Available at `GET /metrics`:
- `total_tokens_used`: Total LLM tokens consumed
- `total_cost`: Total LLM cost in USD
- `total_resumes_processed`: Number of resumes processed
- `average_processing_time`: Average time per resume (seconds)
- `uptime_seconds`: Service uptime

## 🔧 Troubleshooting

### Service Bus Connection Issues
```
Error: Failed to start Service Bus subscriber
```
- Check `AZURE_SERVICE_BUS_CONNECTION_STRING` is correct
- Verify Service Bus namespace is accessible
- Ensure topic and subscription exist

### Blob Storage Download Failures
```
Error: Failed to download blob
```
- Verify `AZURE_STORAGE_CONNECTION_STRING`
- Check blob URL format
- Ensure container exists and is accessible

### LLM Extraction Failures
```
Warning: LLM extraction not configured
```
- Set `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`
- Verify deployment name matches Azure OpenAI deployment
- Check API version is supported

### OCR Initialization Failed
```
Error: Failed to initialize EasyOCR
```
- Install CUDA for GPU support (optional)
- Service will fallback to CPU automatically
- Ensure sufficient memory available

## 🐳 Docker Deployment

### Build Docker Image
```bash
docker build -t resume-parsing-service .
```

### Run Container
```bash
docker run -d \
  --name parsing-service \
  -p 8000:8000 \
  --env-file .env \
  resume-parsing-service
```

## 🧪 Testing

### Test Health Check
```bash
curl http://localhost:8000/health
```

### Test Direct Parsing (by ID)
```bash
# Using curl
curl -X POST "http://localhost:8000/parse-resume?resume_metadata_id=test-123"

# Using httpie
http POST "http://localhost:8000/parse-resume?resume_metadata_id=test-123"
```

### Test File Upload
```bash
# Using curl
curl -X POST "http://localhost:8000/upload-resume" \
  -F "file=@sample-resume.pdf"

# Using httpie
http --form POST http://localhost:8000/upload-resume file@sample-resume.pdf
```

### Interactive API Testing
Open Swagger UI in your browser:
```
http://localhost:8000/docs
```

## 📝 Environment Variables Reference

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `AZURE_SERVICE_BUS_CONNECTION_STRING` | Service Bus connection string | - | Yes (for events) |
| `AZURE_STORAGE_CONNECTION_STRING` | Storage connection string | - | Yes |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint URL | - | Yes (for LLM) |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key | - | Yes (for LLM) |
| `API_GATEWAY_URL` | Storage Service API URL | `http://localhost:3000` | Yes |
| `LOG_LEVEL` | Logging level | `INFO` | No |
| `ENABLE_SERVICE_BUS` | Enable Service Bus subscriber | `true` | No |
| `ENABLE_DIRECT_API` | Enable direct API endpoint | `true` | No |

## 🤝 Integration with Storage Service

This service communicates with the Storage Service API:

### Endpoints Used:
- `GET /api/resume-metadata/{id}` - Fetch resume metadata
- `PATCH /api/resume-metadata/{id}/status` - Update processing status
- `POST /api/v1/candidates/enhanced-parsed-data` - Post parsed data

### Status Flow:
```
STAGED → PARSING → PARSED (success)
                 ↘ FAILED (error)
```

## 📄 License

Copyright © 2025 QubitHire Team

## 🆘 Support

For issues or questions:
1. Check the logs: `tail -f logs/parsing-service.log`
2. Review metrics: `GET /metrics`
3. Check health: `GET /health`
4. Contact: support@qubithire.com
