# Resume Parsing Service - Quick Start Guide

## 🚀 Quick Start (3 Steps)

### 1. Setup Environment
```bash
cd app
cp .env.example .env
# Edit .env with your Azure credentials
```

### 2. Install Dependencies
```bash
# Using virtual environment
source ../docling/bin/activate
pip install -r requirements.txt

# Or use the startup script
./start.sh
```

### 3. Run Service
```bash
python -m app.main
```

Service will be available at: http://localhost:8000

## 📋 Common Tasks

### Test Direct Parsing
```bash
curl -X POST "http://localhost:8000/parse-resume?resume_metadata_id=test-123"
```

### Check Service Health
```bash
curl http://localhost:8000/health
```

### View Metrics
```bash
curl http://localhost:8000/metrics
```

### View API Documentation
Open in browser: http://localhost:8000/docs

## 🔧 Configuration Checklist

- [ ] Azure Service Bus connection string
- [ ] Azure Storage connection string
- [ ] Azure OpenAI endpoint and API key
- [ ] API Gateway URL (Storage Service)
- [ ] Tesseract OCR installed
- [ ] Python 3.11+ installed

## 📝 Environment Variables (Minimal)

```env
# Required for blob download
AZURE_STORAGE_CONNECTION_STRING=your-connection-string

# Required for LLM extraction
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-api-key

# Required for API communication
API_GATEWAY_URL=http://localhost:3000

# Optional for event-driven processing
AZURE_SERVICE_BUS_CONNECTION_STRING=your-connection-string
```

## 🐛 Troubleshooting Quick Fixes

### Service won't start
```bash
# Check Python version
python3 --version  # Should be 3.11+

# Check virtual environment
source ../docling/bin/activate

# Reinstall dependencies
pip install -r requirements.txt
```

### OCR not working
```bash
# Install Tesseract
sudo apt-get install tesseract-ocr  # Ubuntu/Debian
brew install tesseract              # macOS
```

### Azure connection issues
```bash
# Test Service Bus
curl "https://<namespace>.servicebus.windows.net"

# Test Storage
curl "https://<account>.blob.core.windows.net"

# Test OpenAI
curl "https://<resource>.openai.azure.com/openai/deployments?api-version=2024-08-01-preview" \
  -H "api-key: your-key"
```

### Out of memory
```env
# Enable CPU-only mode
DOCLING_USE_CPU_ONLY=true
ENABLE_OCR_EXTRACTION=false
```

## 📊 Service Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Service info |
| `/health` | GET | Health check |
| `/metrics` | GET | Service metrics |
| `/parse-resume` | POST | Direct parsing |
| `/docs` | GET | Swagger UI |
| `/redoc` | GET | ReDoc UI |

## 🔄 Processing Modes

### Event-Driven (Production)
```env
ENABLE_SERVICE_BUS=true
AZURE_SERVICE_BUS_CONNECTION_STRING=your-connection-string
```
Listens to Service Bus for resume.staged events

### Direct API (Development/Testing)
```env
ENABLE_DIRECT_API=true
```
Use POST /parse-resume endpoint directly

### Both Modes
```env
ENABLE_SERVICE_BUS=true
ENABLE_DIRECT_API=true
```
Supports both event-driven and direct API

## 💡 Tips

1. **Development**: Use direct API mode for faster testing
2. **Production**: Use event-driven mode for scalability
3. **Debugging**: Set `LOG_LEVEL=DEBUG` for detailed logs
4. **Cost Saving**: Disable LLM if not needed: `AZURE_OPENAI_ENDPOINT=`
5. **Performance**: Use GPU if available for faster OCR

## 🔗 Related Documentation

- [README.md](README.md) - Complete documentation
- [ARCHITECTURE.md](ARCHITECTURE.md) - System architecture
- [GitHub Repo](https://github.com/QUBITWARE-IDEAHUB/QUBITHIRE) - Reference implementation

## 📞 Support

- Logs: `tail -f logs/parsing-service.log`
- Health: `curl http://localhost:8000/health`
- Metrics: `curl http://localhost:8000/metrics`
