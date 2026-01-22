# Resume Parser with LLM Integration

A comprehensive resume parsing system that combines document processing, OCR-based extraction, and Azure OpenAI for intelligent structured data extraction from PDF resumes.

## 🚀 Features

- **Intelligent Document Processing**: Automatically fixes section header hierarchies and structure issues
- **Hybrid Extraction**: Combines Docling with specialized OCR for comprehensive contact information extraction
- **LLM-Powered Structuring**: Uses Azure OpenAI GPT-4o to extract structured data including:
  - Work Experience (with responsibilities, achievements, technologies)
  - Education History
  - Skills (technical and soft skills)
  - Projects
  - Certifications
  - Personal Information & Contact Details
- **Clean Markdown Output**: Generates properly formatted markdown from resumes
- **Multi-Format Support**: Handles various resume layouts and formats

## 📋 Prerequisites

- Python 3.8 or higher
- Azure OpenAI API access with GPT-4o deployment
- System dependencies:
  - Tesseract OCR
  - Poppler (for PDF processing)

### Installing System Dependencies

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr poppler-utils
```

**macOS:**
```bash
brew install tesseract poppler
```

**Windows:**
- Download Tesseract: https://github.com/UB-Mannheim/tesseract/wiki
- Download Poppler: http://blog.alivate.com.au/poppler-windows/

## 🔧 Installation

1. **Clone the repository:**
```bash
git clone https://github.com/JANGIRRAHUL/resume_parser.git
cd resume_parser
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables:**

Create a `.env` file in the project root with your Azure OpenAI credentials:

```env
AZURE_OPENAI_ENDPOINT=https://your-endpoint.openai.azure.com/
AZURE_OPENAI_API_KEY=your-api-key-here
AZURE_OPENAI_DEPLOYMENT_NAME=your-gpt4o-deployment-name
AZURE_OPENAI_API_VERSION=2024-08-01-preview
```

## 📁 Project Structure

```
resume_parser/
├── README.md
├── requirements.txt
├── .env                              # Your environment variables (not in repo)
│
├── resume_processing_pipeline.py     # Core document processing & structure fixing
├── hybrid_resume_extractor.py        # OCR-based contact extraction
├── integrated_resume_processor.py    # Unified processor (combines all features)
├── LLM_cleaning.py                   # Azure OpenAI integration for extraction
│
└── Prompts/
    └── prompts.py                    # LLM prompts for entity extraction
```

## 🎯 Usage

### Basic Usage

```python
from integrated_resume_processor import IntegratedResumeProcessor

# Initialize processor
processor = IntegratedResumeProcessor()

# Process a resume
results = processor.process_resume_complete(
    pdf_path="path/to/resume.pdf",
    output_dir="output/",
    save_intermediate=True,
    extract_contact_with_ocr=True
)

# Access results
print(f"Contact Info: {results['contact_info']}")
print(f"Statistics: {results['statistics']}")
print(f"Files generated: {results['files']}")
```

### Using LLM Extraction

```python
from LLM_cleaning import AzureGPT4oConfig, AzureGPT4oExtractor
from integrated_resume_processor import IntegratedResumeProcessor
import os

# Step 1: Process resume structure
processor = IntegratedResumeProcessor()
results = processor.process_resume_complete(
    pdf_path="resume.pdf",
    output_dir="output/"
)

# Step 2: Extract structured data with LLM
config = AzureGPT4oConfig(
    endpoint=os.getenv('AZURE_OPENAI_ENDPOINT'),
    api_key=os.getenv('AZURE_OPENAI_API_KEY'),
    deployment_name=os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME')
)

extractor = AzureGPT4oExtractor(config)
markdown_content = results['corrected_markdown']

# Extract structured data
structured_data = extractor.process_resume(markdown_content)

print(f"Extracted Work Experience: {len(structured_data['work_experience'])} entries")
print(f"Extracted Skills: {structured_data['skills']}")
print(f"Total Cost: ${extractor.total_cost:.4f}")
```

### Individual Module Usage

**1. Document Processing Only:**
```python
from resume_processing_pipeline import ResumeDocumentProcessor

processor = ResumeDocumentProcessor()
results = processor.process_resume(
    pdf_path="resume.pdf",
    output_dir="output/"
)
```

**2. Contact Extraction Only:**
```python
from hybrid_resume_extractor import HybridResumeExtractor

extractor = HybridResumeExtractor()
contact_info = extractor.extract_complete(
    pdf_path="resume.pdf",
    extract_with_ocr=True
)
```

## 🔑 Key Components

### 1. Resume Processing Pipeline
Handles PDF conversion, section header detection and fixing, and markdown generation.

### 2. Hybrid Resume Extractor
Combines Docling's document understanding with specialized OCR to extract:
- Email addresses
- Phone numbers (with international format detection)
- LinkedIn profiles
- GitHub profiles
- Personal websites
- Other URLs

### 3. Integrated Resume Processor
Combines both structure fixing and contact extraction into a single unified workflow.

### 4. LLM Cleaning (Azure OpenAI Integration)
Extracts structured entities using Azure GPT-4o:
- Work Experience (with detailed responsibilities and achievements)
- Education (degrees, institutions, dates, GPA)
- Skills (categorized by type)
- Projects (with descriptions and technologies)
- Certifications
- Personal Information

## 📊 Output Format

The parser generates structured JSON output:

```json
{
  "personal_info": {
    "name": "John Doe",
    "email": "john@example.com",
    "phone": "+1-234-567-8900",
    "location": "San Francisco, CA"
  },
  "work_experience": [
    {
      "company": "Tech Corp",
      "title": "Senior Software Engineer",
      "start_date": "2020-01-01",
      "end_date": null,
      "is_current": true,
      "responsibilities": [...],
      "achievements": [...],
      "technologies_used": ["Python", "AWS", "Docker"]
    }
  ],
  "education": [...],
  "skills": {...},
  "projects": [...],
  "certifications": [...]
}
```

## ⚙️ Configuration

### GPU/CPU Selection
The hybrid extractor automatically detects GPU availability. To force CPU mode:

```python
extractor = HybridResumeExtractor()
converter = extractor.create_docling_converter(use_cpu_only=True)
```

### LLM Parameters
Adjust temperature and token limits in [LLM_cleaning.py](LLM_cleaning.py):

```python
response = self.client.chat.completions.create(
    model=self.deployment,
    temperature=0.1,  # Lower = more consistent
    # max_tokens=2000  # Uncomment to limit response length
)
```

## 🛠️ Troubleshooting

**Issue: "ModuleNotFoundError: No module named 'docling'"**
- Solution: Ensure all dependencies are installed: `pip install -r requirements.txt`

**Issue: OCR not working**
- Solution: Install system dependencies (Tesseract, Poppler) as mentioned in Prerequisites

**Issue: "CUDA out of memory"**
- Solution: Use CPU mode or reduce batch size in GPU processing

**Issue: Azure OpenAI connection errors**
- Solution: Verify your `.env` file has correct credentials and endpoint

## 📝 Dependencies

Major dependencies (see [requirements.txt](requirements.txt) for full list):
- `docling>=1.0.0` - Document processing
- `openai>=1.0.0` - Azure OpenAI integration
- `torch>=2.0.0` - ML framework
- `easyocr>=1.6.0` - OCR engine
- `PyMuPDF>=1.23.0` - PDF processing
- `python-dotenv>=1.0.0` - Environment management

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Commit your changes: `git commit -m "Add some feature"`
4. Push to the branch: `git push origin feature/your-feature-name`
5. Open a Pull Request

## 📄 License

This project is open-source and available for use and modification.

## 🔗 Links

- GitHub Repository: https://github.com/JANGIRRAHUL/resume_parser
- Report Issues: https://github.com/JANGIRRAHUL/resume_parser/issues

## 👤 Author

Rahul Jangir

## 🙏 Acknowledgments

- Built with [Docling](https://github.com/DS4SD/docling) for document processing
- Powered by Azure OpenAI GPT-4o
- Uses EasyOCR and Tesseract for text extraction

---

**Note**: This parser requires Azure OpenAI API access. Costs depend on your usage and Azure pricing.
