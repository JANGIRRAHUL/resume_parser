#!/usr/bin/env python3
"""
Hybrid Resume Extractor
Combines Docling for main content with specialized OCR for header regions
"""

import os
import re
import json
import gc
import torch
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pytesseract
import easyocr
from pdf2image import convert_from_path
import fitz  # PyMuPDF
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import PictureItem, TableItem, TextItem
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions, 
    OcrAutoOptions, 
    TableFormerMode,
    TableStructureOptions,
    TesseractOcrOptions
)
from docling.backend.docling_parse_v2_backend import DoclingParseV2DocumentBackend

class HybridResumeExtractor:
    """Hybrid resume extractor combining Docling with specialized OCR"""
    
    def __init__(self):
        # Set PyTorch memory configuration
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        
        self.easyocr_reader = None
        self._init_easyocr()
    
    def cleanup_memory(self):
        """Clean up GPU memory"""
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            print(f"Memory cleanup warning: {e}")
    
    def _init_easyocr(self):
        """Initialize EasyOCR reader with CPU fallback"""
        try:
            # Try GPU first, fallback to CPU if memory issues
            try:
                self.easyocr_reader = easyocr.Reader(['en'], gpu=True)
                print("EasyOCR initialized successfully with GPU")
            except Exception as gpu_error:
                print(f"GPU initialization failed, falling back to CPU: {gpu_error}")
                self.easyocr_reader = easyocr.Reader(['en'], gpu=False)
                print("EasyOCR initialized successfully with CPU")
        except Exception as e:
            print(f"Failed to initialize EasyOCR: {e}")
            self.easyocr_reader = None
    
    def create_docling_converter(self, use_cpu_only=False):
        """Create optimized Docling converter with CPU fallback"""
        # Configure OCR options for better text extraction
        ocr_options = OcrAutoOptions(
            lang=["english"],
            force_full_page_ocr=True,
            bitmap_area_threshold=0.001
        )
        
        # Configure table structure options
        table_structure_options = TableStructureOptions(
            do_cell_matching=True,
            mode=TableFormerMode.ACCURATE
        )
        
        # Configure pipeline options with reduced memory usage
        pipeline_options = PdfPipelineOptions(
            do_ocr=True,
            ocr_options=ocr_options,
            do_table_structure=True,
            table_structure_options=table_structure_options,
            do_code_enrichment=False,
            do_formula_enrichment=False,
            do_picture_classification=True,  # Disable to save memory
            do_picture_description=True,     # Disable to save memory
            generate_page_images=False,       # Disable to save memory
            generate_picture_images=False,    # Disable to save memory
            images_scale=1.0,                 # Reduce scale to save memory
            document_timeout=300.0
        )
        
        # Create format options
        format_options = {
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                backend=DoclingParseV2DocumentBackend
            )
        }
        
        return DocumentConverter(format_options=format_options)
    
    def create_simple_docling_converter(self):
        """Create simple Docling converter with minimal processing"""
        # Create format options with default settings
        format_options = {
            InputFormat.PDF: PdfFormatOption()
        }
        
        return DocumentConverter(format_options=format_options)
    
    def extract_contact_region(self, pdf_path: str, page_num: int = 0) -> Optional[np.ndarray]:
        """Extract contact information region (top 30% of the page)"""
        try:
            # Convert PDF to image
            images = convert_from_path(pdf_path, first_page=page_num+1, last_page=page_num+1, dpi=300)
            if not images:
                return None
            
            # Convert PIL image to numpy array
            img_array = np.array(images[0])
            
            # Define contact region (top 30% of the page where contact info usually is)
            height, width = img_array.shape[:2]
            contact_height = int(height * 0.30)
            
            # Extract contact region
            contact_region = img_array[:contact_height, :]
            
            return contact_region
            
        except Exception as e:
            print(f"Error extracting contact region: {e}")
            return None
    
    
    def extract_contact_info_with_ocr(self, pdf_path: str) -> Dict[str, Any]:
        """Extract contact information using OCR on contact region"""
        try:
            # Extract contact region
            contact_region = self.extract_contact_region(pdf_path)
            
            if contact_region is None:
                return {'combined_text': '', 'emails': [], 'phones': []}
            
            print("Processing contact region with OCR...")
            
            # Try both OCR methods
            tesseract_text = self.extract_text_with_tesseract(contact_region)
            easyocr_text = self.extract_text_with_easyocr(contact_region)
            
            # Combine texts
            combined_text = f"{tesseract_text}\n{easyocr_text}"
            
            # Extract contact information from the combined text
            emails = self.extract_emails_from_text(combined_text)
            phones = self.extract_phones_from_text(combined_text)
            
            return {
                'combined_text': combined_text,
                'tesseract_text': tesseract_text,
                'easyocr_text': easyocr_text,
                'emails': emails,
                'phones': phones
            }
            
        except Exception as e:
            print(f"Error with contact OCR extraction: {e}")
            return {'combined_text': '', 'emails': [], 'phones': []}
    
    def extract_text_with_tesseract(self, image: np.ndarray) -> str:
        """Extract text using Tesseract OCR"""
        try:
            # Configure Tesseract for contact information
            custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@.-+() '
            
            # Extract text
            text = pytesseract.image_to_string(image, config=custom_config)
            
            return text.strip()
            
        except Exception as e:
            print(f"Error with Tesseract OCR: {e}")
            return ""
    
    def extract_text_with_easyocr(self, image: np.ndarray) -> str:
        """Extract text using EasyOCR"""
        try:
            if self.easyocr_reader is None:
                return ""
            
            # Extract text
            results = self.easyocr_reader.readtext(image)
            
            # Combine all detected text
            text_parts = []
            for (bbox, text, confidence) in results:
                if confidence > 0.5:  # Only include high-confidence detections
                    text_parts.append(text)
            
            return " ".join(text_parts)
            
        except Exception as e:
            print(f"Error with EasyOCR: {e}")
            return ""
    
    def extract_emails_from_text(self, text: str) -> List[str]:
        """Extract email addresses from text"""
        # Clean up escaped underscores from markdown
        cleaned_text = text.replace('\\_', '_')
        
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, cleaned_text)
        return list(set(emails))  # Remove duplicates
    
    def extract_phones_from_text(self, text: str) -> List[str]:
        """Extract phone numbers from text"""
        # Phone number patterns (Indian and international)
        phone_patterns = [
            r'\+91[\s-]?[6-9]\d{9}',  # Indian mobile with +91
            r'91[\s-]?[6-9]\d{9}',    # Indian mobile with 91
            r'[6-9]\d{9}',             # Indian mobile (10 digits starting with 6-9)
            r'\+1[\s-]?\d{3}[\s-]?\d{3}[\s-]?\d{4}',  # US format
            r'\d{3}[\s-]?\d{3}[\s-]?\d{4}',  # General 10-digit format
            r'\+[\d]{1,3}[\s-]?[\d]{6,14}',  # International format
        ]
        
        phones = []
        for pattern in phone_patterns:
            matches = re.findall(pattern, text)
            phones.extend(matches)
        
        # Normalize and deduplicate
        normalized_phones = []
        for phone in phones:
            normalized = self.normalize_phone_number(phone)
            if normalized not in normalized_phones:
                normalized_phones.append(normalized)
        
        return normalized_phones
    
    def normalize_phone_number(self, phone: str) -> str:
        """Normalize phone number to a standard format"""
        # Remove all non-digit characters except +
        cleaned = re.sub(r'[^\d+]', '', phone)
        
        # Handle different formats
        if cleaned.startswith('+91'):
            # Indian number with country code
            digits = cleaned[3:]  # Remove +91
            if len(digits) == 10:
                return f"+91-{digits}"
        elif cleaned.startswith('91') and len(cleaned) == 12:
            # Indian number with country code but no +
            digits = cleaned[2:]  # Remove 91
            if len(digits) == 10:
                return f"+91-{digits}"
        elif cleaned.startswith('1') and len(cleaned) == 11:
            # US number with country code
            digits = cleaned[1:]  # Remove 1
            if len(digits) == 10:
                return f"+1-{digits}"
        elif len(cleaned) == 10:
            # 10 digit number - Indian mobile numbers start with 6,7,8,9
            if cleaned[0] in '6789':
                return f"+91-{cleaned}"
            # For other numbers, check if original had Indian context
            else:
                # If original had +91 or 91, use Indian format
                if '+91' in phone or phone.startswith('91'):
                    return f"+91-{cleaned}"
                # If original had +1 or starts with 1, use US format
                elif '+1' in phone or phone.startswith('1'):
                    return f"+1-{cleaned}"
                # Default to Indian for numbers starting with 6-9
                elif cleaned[0] in '6789':
                    return f"+91-{cleaned}"
                # For other cases, prefer Indian format as default
                else:
                    return f"+91-{cleaned}"
        
        # Return original if can't normalize
        return phone
    
    def extract_embedded_links(self, pdf_path: str) -> List[str]:
        """Extract embedded hyperlinks from PDF using PyMuPDF"""
        embedded_links = []
        
        try:
            # Open PDF with PyMuPDF
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Get all links on the page
                links = page.get_links()
                
                for link in links:
                    if 'uri' in link:
                        url = link['uri']
                        # Clean and validate the URL
                        if self._is_valid_url(url):
                            embedded_links.append(url)
                
                # Also try to get annotations (another way links might be stored)
                annotations = page.annots()
                for annot in annotations:
                    if annot.type[0] == 8:  # Link annotation
                        if hasattr(annot, 'uri') and annot.uri:
                            url = annot.uri
                            if self._is_valid_url(url):
                                embedded_links.append(url)
            
            doc.close()
            
        except Exception as e:
            print(f"Error extracting embedded links: {e}")
        
        # Remove duplicates and return
        return list(set(embedded_links))
    
    def _is_valid_url(self, url: str) -> bool:
        """Validate if a URL is worth extracting"""
        if not url or len(url) < 4:
            return False
        
        # Must start with http or be a common domain
        if not (url.startswith('http') or 
                any(domain in url.lower() for domain in ['github.com', 'linkedin.com', 'twitter.com', 'facebook.com', 'instagram.com', 'medium.com', 'stackoverflow.com', 'youtube.com', 'portfolio'])):
            return False
        
        # Exclude common false positives
        false_positives = {
            'mailto:', 'tel:', 'javascript:', 'data:', 'file:',
            'node.js', 'react.js', 'vue.js', 'angular.js'
        }
        
        url_lower = url.lower()
        for fp in false_positives:
            if fp in url_lower:
                return False
        
        return True
    
    def extract_contact_info_from_text(self, text: str) -> Dict[str, List[str]]:
        """Extract contact information from text using improved patterns"""
        
        # Clean up escaped characters from markdown before extraction
        # Replace \\_ with _ to handle escaped underscores in markdown
        cleaned_text = text.replace('\\_', '_')
        
        # Enhanced email pattern
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
        
        # Enhanced URL/link patterns - more precise to avoid false positives
        url_patterns = [
            r'https?://[^\s<>"{}|\\^`\[\]]+',  # HTTP/HTTPS URLs
            r'www\.[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:/[^\s<>"{}|\\^`\[\]]*)?',  # www URLs
            r'(?:linkedin|github|twitter|facebook|instagram|medium|stackoverflow|youtube|portfolio)\.com/[^\s<>"{}|\\^`\[\]]+',  # Social media profiles
            r'[a-zA-Z0-9.-]+\.(?:com|org|net|edu|gov|in|co|io|me|dev)(?:/[^\s<>"{}|\\^`\[\]]*)?',  # Domain names with common TLDs
        ]
        
        # Enhanced phone patterns - order matters! More specific patterns first
        phone_patterns = [
            r'\+91[-.\s]?[0-9]{10}',  # Indian format with +91
            r'91[-.\s]?[0-9]{10}',     # Indian format with 91 (no +)
            r'\+1[-.\s]?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}',  # US format with +1
            r'1[-.\s]?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}',    # US format with 1 (no +)
            r'\+?[0-9]{1,4}[-.\s]?[0-9]{3,4}[-.\s]?[0-9]{3,4}[-.\s]?[0-9]{3,4}',  # International
            r'\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}',  # Simple US format
            r'[0-9]{3}[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}',  # Basic format
            r'[0-9]{10}',  # 10 digit number
        ]
        
        # Extract emails - return all found emails
        emails = re.findall(email_pattern, cleaned_text)
        email_list = list(set(emails))  # Remove duplicates but keep all unique emails
        
        # Extract URLs/links - return all found links
        links = []
        for pattern in url_patterns:
            links.extend(re.findall(pattern, cleaned_text))
        
        # Clean and deduplicate links
        cleaned_links = []
        seen_links = set()
        
        # Common false positives to exclude
        false_positives = {
            'node.js', 'react.js', 'vue.js', 'angular.js', 'express.js',
            'b.tech', 'm.tech', 'b.e', 'm.e', 'b.sc', 'm.sc',
            'c++', 'c#', 'java', 'python', 'javascript', 'typescript',
            'html', 'css', 'sql', 'mongodb', 'mysql', 'postgresql'
        }
        
        for link in links:
            # Clean up the link
            cleaned_link = link.strip().lower()
            # Remove trailing punctuation that might have been captured
            cleaned_link = re.sub(r'[.,;:!?]+$', '', cleaned_link)
            
            # Skip if it's a known false positive
            if cleaned_link in false_positives:
                continue
            
            # Normalize www links to include http://
            if cleaned_link.startswith('www.'):
                cleaned_link = 'http://' + cleaned_link
            
            # Only add if it's a valid length, not already seen, and looks like a real URL
            if (len(cleaned_link) > 4 and 
                cleaned_link not in seen_links and 
                (cleaned_link.startswith('http') or '.' in cleaned_link)):
                cleaned_links.append(cleaned_link)
                seen_links.add(cleaned_link)
        
        # Extract phone numbers
        phones = []
        for pattern in phone_patterns:
            phones.extend(re.findall(pattern, cleaned_text))
        
        # Normalize and deduplicate phone numbers - return all unique numbers
        normalized_phones = []
        seen_numbers = set()
        
        for phone in phones:
            normalized = self.normalize_phone_number(phone)
            # Extract just the digits for comparison (last 10 digits)
            digits_only = re.sub(r'[^\d]', '', normalized)
            if len(digits_only) >= 10:
                # Use last 10 digits for comparison to avoid duplicates
                last_10_digits = digits_only[-10:]
                if last_10_digits not in seen_numbers:
                    normalized_phones.append(normalized)
                    seen_numbers.add(last_10_digits)
        
        return {
            'emails': email_list,
            'phones': normalized_phones,
            'links': cleaned_links
        }
    
    def extract_with_docling(self, pdf_path: str) -> Dict:
        """Extract content using Docling with memory management"""
        converters_to_try = [
            ("Simple Docling", self.create_simple_docling_converter),
            ("Optimized Docling", lambda: self.create_docling_converter(use_cpu_only=True))
        ]
        
        for converter_name, converter_func in converters_to_try:
            try:
                print(f"Trying {converter_name}...")
                converter = converter_func()
                result = converter.convert(pdf_path)
                
                # Get markdown text
                markdown_text = result.document.export_to_markdown()
                
                # Extract contact info from Docling text
                docling_contact_info = self.extract_contact_info_from_text(markdown_text)
                
                print(f"{converter_name} succeeded!")
                return {
                    'text': markdown_text,
                    'contact_info': docling_contact_info,
                    'document_structure': {
                        'tables': len([item for item in result.document.iterate_items() if isinstance(item, TableItem)]),
                        'text_items': len([item for item in result.document.iterate_items() if isinstance(item, TextItem)]),
                        'pictures': len([item for item in result.document.iterate_items() if isinstance(item, PictureItem)])
                    },
                    'converter_used': converter_name
                }
                
            except Exception as e:
                print(f"Error with {converter_name}: {e}")
                self.cleanup_memory()  # Clean up memory after each failed attempt
                continue
        
        print("All Docling converters failed")
        return {'text': '', 'contact_info': {'emails': [], 'phones': [], 'links': []}, 'document_structure': {}, 'converter_used': 'None'}
    
    
    
    
    def extract_all_text_data(self, pdf_path: str) -> Dict[str, Any]:
        """Extract all text data using Docling and contact OCR"""
        print(f"Extracting text data from: {pdf_path}")
        
        # Extract embedded links first
        print("Extracting embedded links...")
        embedded_links = self.extract_embedded_links(pdf_path)
        print(f"Found {len(embedded_links)} embedded links")
        
        # Extract with Docling
        print("Extracting with Docling...")
        docling_result = self.extract_with_docling(pdf_path)
        self.cleanup_memory()
        
        # Extract contact information with OCR
        print("Extracting contact information with OCR...")
        contact_ocr_result = self.extract_contact_info_with_ocr(pdf_path)
        self.cleanup_memory()
        
        # Combine all text sources
        all_text_sources = {
            'docling_text': docling_result.get('text', ''),
            'contact_ocr_text': contact_ocr_result.get('combined_text', ''),
            'embedded_links': embedded_links,
            'contact_info': {
                'emails': contact_ocr_result.get('emails', []),
                'phones': contact_ocr_result.get('phones', [])
            }
        }
        
        # Create comprehensive text data
        comprehensive_text = "\n\n".join([
            f"=== DOCLING EXTRACTION ===\n{docling_result.get('text', '')}",
            f"=== CONTACT OCR EXTRACTION ===\n{contact_ocr_result.get('combined_text', '')}",
            f"=== EMBEDDED LINKS ===\n" + "\n".join(embedded_links)
        ])
        
        return {
            'text_sources': all_text_sources,
            'extraction_summary': {
                'docling_text_length': len(docling_result.get('text', '')),
                'contact_ocr_text_length': len(contact_ocr_result.get('combined_text', '')),
                'embedded_links_count': len(embedded_links),
                'total_text_length': len(comprehensive_text),
                'contact_info': {
                    'emails_found': len(contact_ocr_result.get('emails', [])),
                    'phones_found': len(contact_ocr_result.get('phones', []))
                }
            }
        }