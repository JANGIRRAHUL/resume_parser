#!/usr/bin/env python3
"""
Integrated Resume Processor
============================

Combines:
1. Resume Processing Pipeline - Fix section headers, generate clean markdown
2. Hybrid Resume Extractor - Extract contact info, phones, emails, links

Result: Complete resume data with proper structure AND comprehensive contact extraction
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any

try:
    from app.resume_processing_pipeline import ResumeDocumentProcessor
    from app.hybrid_resume_extractor import HybridResumeExtractor
except ImportError:
    from resume_processing_pipeline import ResumeDocumentProcessor
    from hybrid_resume_extractor import HybridResumeExtractor


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class IntegratedResumeProcessor:
    """Complete resume processor combining structure fixing and contact extraction."""
    
    def __init__(self):
        self.pipeline = ResumeDocumentProcessor()
        self.extractor = HybridResumeExtractor()
    
    def process_resume_complete(
        self,
        pdf_path: str,
        output_dir: Optional[str] = None,
        save_intermediate: bool = True,
        extract_contact_with_ocr: bool = True
    ) -> Dict[str, Any]:
        """
        Complete resume processing with structure fixing and contact extraction.
        
        Args:
            pdf_path: Path to the resume PDF
            output_dir: Directory to save outputs
            save_intermediate: Whether to save intermediate files
            extract_contact_with_ocr: Whether to use OCR for contact extraction
            
        Returns:
            Dictionary with all extracted data and file paths
        """
        logger.info("="*80)
        logger.info("INTEGRATED RESUME PROCESSOR STARTED")
        logger.info("="*80)
        
        pdf_path = Path(pdf_path)
        output_dir = Path(output_dir) if output_dir else pdf_path.parent
        output_dir.mkdir(exist_ok=True)
        
        base_name = pdf_path.stem
        
        results = {
            'resume_name': base_name,
            'pdf_path': str(pdf_path),
            'files': {},
            'contact_info': {},
            'statistics': {}
        }
        
        try:
            # ============================================================
            # PHASE 1: Structure Fixing & Markdown Generation
            # ============================================================
            logger.info("\n" + "="*80)
            logger.info("PHASE 1: Processing Document Structure")
            logger.info("="*80)
            
            pipeline_results = self.pipeline.process_resume(
                pdf_path=str(pdf_path),
                output_dir=str(output_dir),
                save_intermediate=save_intermediate
            )
            
            results['files'].update(pipeline_results)
            
            # Get markdown from memory (not from file since we're not saving it)
            corrected_markdown = pipeline_results.get('markdown_text', '')
            if not corrected_markdown:
                # Fallback: try to read from file if it exists
                markdown_path = pipeline_results.get('after_markdown') or pipeline_results.get('markdown')
                if markdown_path and Path(markdown_path).exists():
                    with open(markdown_path, 'r', encoding='utf-8') as f:
                        corrected_markdown = f.read()
            
            results['corrected_markdown'] = corrected_markdown
            results['statistics']['markdown_lines'] = len(corrected_markdown.splitlines())
            results['statistics']['markdown_chars'] = len(corrected_markdown)
            
            # ============================================================
            # PHASE 2: Contact Information Extraction
            # ============================================================
            logger.info("\n" + "="*80)
            logger.info("PHASE 2: Extracting Contact Information")
            logger.info("="*80)
            
            # Extract embedded links
            logger.info("\n[2.1] Extracting embedded links from PDF metadata...")
            embedded_links = self.extractor.extract_embedded_links(str(pdf_path))
            logger.info(f"✅ Found {len(embedded_links)} embedded links")
            
            # Extract contact info from corrected markdown
            logger.info("\n[2.2] Extracting contact info from corrected markdown...")
            markdown_contact = self.extractor.extract_contact_info_from_text(corrected_markdown)
            logger.info(f"✅ From markdown: {len(markdown_contact['emails'])} emails, "
                       f"{len(markdown_contact['phones'])} phones, {len(markdown_contact['links'])} links")
            
            # Extract contact info with OCR (if enabled)
            ocr_contact = {'emails': [], 'phones': [], 'combined_text': ''}
            if extract_contact_with_ocr:
                logger.info("\n[2.3] Extracting contact info with OCR (top region)...")
                try:
                    ocr_result = self.extractor.extract_contact_info_with_ocr(str(pdf_path))
                    ocr_contact = {
                        'emails': ocr_result.get('emails', []),
                        'phones': ocr_result.get('phones', []),
                        'combined_text': ocr_result.get('combined_text', '')
                    }
                    logger.info(f"✅ From OCR: {len(ocr_contact['emails'])} emails, "
                               f"{len(ocr_contact['phones'])} phones")
                except Exception as e:
                    logger.warning(f"⚠️  OCR extraction failed: {e}")
            
            # ============================================================
            # PHASE 3: Consolidate Contact Information
            # ============================================================
            logger.info("\n" + "="*80)
            logger.info("PHASE 3: Consolidating Contact Information")
            logger.info("="*80)
            
            # Combine and deduplicate emails
            all_emails = list(set(
                markdown_contact['emails'] + 
                ocr_contact['emails']
            ))
            
            # Combine and deduplicate phones
            all_phones = self._deduplicate_phones(
                markdown_contact['phones'] + 
                ocr_contact['phones']
            )
            
            # Combine and deduplicate links
            all_links = list(set(
                markdown_contact['links'] + 
                embedded_links
            ))
            
            # Store consolidated contact info
            results['contact_info'] = {
                'emails': all_emails,
                'phones': all_phones,
                'links': all_links,
                'sources': {
                    'markdown': markdown_contact,
                    'ocr': ocr_contact,
                    'embedded': embedded_links
                }
            }
            
            # Statistics
            results['statistics']['total_emails'] = len(all_emails)
            results['statistics']['total_phones'] = len(all_phones)
            results['statistics']['total_links'] = len(all_links)
            
            logger.info(f"\n✅ Consolidated Results:")
            logger.info(f"   📧 Emails: {len(all_emails)}")
            logger.info(f"   📱 Phones: {len(all_phones)}")
            logger.info(f"   🔗 Links: {len(all_links)}")
            
            # ============================================================
            # PHASE 4: Save Complete Results
            # ============================================================
            logger.info("\n" + "="*80)
            logger.info("PHASE 4: Saving Complete Results")
            logger.info("="*80)
            
            # Save comprehensive contact info JSON
            contact_json_path = output_dir / f"{base_name}_contact_info.json"
            with open(contact_json_path, 'w', encoding='utf-8') as f:
                json.dump(results['contact_info'], f, indent=2, ensure_ascii=False)
            results['files']['contact_info_json'] = str(contact_json_path)
            logger.info(f"✅ Contact info saved: {contact_json_path}")
            
            # # Save complete results summary
            # summary_json_path = output_dir / f"{base_name}_complete_summary.json"
            # summary_data = {
            #     'resume_name': base_name,
            #     'pdf_path': str(pdf_path),
            #     'contact_info': results['contact_info'],
            #     'statistics': results['statistics'],
            #     'files': results['files']
            # }
            # with open(summary_json_path, 'w', encoding='utf-8') as f:
            #     json.dump(summary_data, f, indent=2, ensure_ascii=False)
            # results['files']['summary_json'] = str(summary_json_path)
            # logger.info(f"✅ Complete summary saved: {summary_json_path}")
            
            # # Save readable contact info text file
            # contact_txt_path = output_dir / f"{base_name}_contact_info.txt"
            # with open(contact_txt_path, 'w', encoding='utf-8') as f:
            #     f.write(f"Contact Information for: {base_name}\n")
            #     f.write("="*80 + "\n\n")
            #     
            #     f.write("📧 EMAIL ADDRESSES:\n")
            #     f.write("-"*80 + "\n")
            #     for email in all_emails:
            #         f.write(f"  • {email}\n")
            #     if not all_emails:
            #         f.write("  (none found)\n")
            #     f.write("\n")
            #     
            #     f.write("📱 PHONE NUMBERS:\n")
            #     f.write("-"*80 + "\n")
            #     for phone in all_phones:
            #         f.write(f"  • {phone}\n")
            #     if not all_phones:
            #         f.write("  (none found)\n")
            #     f.write("\n")
            #     
            #     f.write("🔗 LINKS & URLS:\n")
            #     f.write("-"*80 + "\n")
            #     for link in all_links:
            #         f.write(f"  • {link}\n")
            #     if not all_links:
            #         f.write("  (none found)\n")
            #     f.write("\n")
            #     
            #     f.write("="*80 + "\n")
            #     f.write("EXTRACTION SOURCES:\n")
            #     f.write("-"*80 + "\n")
            #     f.write(f"  Markdown: {len(markdown_contact['emails'])} emails, "
            #            f"{len(markdown_contact['phones'])} phones, {len(markdown_contact['links'])} links\n")
            #     f.write(f"  OCR: {len(ocr_contact['emails'])} emails, "
            #            f"{len(ocr_contact['phones'])} phones\n")
            #     f.write(f"  Embedded: {len(embedded_links)} links\n")
            # 
            # results['files']['contact_info_txt'] = str(contact_txt_path)
            # logger.info(f"✅ Contact info text saved: {contact_txt_path}")
            
            # ============================================================
            # COMPLETION
            # ============================================================
            logger.info("\n" + "="*80)
            logger.info("✅ INTEGRATED PROCESSING COMPLETED SUCCESSFULLY")
            logger.info("="*80)
            logger.info(f"\n📄 Generated Files:")
            # logger.info(f"   • Corrected Markdown: {results['files'].get('after_markdown') or results['files'].get('markdown')}")
            logger.info(f"   • Contact Info JSON: {results['files']['contact_info_json']}")
            # logger.info(f"   • Contact Info TXT: {results['files']['contact_info_txt']}")
            # logger.info(f"   • Complete Summary: {results['files']['summary_json']}")
            
            # if 'before_markdown' in results['files']:
            #     logger.info(f"   • Before/After Comparison Available")
            
            logger.info(f"\n📊 Extraction Summary:")
            logger.info(f"   📧 {len(all_emails)} email(s)")
            logger.info(f"   📱 {len(all_phones)} phone(s)")
            logger.info(f"   🔗 {len(all_links)} link(s)")
            logger.info(f"   📝 {results['statistics']['markdown_lines']} lines of markdown")
            logger.info("="*80)
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Error during integrated processing: {str(e)}", exc_info=True)
            raise
    
    def _deduplicate_phones(self, phones: List[str]) -> List[str]:
        """Deduplicate phone numbers based on last 10 digits."""
        import re
        
        seen_numbers = set()
        unique_phones = []
        
        for phone in phones:
            # Extract digits
            digits = re.sub(r'[^\d]', '', phone)
            if len(digits) >= 10:
                # Use last 10 digits for comparison
                last_10 = digits[-10:]
                if last_10 not in seen_numbers:
                    unique_phones.append(phone)
                    seen_numbers.add(last_10)
        
        return unique_phones


def main():
    """CLI interface for the integrated resume processor."""
    import sys
    
    if len(sys.argv) < 2:
        print("""
╔══════════════════════════════════════════════════════════════════════════╗
║            Integrated Resume Processor                                   ║
║   Structure Fixing + Contact Extraction = Complete Resume Data          ║
╚══════════════════════════════════════════════════════════════════════════╝

Complete resume processing combining:
  1. Section header fixing (resume_processing_pipeline)
  2. Contact information extraction (hybrid_resume_extractor)

Usage:
  python integrated_resume_processor.py <pdf_path> [output_dir] [--no-ocr]

Examples:
  # Full processing with OCR
  python integrated_resume_processor.py resumes/john_doe.pdf
  
  # Custom output directory
  python integrated_resume_processor.py resumes/john_doe.pdf output/
  
  # Skip OCR contact extraction (faster)
  python integrated_resume_processor.py resumes/john_doe.pdf --no-ocr

Output Files:
  • *_after_fix.md - Corrected markdown with all section headers
  • *_contact_info.json - Structured contact data (emails, phones, links)
  • *_contact_info.txt - Human-readable contact information
  • *_complete_summary.json - Complete extraction results
  • *_original.json - Original Docling document
  • *_fixed.json - Fixed document hierarchy

Features:
  ✓ Automatic section header fixing
  ✓ Multi-source contact extraction (Markdown + OCR + Embedded)
  ✓ Email, phone, and link extraction
  ✓ Phone number normalization
  ✓ Deduplication across sources
  ✓ Before/after markdown comparison
  ✓ Comprehensive logging
""")
        sys.exit(0)
    
    pdf_path = sys.argv[1]
    output_dir = None
    extract_ocr = True
    
    # Parse arguments
    for arg in sys.argv[2:]:
        if arg == '--no-ocr':
            extract_ocr = False
        elif not arg.startswith('--'):
            output_dir = arg
    
    if not Path(pdf_path).exists():
        print(f"❌ Error: PDF file not found: {pdf_path}")
        sys.exit(1)
    
    # Create processor and run
    processor = IntegratedResumeProcessor()
    
    try:
        results = processor.process_resume_complete(
            pdf_path=pdf_path,
            output_dir=output_dir,
            save_intermediate=True,
            extract_contact_with_ocr=extract_ocr
        )
        
        print("\n✅ Processing completed successfully!")
        print(f"\n📝 Main files:")
        print(f"   Markdown: {results['files'].get('after_markdown') or results['files'].get('markdown')}")
        print(f"   Contact Info: {results['files']['contact_info_txt']}")
        print(f"   Summary: {results['files']['summary_json']}")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
