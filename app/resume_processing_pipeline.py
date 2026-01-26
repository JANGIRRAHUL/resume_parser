"""
Resume Processing Pipeline
==========================

A complete system to process resume PDFs:
1. Convert PDF to Docling Document
2. Detect section headers with incorrect parent references
3. Fix hierarchy automatically
4. Convert to clean Markdown

This pipeline ensures all section headers are properly extracted regardless of resume format.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from docling.document_converter import DocumentConverter
from docling_core.types.doc.document import DoclingDocument
from docling_core.transforms.serializer.markdown import MarkdownDocSerializer


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class SectionHeaderIssue:
    """Represents a section header with an incorrect parent reference."""
    self_ref: str
    text: str
    current_parent: str
    parent_type: str  # 'picture', 'table', 'group', 'body'
    should_fix: bool


class ResumeDocumentProcessor:
    """Processes resume documents through the complete pipeline."""
    
    def __init__(self):
        self.converter = DocumentConverter()
        
    def convert_pdf_to_docling(self, pdf_path: str) -> DoclingDocument:
        """
        Step 1: Convert PDF to DoclingDocument
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            DoclingDocument object
        """
        logger.info(f"Converting PDF to DoclingDocument: {pdf_path}")
        
        result = self.converter.convert(pdf_path)
        doc = result.document
        
        logger.info(f"✅ Conversion complete - {len(doc.texts)} text items found")
        
        # Convert to dictionary for processing
        return doc.model_dump()
    
    def detect_section_header_issues(
        self, 
        doc_dict: Dict
    ) -> List[SectionHeaderIssue]:
        """
        Step 2: Detect section headers with non-body parents
        
        Scans all text items to find section headers that have:
        - Picture parents (most common issue)
        - Table parents
        - Potentially incorrect group parents
        
        Args:
            doc_dict: DoclingDocument as dictionary
            
        Returns:
            List of SectionHeaderIssue objects
        """
        logger.info("Scanning for section headers with incorrect parents...")
        
        issues = []
        
        # Get all text items
        texts = doc_dict.get('texts', [])
        
        for text_item in texts:
            # Check if it's a section header
            if text_item.get('label') != 'section_header':
                continue
                
            self_ref = text_item.get('self_ref', '')
            text_content = text_item.get('text', '')
            parent_ref = text_item.get('parent', {}).get('cref', '')
            
            # Determine parent type
            parent_type = self._get_parent_type(parent_ref)
            
            # Decide if this needs fixing
            should_fix = parent_type in ['picture', 'table']
            
            if should_fix or parent_type not in ['body', 'group']:
                issue = SectionHeaderIssue(
                    self_ref=self_ref,
                    text=text_content,
                    current_parent=parent_ref,
                    parent_type=parent_type,
                    should_fix=should_fix
                )
                issues.append(issue)
                
                if should_fix:
                    logger.warning(
                        f"Found issue: '{text_content}' ({self_ref}) "
                        f"has parent {parent_ref} (type: {parent_type})"
                    )
        
        logger.info(f"Found {len([i for i in issues if i.should_fix])} section headers that need fixing")
        return issues
    
    def _get_parent_type(self, parent_ref: str) -> str:
        """Determine the type of parent from the reference."""
        if not parent_ref:
            return 'unknown'
        if '#/body' in parent_ref:
            return 'body'
        elif '#/pictures/' in parent_ref:
            return 'picture'
        elif '#/tables/' in parent_ref:
            return 'table'
        elif '#/groups/' in parent_ref:
            return 'group'
        else:
            return 'unknown'
    
    def fix_document_hierarchy(
        self, 
        doc_dict: Dict,
        issues: List[SectionHeaderIssue]
    ) -> Dict:
        """
        Step 3: Fix document hierarchy by correcting parent references
        
        For each section header issue:
        1. Change the section header's parent to #/body
        2. Remove it from its old parent's children list
        3. Add it to body's children list in the appropriate position
        
        Args:
            doc_dict: DoclingDocument as dictionary
            issues: List of issues to fix
            
        Returns:
            Fixed document dictionary
        """
        if not issues:
            logger.info("No issues to fix - document hierarchy is correct")
            return doc_dict
        
        logger.info(f"Fixing {len([i for i in issues if i.should_fix])} section header issues...")
        
        for issue in issues:
            if not issue.should_fix:
                continue
                
            logger.info(f"Fixing: '{issue.text}' - changing parent from {issue.current_parent} to #/body")
            
            # Step 1: Change section header's parent to #/body
            self._update_section_header_parent(doc_dict, issue.self_ref)
            
            # Step 2: Remove from old parent's children
            self._remove_from_parent_children(doc_dict, issue.current_parent, issue.self_ref)
            
            # Step 3: Add to body's children (in appropriate position)
            self._add_to_body_children(doc_dict, issue.self_ref, issue.current_parent)
        
        logger.info("✅ Document hierarchy fixed")
        return doc_dict
    
    def _update_section_header_parent(self, doc_dict: Dict, self_ref: str):
        """Update a section header's parent reference to #/body."""
        texts = doc_dict.get('texts', [])
        for text_item in texts:
            if text_item.get('self_ref') == self_ref:
                # Replace the entire parent object with just cref to #/body
                text_item['parent'] = {'cref': '#/body'}
                break
    
    def _remove_from_parent_children(self, doc_dict: Dict, parent_ref: str, child_ref: str):
        """Remove a child reference from its parent's children list."""
        # Determine which collection to search
        if '#/pictures/' in parent_ref:
            collection = doc_dict.get('pictures', [])
        elif '#/tables/' in parent_ref:
            collection = doc_dict.get('tables', [])
        elif '#/groups/' in parent_ref:
            collection = doc_dict.get('groups', [])
        else:
            return
        
        # Find and update the parent
        for item in collection:
            if item.get('self_ref') == parent_ref:
                children = item.get('children', [])
                # Remove the child reference (check both cref and $ref for compatibility)
                item['children'] = [
                    child for child in children 
                    if child.get('cref') != child_ref and child.get('$ref') != child_ref
                ]
                break
    
    def _add_to_body_children(self, doc_dict: Dict, child_ref: str, old_parent_ref: str):
        """Add a child reference to body's children list in the correct position."""
        if 'body' not in doc_dict or 'children' not in doc_dict['body']:
            logger.warning("Body or body.children not found in document")
            return
        
        children = doc_dict['body']['children']
        
        # Check if already present to avoid duplicates (check both cref and $ref)
        for child in children:
            if child.get('cref') == child_ref or child.get('$ref') == child_ref:
                logger.info(f"Child {child_ref} already in body.children, skipping")
                return
        
        # Find the position where the old parent is
        insert_position = None
        for i, child in enumerate(children):
            # Check both cref and $ref for compatibility
            if child.get('cref') == old_parent_ref or child.get('$ref') == old_parent_ref:
                # Insert before the old parent
                insert_position = i
                break
        
        # Create the new child reference using cref (the correct field name)
        new_child = {'cref': child_ref}
        
        if insert_position is not None:
            # Insert at the found position
            children.insert(insert_position, new_child)
            logger.debug(f"Inserted {child_ref} at position {insert_position} before {old_parent_ref}")
        else:
            # If old parent not found in body children, append at end
            children.append(new_child)
            logger.debug(f"Appended {child_ref} at end of body.children")
    
    def convert_to_markdown(
        self, 
        doc_dict: Dict,
        output_path: Optional[str] = None
    ) -> str:
        """
        Step 4: Convert DoclingDocument to Markdown
        
        Args:
            doc_dict: Fixed DoclingDocument as dictionary
            output_path: Optional path to save the markdown
            
        Returns:
            Markdown text
        """
        logger.info("Converting to Markdown...")
        
        # Create DoclingDocument from dict
        doc = DoclingDocument.model_validate(doc_dict)
        
        # Create markdown serializer
        serializer = MarkdownDocSerializer(doc=doc)
        
        # Serialize to markdown
        result = serializer.serialize()
        markdown_text = result.text
        
        # Save if output path provided
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(markdown_text)
            logger.info(f"✅ Markdown saved to: {output_path}")
        
        # Stats
        lines = markdown_text.split('\n')
        logger.info(f"Generated {len(lines)} lines, {len(markdown_text)} characters")
        
        return markdown_text
    
    def process_resume(
        self,
        pdf_path: str,
        output_dir: Optional[str] = None,
        save_intermediate: bool = True
    ) -> Dict[str, str]:
        """
        Complete pipeline: PDF → Docling → Fix → Markdown
        
        Args:
            pdf_path: Path to the resume PDF
            output_dir: Directory to save outputs (default: same as PDF)
            save_intermediate: Whether to save intermediate JSON files
            
        Returns:
            Dictionary with paths to generated files
        """
        logger.info("="*80)
        logger.info("RESUME PROCESSING PIPELINE STARTED")
        logger.info("="*80)
        
        pdf_path = Path(pdf_path)
        output_dir = Path(output_dir) if output_dir else pdf_path.parent
        output_dir.mkdir(exist_ok=True)
        
        base_name = pdf_path.stem
        
        results = {}
        
        try:
            # Step 1: Convert PDF to Docling
            logger.info("\n[STEP 1] Converting PDF to DoclingDocument")
            doc_dict = self.convert_pdf_to_docling(str(pdf_path))
            
            # # Save original document
            # if save_intermediate:
            #     original_json_path = output_dir / f"{base_name}_original.json"
            #     with open(original_json_path, 'w', encoding='utf-8') as f:
            #         json.dump(original_doc.model_dump(by_alias=True), f, indent=2, ensure_ascii=False)
            #     results['original_json'] = str(original_json_path)
            #     logger.info(f"Saved original JSON: {original_json_path}")
            
            # Step 2: Detect issues
            logger.info("\n[STEP 2] Detecting section header issues")
            issues = self.detect_section_header_issues(doc_dict)
            
            # Step 2.5: Generate BEFORE markdown (if issues found)
            has_issues = any(i.should_fix for i in issues)
            # if has_issues:
            #     logger.info("\n[STEP 2.5] Generating BEFORE-FIX markdown for comparison")
            #     before_markdown_path = output_dir / f"{base_name}_before_fix.md"
            #     try:
            #         before_markdown = self.convert_to_markdown(doc_dict, str(before_markdown_path))
            #         results['before_markdown'] = str(before_markdown_path)
            #         logger.info(f"✅ Before-fix markdown saved: {before_markdown_path}")
            #     except Exception as e:
            #         logger.warning(f"⚠️  Could not generate before-fix markdown: {e}")
            
            # Step 3: Fix hierarchy
            logger.info("\n[STEP 3] Fixing document hierarchy")
            fixed_doc_dict = self.fix_document_hierarchy(doc_dict, issues)
            
            # # Save fixed document
            # if save_intermediate:
            #     fixed_json_path = output_dir / f"{base_name}_fixed.json"
            #     with open(fixed_json_path, 'w', encoding='utf-8') as f:
            #         json.dump(fixed_doc.model_dump(by_alias=True), f, indent=2, ensure_ascii=False)
            #     results['fixed_json'] = str(fixed_json_path)
            #     logger.info(f"Saved fixed JSON: {fixed_json_path}")
            
            # Step 4: Convert to Markdown (AFTER fixing) - Keep in memory only
            logger.info("\n[STEP 4] Converting to Markdown (after fixing)")
            # markdown_path = output_dir / f"{base_name}_after_fix.md" if has_issues else output_dir / f"{base_name}.md"
            # markdown_text = self.convert_to_markdown(fixed_doc_dict, str(markdown_path))
            # results['markdown'] = str(markdown_path)
            # results['after_markdown'] = str(markdown_path)
            
            # Generate markdown in memory only (for LLM processing)
            markdown_text = self.convert_to_markdown(fixed_doc_dict, None)  # None means don't save to file
            results['markdown_text'] = markdown_text  # Keep in memory
            
            logger.info("\n" + "="*80)
            logger.info("✅ RESUME PROCESSING COMPLETED SUCCESSFULLY")
            logger.info("="*80)
            # logger.info(f"📄 Original JSON: {results.get('original_json', 'Not saved')}")
            # logger.info(f"🔧 Fixed JSON: {results.get('fixed_json', 'Not saved')}")
            # if has_issues:
            #     logger.info(f"📝 BEFORE Fix Markdown: {results.get('before_markdown', 'Not generated')}")
            #     logger.info(f"📝 AFTER Fix Markdown: {results.get('after_markdown', 'Not generated')}")
            #     logger.info(f"💡 Compare the before/after markdown files to see the difference!")
            # else:
            #     logger.info(f"📝 Markdown: {results['markdown']}")
            logger.info(f"✅ Markdown generated in memory for LLM processing")
            logger.info("="*80)
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Error processing resume: {str(e)}", exc_info=True)
            raise


def main():
    """CLI interface for the resume processing pipeline."""
    import sys
    
    if len(sys.argv) < 2:
        print("""
╔══════════════════════════════════════════════════════════════════════════╗
║              Resume Processing Pipeline                                  ║
║         PDF → Docling → Fix Hierarchy → Markdown                         ║
╚══════════════════════════════════════════════════════════════════════════╝

Complete pipeline to process resume PDFs with automatic section header fixing.

Usage:
  python resume_processing_pipeline.py <pdf_path> [output_dir]

Examples:
  # Process single resume
  python resume_processing_pipeline.py resumes/john_doe.pdf
  
  # Process with custom output directory
  python resume_processing_pipeline.py resumes/john_doe.pdf output/
  
  # The pipeline will:
  # 1. Convert PDF to DoclingDocument
  # 2. Detect section headers with incorrect parents (e.g., pictures)
  # 3. Fix the document hierarchy automatically
  # 4. Generate clean Markdown with all section headers

Features:
  ✓ Automatic section header detection
  ✓ Intelligent hierarchy fixing
  ✓ Handles various resume formats
  ✓ Saves intermediate JSON files for debugging
  ✓ Detailed logging
""")
        sys.exit(0)
    
    pdf_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not Path(pdf_path).exists():
        print(f"❌ Error: PDF file not found: {pdf_path}")
        sys.exit(1)
    
    # Create processor and run pipeline
    processor = ResumeDocumentProcessor()
    
    try:
        results = processor.process_resume(
            pdf_path=pdf_path,
            output_dir=output_dir,
            save_intermediate=True
        )
        
        print("\n✅ Processing completed successfully!")
        print(f"\n📝 Markdown file: {results['markdown']}")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
