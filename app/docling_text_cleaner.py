"""
Docling Text Cleaner: Clean messy output from Docling service
Removes markdown artifacts, HTML comments, table noise, and restructures text
"""
import re
from typing import Dict, List


class DoclingTextCleaner:
    """
    Cleans messy text extracted from Docling service.
    Removes markdown tables, HTML comments, and other artifacts.
    """
    
    def __init__(self):
        # Patterns for cleaning
        self.patterns_to_remove = [
            r'<!--\s*image\s*-->',  # HTML image comments
            r'<!--.*?-->',  # Any HTML comments
            r'\|\s*-+\s*\|',  # Table separator rows like |---|---|
            r'^\s*\|+\s*$',  # Empty table rows (just pipes)
        ]
        
    def clean_docling_output(self, raw_text: str) -> str:
        """
        Main cleaning function - removes all markdown/HTML artifacts
        
        Args:
            raw_text: Raw text from docling service
            
        Returns:
            Cleaned text with proper formatting
        """
        if not raw_text or not isinstance(raw_text, str):
            return ""
        
        text = raw_text
        
        # Step 1: Remove HTML comments
        text = self._remove_html_comments(text)
        
        # Step 2: Clean markdown tables
        text = self._clean_markdown_tables(text)
        
        # Step 3: Remove excessive whitespace
        text = self._normalize_whitespace(text)
        
        # Step 4: Fix common formatting issues
        text = self._fix_formatting_issues(text)
        
        # Step 5: Remove duplicate consecutive lines
        text = self._remove_duplicate_lines(text)
        
        return text.strip()
    
    def _remove_html_comments(self, text: str) -> str:
        """Remove HTML comments like <!-- image -->"""
        text = re.sub(r'<!--\s*image\s*-->', '', text, flags=re.IGNORECASE)
        text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
        return text
    
    def _clean_markdown_tables(self, text: str) -> str:
        """
        Clean markdown table artifacts while preserving actual content.
        Converts table content to clean text format.
        """
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Skip pure separator rows (|---|---|)
            if re.match(r'^\s*\|[\s\-|]+\|?\s*$', line):
                continue
            
            # Check if this line contains table markup
            if '|' in line:
                # Extract all content between pipes
                cells = [cell.strip() for cell in line.split('|')]
                # Filter out empty cells and pure whitespace
                meaningful_cells = [
                    cell for cell in cells 
                    if cell and not re.match(r'^[\s\-]+$', cell) and cell.strip()
                ]
                
                # If we found meaningful content, add each cell as a line
                if meaningful_cells:
                    for cell in meaningful_cells:
                        # Skip if it's just whitespace or dashes
                        if cell and len(cell.strip()) > 0:
                            cleaned_lines.append(cell)
            else:
                # Regular line - keep as is
                if line.strip():
                    cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _deduplicate_list(self, items: List[str]) -> List[str]:
        """Remove duplicates while preserving order"""
        seen = set()
        result = []
        for item in items:
            item_lower = item.lower().strip()
            if item_lower and item_lower not in seen:
                seen.add(item_lower)
                result.append(item)
        return result
    
    def _normalize_whitespace(self, text: str) -> str:
        """Remove excessive whitespace and normalize spacing"""
        # Replace multiple spaces with single space
        text = re.sub(r' {2,}', ' ', text)
        
        # Replace multiple blank lines with single blank line
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        # Remove trailing whitespace from each line
        lines = [line.rstrip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        return text
    
    def _fix_formatting_issues(self, text: str) -> str:
        """Fix common formatting issues"""
        # Fix escaped underscores (\_)
        text = text.replace('\\_', '_')
        
        # Fix multiple underscores
        text = re.sub(r'_{2,}', '_', text)
        
        # Fix character encoding issues
        replacements = {
            '&amp;': '&',
            '&quot;': '"',
            '&apos;': "'",
            '&lt;': '<',
            '&gt;': '>',
            '\u00a0': ' ',  # Non-breaking space
            '\u2013': '-',  # En dash
            '\u2014': '-',  # Em dash
            '\u2018': "'",  # Left single quote
            '\u2019': "'",  # Right single quote
            '\u201c': '"',  # Left double quote
            '\u201d': '"',  # Right double quote
            '\u2022': '-',  # Bullet point
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        return text
    
    def _remove_duplicate_lines(self, text: str) -> str:
        """Remove consecutive duplicate lines"""
        lines = text.split('\n')
        cleaned = []
        prev_line = None
        
        for line in lines:
            line_stripped = line.strip()
            # Keep line if it's different from previous or if it's empty (preserves paragraph breaks)
            if not line_stripped or line_stripped != prev_line:
                cleaned.append(line)
                if line_stripped:  # Only update prev_line for non-empty lines
                    prev_line = line_stripped
        
        return '\n'.join(cleaned)
    
    def extract_structured_sections(self, cleaned_text: str) -> Dict[str, str]:
        """
        Extract common resume sections from cleaned text
        
        Returns:
            Dictionary with section names as keys and section content as values
        """
        sections = {}
        
        # Common section headers to look for
        section_patterns = {
            'contact': r'(Contact|Contact Information)',
            'summary': r'(Summary|Professional Summary|Profile|Objective)',
            'skills': r'(Skills|Technical Skills|Core Competencies)',
            'experience': r'(Work History|Work Experience|Professional Experience|Experience|Employment History)',
            'education': r'(Education|Academic Background|Qualifications)',
            'projects': r'(Projects|Key Projects)',
            'certifications': r'(Certifications|Certificates|Professional Certifications)',
            'interests': r'(Interests|Hobbies|Personal Interests)',
        }
        
        lines = cleaned_text.split('\n')
        current_section = None
        current_content = []
        
        for line in lines:
            line_stripped = line.strip()
            
            # Check if this line is a section header
            matched_section = None
            for section_key, pattern in section_patterns.items():
                if re.match(f'^{pattern}\\s*$', line_stripped, re.IGNORECASE):
                    matched_section = section_key
                    break
            
            if matched_section:
                # Save previous section
                if current_section and current_content:
                    sections[current_section] = '\n'.join(current_content).strip()
                
                # Start new section
                current_section = matched_section
                current_content = []
            elif current_section:
                # Add to current section
                if line_stripped:
                    current_content.append(line)
        
        # Save last section
        if current_section and current_content:
            sections[current_section] = '\n'.join(current_content).strip()
        
        return sections
    
    def get_cleaning_stats(self, original: str, cleaned: str) -> Dict:
        """Get statistics about the cleaning process"""
        return {
            'original_length': len(original),
            'cleaned_length': len(cleaned),
            'chars_removed': len(original) - len(cleaned),
            'reduction_percentage': round((1 - len(cleaned) / len(original)) * 100, 2) if len(original) > 0 else 0,
            'original_lines': original.count('\n') + 1,
            'cleaned_lines': cleaned.count('\n') + 1,
        }


def demo_cleaning():
    """Demo function to show before/after cleaning"""
    
    # Sample messy docling output
    messy_text = """Ritesh Jangir

Mobility Consultant

| | <!-- image -->   | Contact   | |------------------|-----------|
  Address  Bangalore, Karnataka, 302016
  Phone  9460444558
  E-mail  ritesh\\_jangir@hotmail.com

| <!-- image -->   | Skills   | |------------------|----------|
| Time management, people management, coordination skills and negotiation skills
| <!-- image -->   | |----------------------------------------------------------------------------------|------------------|
| Active Directory   | <!-- image -->   | |--------------------|------------------|

Work History

Dec 2019 - Current
Intune Consultant
ITC Infotech, Bangalore, Karnataka
- Creating group architecture on Microsoft Azure for Intune device management.
- Onboarding Windows 10 devices for Windows Autopilot provisioning."""

    cleaner = DoclingTextCleaner()
    cleaned = cleaner.clean_docling_output(messy_text)
    stats = cleaner.get_cleaning_stats(messy_text, cleaned)
    
    print("="*80)
    print("BEFORE CLEANING:")
    print("="*80)
    print(messy_text)
    print("\n" + "="*80)
    print("AFTER CLEANING:")
    print("="*80)
    print(cleaned)
    print("\n" + "="*80)
    print("STATS:")
    print("="*80)
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    demo_cleaning()
