from dateutil import parser
import re
from datetime import datetime
import datefinder  # NLP-based date extraction

class IntelligentDateNormalizer:
    """
    Handle all date format variations using hybrid approach.
    """
    
    def __init__(self):
        # Common relative date patterns
        self.relative_patterns = {
            'present': ['present', 'current', 'ongoing', 'now', 'till date', 'to date'],
            'expected': ['expected', 'anticipated', 'graduating'],
        }
        
        # Month abbreviations (multilingual support)
        self.month_mappings = {
            'en': {
                'jan': '01', 'feb': '02', 'mar': '03', 'apr': '04',
                'may': '05', 'jun': '06', 'jul': '07', 'aug': '08',
                'sep': '09', 'oct': '10', 'nov': '11', 'dec': '12'
            },
            # Add other languages as needed
        }
    
    def normalize_single_date(self, date_str: str) -> dict:
        """
        Normalize a single date string to ISO 8601 format.
        
        Returns:
            {
                'normalized': 'YYYY-MM-DD' or None,
                'is_relative': bool,
                'relative_type': 'present'/'expected'/None,
                'original': str,
                'confidence': float
            }
        """
        date_str_clean = date_str.strip().lower()
        
        # Check for relative dates
        for rel_type, patterns in self.relative_patterns.items():
            if any(pattern in date_str_clean for pattern in patterns):
                return {
                    'normalized': None,
                    'is_relative': True,
                    'relative_type': rel_type,
                    'original': date_str,
                    'confidence': 1.0
                }
        
        # Strategy 1: Try dateutil parser (handles most formats)
        try:
            parsed = parser.parse(date_str, fuzzy=True)
            return {
                'normalized': parsed.strftime('%Y-%m-%d'),
                'is_relative': False,
                'relative_type': None,
                'original': date_str,
                'confidence': 0.95
            }
        except:
            pass
        
        # Strategy 2: Custom regex patterns for common resume formats
        patterns = [
            # May'24, Jan'20
            (r"([A-Za-z]{3})'(\d{2})", lambda m: self._convert_month_year(m.group(1), m.group(2))),
            # 05/2024, 5/24
            (r"(\d{1,2})/(\d{2,4})", lambda m: self._convert_mm_yyyy(m.group(1), m.group(2))),
            # 2024-05, 2024/05
            (r"(\d{4})[-/](\d{2})", lambda m: f"{m.group(1)}-{m.group(2)}-01"),
            # Just year: 2024
            (r"^(\d{4})$", lambda m: f"{m.group(1)}-01-01"),
        ]
        
        for pattern, converter in patterns:
            match = re.search(pattern, date_str)
            if match:
                try:
                    normalized = converter(match)
                    return {
                        'normalized': normalized,
                        'is_relative': False,
                        'relative_type': None,
                        'original': date_str,
                        'confidence': 0.85
                    }
                except:
                    continue
        
        # Strategy 3: Use datefinder (NLP-based)
        matches = list(datefinder.find_dates(date_str))
        if matches:
            return {
                'normalized': matches[0].strftime('%Y-%m-%d'),
                'is_relative': False,
                'relative_type': None,
                'original': date_str,
                'confidence': 0.75
            }
        
        # Failed to parse
        return {
            'normalized': None,
            'is_relative': False,
            'relative_type': None,
            'original': date_str,
            'confidence': 0.0
        }
    
    def _convert_month_year(self, month_abbr: str, year_short: str) -> str:
        """Convert May'24 → 2024-05-01"""
        month_map = self.month_mappings['en']
        month = month_map.get(month_abbr.lower()[:3], '01')
        year = f"20{year_short}" if len(year_short) == 2 else year_short
        return f"{year}-{month}-01"
    
    def _convert_mm_yyyy(self, month: str, year: str) -> str:
        """Convert 5/24 → 2024-05-01"""
        month_padded = month.zfill(2)
        year_full = f"20{year}" if len(year) == 2 else year
        return f"{year_full}-{month_padded}-01"
    
    def extract_date_range(self, text: str) -> dict:
        """
        Extract start and end dates from a range string.
        Handles: "May 2020 - Present", "2020-01 to 2023-05", etc.
        
        Returns:
            {
                'start_date': {...},
                'end_date': {...},
                'duration_months': int or None
            }
        """
        # Common separators: -, to, –, —, until, through
        separators = [' - ', ' to ', ' – ', ' — ', ' until ', ' through ', '–', '—']
        
        parts = None
        for sep in separators:
            if sep in text:
                parts = text.split(sep)
                break
        
        if not parts or len(parts) != 2:
            # Single date, no range
            single_date = self.normalize_single_date(text)
            return {
                'start_date': single_date,
                'end_date': None,
                'duration_months': None
            }
        
        start_str, end_str = parts[0].strip(), parts[1].strip()
        start_date = self.normalize_single_date(start_str)
        end_date = self.normalize_single_date(end_str)
        
        # Calculate duration
        duration_months = None
        if start_date['normalized'] and end_date['normalized']:
            try:
                start_dt = datetime.fromisoformat(start_date['normalized'])
                end_dt = datetime.fromisoformat(end_date['normalized'])
                duration_months = (end_dt.year - start_dt.year) * 12 + (end_dt.month - start_dt.month)
            except:
                pass
        elif start_date['normalized'] and end_date['is_relative']:
            # Calculate from start to now
            try:
                start_dt = datetime.fromisoformat(start_date['normalized'])
                now = datetime.now()
                duration_months = (now.year - start_dt.year) * 12 + (now.month - start_dt.month)
            except:
                pass
        
        return {
            'start_date': start_date,
            'end_date': end_date,
            'duration_months': duration_months
        }
