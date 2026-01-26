import re
import phonenumbers
from email_validator import validate_email, EmailNotValidError
from typing import List, Dict
class ContactExtractor:
    """
    Extract and normalize contact information using NER + regex.
    """
    
    def __init__(self):
        self.email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        
        # URL patterns
        self.url_patterns = {
            'linkedin': r'(?:https?://)?(?:www\.)?linkedin\.com/in/[\w-]+',
            'github': r'(?:https?://)?(?:www\.)?github\.com/[\w-]+',
            'portfolio': r'(?:https?://)?(?:www\.)?[\w-]+\.(?:com|io|dev|me|net)/[\w-]*'
        }
    
    def extract_emails(self, text: str) -> list[str]:
        """Extract and validate all emails."""
        emails = re.findall(self.email_pattern, text)
        valid_emails = []
        
        for email in emails:
            try:
                # Validate email format and domain
                validated = validate_email(email, check_deliverability=False)
                valid_emails.append(validated.normalized)
            except EmailNotValidError:
                continue
        
        return list(set(valid_emails))  # Remove duplicates
    
    def extract_phone_numbers(self, text: str, default_region: str = 'US') -> list[dict]:
        """
        Extract and normalize phone numbers using phonenumbers library.
        Handles international formats automatically.
        """
        phones = []
        
        # Try to find phone numbers with phonenumbers library
        for match in phonenumbers.PhoneNumberMatcher(text, default_region):
            phone_obj = match.number
            phones.append({
                'original': match.raw_string,
                'normalized': phonenumbers.format_number(
                    phone_obj, 
                    phonenumbers.PhoneNumberFormat.INTERNATIONAL
                ),
                'e164': phonenumbers.format_number(
                    phone_obj,
                    phonenumbers.PhoneNumberFormat.E164
                ),
                'country_code': phone_obj.country_code,
                'is_valid': phonenumbers.is_valid_number(phone_obj)
            })
        
        return phones
    
    def extract_social_profiles(self, text: str) -> dict[str, str]:
        """Extract LinkedIn, GitHub, portfolio URLs."""
        profiles = {}
        
        for platform, pattern in self.url_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                # Ensure URL has protocol
                url = matches[0]
                if not url.startswith('http'):
                    url = 'https://' + url
                profiles[platform] = url
        
        return profiles
    
    def extract_location_with_nlp(self, text: str) -> dict:
        """
        Extract location using spaCy NER.
        Falls back to rule-based for common patterns.
        """
        try:
            import spacy
            nlp = spacy.load("en_core_web_sm")
            doc = nlp(text)
            
            locations = [ent.text for ent in doc.ents if ent.label_ == 'GPE']
            if locations:
                # Parse location components
                return self._parse_location(locations[0])
        except:
            pass
        
        # Fallback: rule-based patterns
        # Look for City, State pattern
        pattern = r'([A-Z][a-z]+(?:\s[A-Z][a-z]+)*),\s*([A-Z]{2}|[A-Z][a-z]+)'
        match = re.search(pattern, text)
        if match:
            return {
                'city': match.group(1),
                'state': match.group(2),
                'country': 'USA'  # Assumption
            }
        
        return None
    
    def _parse_location(self, location_str: str) -> dict:
        """Parse location string into components."""
        parts = [p.strip() for p in location_str.split(',')]
        
        if len(parts) == 3:
            return {'city': parts[0], 'state': parts[1], 'country': parts[2]}
        elif len(parts) == 2:
            return {'city': parts[0], 'state': parts[1], 'country': None}
        else:
            return {'city': location_str, 'state': None, 'country': None}
    
    def extract_all_contacts(self, text: str) -> dict:
        """Extract all contact information."""
        return {
            'emails': self.extract_emails(text),
            'phones': self.extract_phone_numbers(text),
            'social_profiles': self.extract_social_profiles(text),
            'location': self.extract_location_with_nlp(text)
        }


