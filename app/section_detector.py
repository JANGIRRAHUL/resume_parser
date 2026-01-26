from openai import AzureOpenAI
import numpy as np
from typing import List, Dict, Tuple
import os
from dotenv import load_dotenv

load_dotenv()

class SemanticSectionDetector:
    """
    Detect resume sections using semantic similarity
    instead of exact keyword matching.
    """
    
    def __init__(self):
        # Initialize Azure OpenAI client for embeddings
        self.client = AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
        )
        self.embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")
        
        # Standard section templates with variations
        self.section_templates = {
            'work_experience': [
                'Work Experience', 'Professional Experience', 'Employment History',
                'Career History', 'Professional Background', 'Work History',
                'Employment', 'Experience', 'Professional Summary',
                'Career Summary', 'Relevant Experience', 'Industry Experience'
            ],
            'education': [
                'Education', 'Academic Background', 'Academic Qualifications',
                'Educational Background', 'Qualifications', 'Academic History',
                'Degrees', 'Academic Credentials', 'University'
            ],
            'skills': [
                'Skills', 'Technical Skills', 'Core Competencies', 'Expertise',
                'Proficiencies', 'Capabilities', 'Technical Proficiencies',
                'Key Skills', 'Professional Skills', 'Technologies',
                'Tools & Technologies', 'Technical Expertise'
            ],
            'projects': [
                'Projects', 'Key Projects', 'Notable Projects', 'Project Experience',
                'Personal Projects', 'Academic Projects', 'Professional Projects',
                'Portfolio', 'Work Samples'
            ],
            'certifications': [
                'Certifications', 'Licenses & Certifications', 'Professional Certifications',
                'Certificates', 'Credentials', 'Professional Development',
                'Training & Certifications', 'Licenses'
            ],
            'achievements': [
                'Achievements', 'Awards', 'Honors', 'Accomplishments',
                'Recognition', 'Awards & Honors', 'Scholastic Achievements',
                'Professional Achievements', 'Notable Achievements'
            ],
            'summary': [
                'Summary', 'Professional Summary', 'Profile', 'About Me',
                'Career Objective', 'Objective', 'Executive Summary',
                'Professional Profile', 'Introduction', 'Overview'
            ],
            'languages': [
                'Languages', 'Language Proficiency', 'Language Skills',
                'Spoken Languages', 'Foreign Languages'
            ],
            'interests': [
                'Interests', 'Hobbies', 'Personal Interests', 'Activities',
                'Extra-Curricular Activities', 'Hobbies & Interests'
            ],
            'volunteer': [
                'Volunteer Experience', 'Volunteer Work', 'Community Service',
                'Volunteering', 'Community Involvement', 'Social Work'
            ],
            'publications': [
                'Publications', 'Research Publications', 'Papers',
                'Articles', 'Research', 'Published Work'
            ]
        }
        
        # Pre-compute embeddings for all templates in ONE batch API call
        print("="*80)
        print("🔧 INITIALIZING SECTION DETECTOR - This happens ONCE per service instance")
        print("="*80)
        print("Generating embeddings for section templates...")
        
        # Flatten all templates into a single list for batch processing
        all_templates = []
        section_boundaries = {}  # Track which embeddings belong to which section
        current_idx = 0
        
        for section_type, templates in self.section_templates.items():
            section_boundaries[section_type] = (current_idx, current_idx + len(templates))
            all_templates.extend(templates)
            current_idx += len(templates)
        
        print(f"📊 Total templates to embed: {len(all_templates)}")
        # Single API call for all templates
        all_embeddings = self._get_embeddings(all_templates)
        print(f"✅ Received embeddings: shape={all_embeddings.shape}")
        
        # Split embeddings back to their respective sections
        self.template_embeddings = {}
        for section_type, (start_idx, end_idx) in section_boundaries.items():
            self.template_embeddings[section_type] = {
                'embeddings': all_embeddings[start_idx:end_idx],
                'templates': self.section_templates[section_type]
            }
        
        print(f"✓ Loaded semantic section detector with {len(self.section_templates)} section types")
        print(f"✓ Template embeddings cached in memory (will be reused for all resumes)")
        print("="*80)
    
    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings from Azure OpenAI.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            numpy array of embeddings
        """
        print(f"🌐 Calling Azure OpenAI Embeddings API for {len(texts)} texts...")
        response = self.client.embeddings.create(
            input=texts,
            model=self.embedding_deployment
        )
        embeddings = [item.embedding for item in response.data]
        print(f"✅ API call complete, received {len(embeddings)} embeddings")
        return np.array(embeddings)
    
    def classify_section_header(self, header_text: str, threshold: float = 0.70) -> Tuple[str, float]:
        """
        Classify a section header using semantic similarity.
        
        Args:
            header_text: The header text to classify
            threshold: Minimum similarity score (0-1)
        
        Returns:
            (section_type, confidence_score)
        """
        # Clean the header
        header_clean = header_text.strip().strip('#').strip()
        
        # Generate embedding for input header
        header_embedding = self._get_embeddings([header_clean])[0]
        
        # Find best match across all section types
        best_match = None
        best_score = 0.0
        best_section = None
        
        for section_type, data in self.template_embeddings.items():
            # Compute cosine similarity with all templates for this section
            similarities = np.dot(data['embeddings'], header_embedding) / (
                np.linalg.norm(data['embeddings'], axis=1) * np.linalg.norm(header_embedding)
            )
            
            max_similarity = np.max(similarities)
            
            if max_similarity > best_score:
                best_score = max_similarity
                best_section = section_type
                best_match = data['templates'][np.argmax(similarities)]
        
        # Only return match if above threshold
        if best_score >= threshold:
            return best_section, best_score
        else:
            return 'unknown', best_score
    
    def detect_sections_in_markdown(self, markdown_text: str) -> List[Dict]:
        """
        Detect all sections in markdown document with batched embedding API calls.
        
        Returns:
            List of sections with type, header, content, confidence
        """
        lines = markdown_text.split('\n')
        
        # First pass: collect all headers and their positions
        header_positions = []
        for idx, line in enumerate(lines):
            if line.strip().startswith('#'):
                header_text = line.strip('#').strip()
                header_positions.append({'index': idx, 'text': header_text})
        
        # Batch process all headers in a single API call
        if not header_positions:
            return []
        
        print(f"🔍 Processing {len(header_positions)} section headers for THIS resume...")
        header_texts = [h['text'] for h in header_positions]
        header_embeddings = self._get_embeddings(header_texts) if header_texts else []
        print(f"📋 Classifying headers using pre-computed template embeddings (no API call needed)...")
        
        # Classify all headers using the batched embeddings
        classifications = []
        for header_embedding in header_embeddings:
            best_match = None
            best_score = 0.0
            best_section = None
            
            for section_type, data in self.template_embeddings.items():
                # Compute cosine similarity with all templates for this section
                similarities = np.dot(data['embeddings'], header_embedding) / (
                    np.linalg.norm(data['embeddings'], axis=1) * np.linalg.norm(header_embedding)
                )
                
                max_similarity = np.max(similarities)
                
                if max_similarity > best_score:
                    best_score = max_similarity
                    best_section = section_type
                    best_match = data['templates'][np.argmax(similarities)]
            
            # Apply threshold
            if best_score >= 0.70:
                classifications.append((best_section, best_score))
            else:
                classifications.append(('unknown', best_score))
        
        # Second pass: build sections with content
        sections = []
        for i, header_info in enumerate(header_positions):
            header_idx = header_info['index']
            header_text = header_info['text']
            section_type, confidence = classifications[i]
            
            # Find content between this header and the next
            if i + 1 < len(header_positions):
                next_header_idx = header_positions[i + 1]['index']
                content_lines = lines[header_idx + 1:next_header_idx]
            else:
                content_lines = lines[header_idx + 1:]
            
            sections.append({
                'type': section_type,
                'original_header': header_text,
                'normalized_header': section_type.replace('_', ' ').title(),
                'content': '\n'.join(content_lines).strip(),
                'confidence': confidence
            })
        
        return sections
