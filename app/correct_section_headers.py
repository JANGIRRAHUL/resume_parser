"""
Enhanced text extraction with section header correction using predefined templates
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from openai import AzureOpenAI
import os
from dotenv import load_dotenv
import pickle
import hashlib

load_dotenv()


class SectionHeaderCorrector:
    """
    Corrects misclassified section headers using predefined templates
    and semantic similarity.
    """
    
    def __init__(self, use_semantic_matching: bool = True, cache_dir: str = "scratch/.embeddings_cache"):
        """
        Initialize the corrector.
        
        Args:
            use_semantic_matching: If True, use Azure OpenAI embeddings for semantic matching.
                                 If False, use exact string matching only.
            cache_dir: Directory to cache embeddings (default: scratch/.embeddings_cache)
        """
        self.use_semantic_matching = use_semantic_matching
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Predefined section templates from section_detector.py
        self.section_templates = {
            'work_experience': [
                'Work Experience', 'Professional Experience', 'Employment History',
                'Career History', 'Professional Background', 'Work History',
                'Employment', 'Experience', 'Relevant Experience', 'Industry Experience', 'Responsibilities'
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
                'Tools & Technologies', 'Technical Expertise', 'Strengths'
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
            ],
            'contact': [
                'Contact', 'Contact Information', 'Contact Details',
                'Get In Touch', 'Reach Me', 'Connect'
            ],
            'declaration': [
                'Declaration', 'Statement', 'Disclaimer'
            ]
        }
        
        # Flatten all templates for quick lookup
        self.all_templates = []
        for templates in self.section_templates.values():
            self.all_templates.extend([t.lower() for t in templates])
        
        print("=" * 80)
        print("🔧 INITIALIZING SECTION HEADER CORRECTOR")
        print("=" * 80)
        print(f"Mode: {'Semantic Matching' if use_semantic_matching else 'Exact Matching'}")
        print(f"Total section types: {len(self.section_templates)}")
        print(f"Total template variations: {len(self.all_templates)}")
        
        if use_semantic_matching:
            self._initialize_embeddings()
        
        print("=" * 80)
    
    def _initialize_embeddings(self):
        """Initialize Azure OpenAI client and pre-compute template embeddings."""
        self.client = AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
        )
        self.embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")
        
        # Generate cache key based on templates and model
        templates_hash = hashlib.md5(json.dumps(self.section_templates, sort_keys=True).encode()).hexdigest()
        cache_key = f"{self.embedding_deployment}_{templates_hash}"
        cache_file = self.cache_dir / f"embeddings_{cache_key}.pkl"
        
        # Try to load from cache
        if cache_file.exists():
            print("📦 Loading embeddings from cache...")
            try:
                with open(cache_file, 'rb') as f:
                    self.template_embeddings = pickle.load(f)
                print(f"✓ Loaded {len(self.template_embeddings)} section types from cache")
                return
            except Exception as e:
                print(f"⚠️  Cache load failed: {e}. Regenerating embeddings...")
        
        print("📊 Generating embeddings for all section templates (first time)...")
        
        # Flatten all templates
        all_templates = []
        section_boundaries = {}
        current_idx = 0
        
        for section_type, templates in self.section_templates.items():
            section_boundaries[section_type] = (current_idx, current_idx + len(templates))
            all_templates.extend(templates)
            current_idx += len(templates)
        
        # Single API call for all templates
        all_embeddings = self._get_embeddings(all_templates)
        
        # Split embeddings back to sections
        self.template_embeddings = {}
        for section_type, (start_idx, end_idx) in section_boundaries.items():
            self.template_embeddings[section_type] = {
                'embeddings': all_embeddings[start_idx:end_idx],
                'templates': self.section_templates[section_type]
            }
        
        # Save to cache
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(self.template_embeddings, f)
            print(f"✓ Embeddings cached to: {cache_file}")
        except Exception as e:
            print(f"⚠️  Failed to cache embeddings: {e}")
    
    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get embeddings from Azure OpenAI."""
        response = self.client.embeddings.create(
            input=texts,
            model=self.embedding_deployment
        )
        embeddings = [item.embedding for item in response.data]
        return np.array(embeddings)
    
    def is_section_header_exact(self, text: str) -> Tuple[bool, str, float]:
        """
        Check if text matches any predefined section header exactly.
        
        Returns:
            (is_header, section_type, confidence)
        """
        text_clean = text.strip().lower()
        
        # Check exact match
        if text_clean in self.all_templates:
            # Find which section type it belongs to
            for section_type, templates in self.section_templates.items():
                if text_clean in [t.lower() for t in templates]:
                    return True, section_type, 1.0
        
        # Check fuzzy match (contains or is contained)
        for section_type, templates in self.section_templates.items():
            for template in templates:
                template_lower = template.lower()
                # Check if they match closely
                if text_clean == template_lower:
                    return True, section_type, 1.0
                elif text_clean in template_lower or template_lower in text_clean:
                    # Partial match
                    if len(text_clean) > 3:  # Avoid matching very short texts
                        return True, section_type, 0.85
        
        return False, 'unknown', 0.0
    
    def is_section_header_semantic(self, text: str, threshold: float = 0.75, verbose: bool = False) -> Tuple[bool, str, float]:
        """
        Check if text is a section header using semantic similarity.
        
        Returns:
            (is_header, section_type, confidence)
        """
        text_clean = text.strip()
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"🔍 SEMANTIC MATCHING: '{text_clean}'")
            print(f"{'='*80}")
        
        # First try exact match (faster)
        is_exact, section_type, confidence = self.is_section_header_exact(text_clean)
        if is_exact:
            if verbose:
                print(f"✓ EXACT MATCH found: {section_type} (confidence: {confidence:.3f})")
                print(f"{'='*80}\n")
            return True, section_type, confidence
        
        if verbose:
            print(f"⚠️  No exact match found, computing semantic similarity...")
        
        # Semantic matching - Generate embedding for input text
        text_embedding = self._get_embeddings([text_clean])[0]
        
        if verbose:
            print(f"📊 Text embedding generated: shape={text_embedding.shape}, norm={np.linalg.norm(text_embedding):.3f}")
            print(f"   Sample values: [{text_embedding[0]:.4f}, {text_embedding[1]:.4f}, {text_embedding[2]:.4f}, ...]")
            print(f"\n🔄 Comparing with {len(self.template_embeddings)} section types:\n")
        
        best_score = 0.0
        best_section = 'unknown'
        best_template = None
        all_matches = []
        
        for section_type, data in self.template_embeddings.items():
            # Compute cosine similarity with all templates in this section
            # Formula: cosine_sim = (A · B) / (||A|| * ||B||)
            dot_products = np.dot(data['embeddings'], text_embedding)
            template_norms = np.linalg.norm(data['embeddings'], axis=1)
            text_norm = np.linalg.norm(text_embedding)
            
            similarities = dot_products / (template_norms * text_norm)
            max_similarity = np.max(similarities)
            best_template_idx = np.argmax(similarities)
            best_template_in_section = data['templates'][best_template_idx]
            
            all_matches.append({
                'section_type': section_type,
                'similarity': max_similarity,
                'best_template': best_template_in_section
            })
            
            if verbose:
                print(f"   {section_type:20s} | Best: '{best_template_in_section:30s}' | Similarity: {max_similarity:.4f}")
            
            if max_similarity > best_score:
                best_score = max_similarity
                best_section = section_type
                best_template = best_template_in_section
        
        if verbose:
            print(f"\n{'─'*80}")
            print(f"🎯 BEST MATCH: '{best_template}' ({best_section})")
            print(f"   Similarity Score: {best_score:.4f}")
            print(f"   Threshold: {threshold:.4f}")
            print(f"   Result: {'✅ PASS' if best_score >= threshold else '❌ FAIL'} (score {'≥' if best_score >= threshold else '<'} threshold)")
            print(f"{'='*80}\n")
        
        if best_score >= threshold:
            return True, best_section, best_score
        
        return False, 'unknown', best_score
    
    def check_if_section_header(self, text: str, max_words: int = 3, verbose: bool = False) -> Tuple[bool, str, float]:
        """
        Main method to check if text is a section header.
        
        Section headers are typically short (1-3 words), so we filter by word count.
        
        Args:
            text: Text to check
            max_words: Maximum number of words for a section header (default: 3)
            verbose: Enable detailed logging of semantic matching process
        
        Returns:
            (is_header, section_type, confidence)
        """
        # Filter by word count - section headers should be short
        word_count = len(text.strip().split())
        if word_count > max_words:
            return False, 'unknown', 0.0
        
        if self.use_semantic_matching:
            return self.is_section_header_semantic(text, verbose=verbose)
        else:
            return self.is_section_header_exact(text)


def extract_and_correct_labels(json_path: str, use_semantic: bool = True, verbose: bool = False) -> Dict[str, List[dict]]:
    """
    Extract texts and correct misclassified section headers.
    
    Args:
        json_path: Path to Docling JSON file
        use_semantic: Use semantic matching (requires Azure OpenAI)
        verbose: Enable detailed logging of semantic matching process
    
    Returns:
        Dictionary with corrected section_headers and other_labels
    """
    # Load JSON
    with open(json_path, 'r', encoding='utf-8') as f:
        doc_dict = json.load(f)
    
    # Initialize corrector
    corrector = SectionHeaderCorrector(use_semantic_matching=use_semantic)
    
    section_headers = []
    other_labels = []
    corrections = []  # Track what was corrected
    
    print("\n" + "=" * 80)
    print("🔍 ANALYZING TEXT ITEMS")
    print("=" * 80)
    
    # Iterate through all text items
    for text_item in doc_dict.get("texts", []):
        label = text_item.get("label", "")
        text = text_item.get("text", "").strip()
        
        # Skip empty texts
        if not text:
            continue
        
        # Create item info
        item_info = {
            "self_ref": text_item.get("self_ref", ""),
            "text": text,
            "label": label,
            "original_label": label,  # Track original label
            "page": None,
            "level": text_item.get("level"),
        }
        
        # Get page number
        prov = text_item.get("prov", [])
        if prov and len(prov) > 0:
            item_info["page"] = prov[0].get("page_no")
        
        # Check word count for ALL items (max 3 words for section headers)
        word_count = len(text.split())
        
        # Check if it's originally labeled as section_header
        if label == "section_header":
            # Validate word count for original section headers too
            if word_count > 3:
                # Too long to be a section header - reclassify as text
                item_info["label"] = "text"
                item_info["corrected"] = True
                other_labels.append(item_info)
                
                # Track correction
                corrections.append({
                    "text": text,
                    "original_label": label,
                    "new_label": "text",
                    "section_type": "invalid",
                    "confidence": 1.0,
                    "page": item_info["page"],
                    "reason": f"Too long ({word_count} words > 3 max)"
                })
                
                print(f"❌ INVALIDATED: '{text}' (section_header → text) - Reason: {word_count} words exceeds max 3")
            else:
                # Valid section header
                section_headers.append(item_info)
        else:
            # Check if this "text" or other label is actually a section header
            is_header, section_type, confidence = corrector.check_if_section_header(text, verbose=verbose)
            
            if is_header:
                # Reclassify as section header
                item_info["label"] = "section_header"
                item_info["section_type"] = section_type
                item_info["confidence"] = confidence
                item_info["corrected"] = True
                section_headers.append(item_info)
                
                # Track correction
                corrections.append({
                    "text": text,
                    "original_label": label,
                    "new_label": "section_header",
                    "section_type": section_type,
                    "confidence": confidence,
                    "page": item_info["page"]
                })
                
                print(f"✅ CORRECTED: '{text}' ({label} → section_header) [{section_type}] - Confidence: {confidence:.2f}")
            else:
                # Keep original label
                other_labels.append(item_info)
    
    # Deduplicate section headers using predefined templates as reference
    print("\n" + "=" * 80)
    print("🔄 DEDUPLICATING SECTION HEADERS (TEMPLATE-BASED)")
    print("=" * 80)
    
    if corrector.use_semantic_matching and len(section_headers) > 1:
        # Get embeddings for all headers
        print("📊 Computing embeddings for semantic deduplication...")
        header_texts = [h["text"] for h in section_headers]
        header_embeddings = corrector._get_embeddings(header_texts)
        
        # First, identify section_type for headers that don't have one (only for corrected ones)
        # Original headers don't need section_type assignment unless they match templates well
        for idx, header in enumerate(section_headers):
            if 'section_type' not in header or not header.get('section_type'):
                # Determine section type by matching to templates
                header_emb = header_embeddings[idx]
                best_score = -1
                best_section = None
                best_template = None
                
                for section_type, data in corrector.template_embeddings.items():
                    template_similarities = np.dot(data['embeddings'], header_emb) / (
                        np.linalg.norm(data['embeddings'], axis=1) * np.linalg.norm(header_emb)
                    )
                    max_sim = np.max(template_similarities)
                    if max_sim > best_score:
                        best_score = max_sim
                        best_section = section_type
                        best_template = data['templates'][np.argmax(template_similarities)]
                
                # Only assign section_type if similarity is high enough (> 0.45) or if it's an exact match
                text_lower = header['text'].lower()
                is_exact = text_lower in corrector.all_templates
                
                print(f"🔎 Analyzing '{header['text']}': Best match = '{best_template}' ({best_section}) - Similarity: {best_score:.3f}")
                
                if is_exact or best_score > 0.45:
                    header['section_type'] = best_section
                    header['confidence'] = best_score
                    print(f"   ✓ Assigned to section_type: {best_section}")
                else:
                    header['section_type'] = 'other'  # Not a standard section header
                    header['confidence'] = best_score
                    print(f"   ✗ Below threshold, assigned to 'other'")
        
        # Group headers by section_type
        section_type_groups = {}
        for idx, header in enumerate(section_headers):
            section_type = header.get('section_type', 'unknown')
            if section_type not in section_type_groups:
                section_type_groups[section_type] = []
            section_type_groups[section_type].append((idx, header))
        
        # For each section type group, keep only the best match to templates
        unique_headers = []
        duplicates_removed = 0
        
        for section_type, group in section_type_groups.items():
            if len(group) == 1:
                # No duplicates in this section type
                unique_headers.append(group[0][1])
            else:
                # Multiple headers for same section type - keep the best one
                print(f"\n🔍 Found {len(group)} headers for section type '{section_type}':")
                
                best_idx = None
                best_score = -1
                best_template_match = None
                best_header = None
                
                for idx, header in group:
                    header_text = header["text"]
                    header_emb = header_embeddings[idx]
                    
                    # Check if it's an exact template match
                    is_exact_template = header_text in corrector.all_templates or header_text.lower() in corrector.all_templates
                    
                    # Find best match to templates in this section type
                    max_template_similarity = -1
                    best_template = None
                    
                    if section_type in corrector.template_embeddings:
                        data = corrector.template_embeddings[section_type]
                        template_similarities = np.dot(data['embeddings'], header_emb) / (
                            np.linalg.norm(data['embeddings'], axis=1) * np.linalg.norm(header_emb)
                        )
                        max_template_similarity = np.max(template_similarities)
                        best_template = data['templates'][np.argmax(template_similarities)]
                    
                    print(f"   • '{header_text}' → Template: '{best_template}' - Similarity: {max_template_similarity:.3f}{' [EXACT]' if is_exact_template else ''}{' [ORIGINAL]' if not header.get('corrected', False) else ''}")
                    
                    # Priority: original headers first, then exact template match, then highest similarity, then shortest text
                    score = (
                        (10000 if not header.get('corrected', False) else 0) +  # Original headers prioritized
                        (5000 if is_exact_template else 0) +  # Exact template match
                        (max_template_similarity * 1000) -  # Template similarity
                        len(header_text)  # Shorter is better
                    )
                    
                    if score > best_score:
                        best_score = score
                        best_idx = idx
                        best_template_match = best_template
                        best_header = header
                
                unique_headers.append(best_header)
                duplicates_removed += len(group) - 1
                
                print(f"   ✓ KEPT: '{best_header['text']}' (best match to template '{best_template_match}')")
                for idx, header in group:
                    if idx != best_idx:
                        print(f"   ✗ REMOVED: '{header['text']}'")
        
        section_headers = unique_headers
        print(f"\n📊 Removed {duplicates_removed} duplicate section headers (grouped by section type)")
    else:
        # Fallback to exact text matching if not using semantic mode
        text_groups = {}
        for header in section_headers:
            text_key = header["text"].lower().strip()
            if text_key not in text_groups:
                text_groups[text_key] = []
            text_groups[text_key].append(header)
        
        unique_headers = []
        duplicates_removed = 0
        
        for text_key, headers_list in text_groups.items():
            if len(headers_list) > 1:
                headers_list.sort(key=lambda x: (x.get('confidence', 1.0), not x.get('corrected', False)), reverse=True)
                best_match = headers_list[0]
                unique_headers.append(best_match)
                duplicates_removed += len(headers_list) - 1
                
                print(f"🔍 Found {len(headers_list)} exact duplicates of '{headers_list[0]['text']}'")
                print(f"   ✓ Kept: {best_match['text']} [Confidence: {best_match.get('confidence', 1.0):.2f}]")
        
        section_headers = unique_headers
        print(f"\n📊 Removed {duplicates_removed} exact duplicate section headers")
    
    print("=" * 80)
    
    # Filter out invalid section headers based on semantic similarity
    print("\n" + "=" * 80)
    print("🔍 FILTERING INVALID SECTION HEADERS")
    print("=" * 80)
    
    valid_headers = []
    invalid_removed = 0
    confidence_threshold = 0.45
    
    for header in section_headers:
        text = header.get('text', '').strip()
        section_type = header.get('section_type', 'other')
        confidence = header.get('confidence', 0)
        
        # Filter criteria:
        # 1. Remove if section_type is 'other' AND confidence is low (< threshold)
        # 2. Remove if text is too short (< 2 characters) - likely punctuation/noise
        # 3. Remove if text is only special characters
        
        is_too_short = len(text) < 2
        is_special_chars_only = not any(c.isalnum() for c in text)
        is_low_confidence_other = (section_type == 'other' and confidence < confidence_threshold)
        
        if is_too_short or is_special_chars_only or is_low_confidence_other:
            invalid_removed += 1
            print(f"❌ REMOVED INVALID: '{text}' (section_type: {section_type}, confidence: {confidence:.3f})")
            if is_too_short:
                print(f"   Reason: Too short ({len(text)} characters)")
            elif is_special_chars_only:
                print(f"   Reason: Only special characters")
            elif is_low_confidence_other:
                print(f"   Reason: Low confidence ({confidence:.3f} < {confidence_threshold}) and doesn't match any template")
        else:
            valid_headers.append(header)
    
    section_headers = valid_headers
    print(f"\n📊 Removed {invalid_removed} invalid section headers")
    print("=" * 80)
    
    print("\n" + "=" * 80)
    print("📊 FINAL SUMMARY")
    print("=" * 80)
    print(f"Total corrections made: {len(corrections)}")
    print(f"Duplicates removed: {duplicates_removed}")
    print(f"Invalid headers removed: {invalid_removed}")
    print(f"Final unique section headers: {len(section_headers)}")
    print(f"Other labels: {len(other_labels)}")
    print("=" * 80)
    
    return {
        "section_headers": section_headers,
        "other_labels": other_labels,
        "corrections": corrections
    }


def print_detailed_results(results: Dict[str, List[dict]]):
    """Print detailed results with corrections highlighted."""
    print("\n" + "=" * 80)
    print("📌 SECTION HEADERS")
    print("=" * 80)
    
    # Separate original and corrected headers
    original_headers = [h for h in results['section_headers'] if not h.get('corrected')]
    corrected_headers = [h for h in results['section_headers'] if h.get('corrected')]
    
    print(f"\n✓ Original section headers: {len(original_headers)}")
    for idx, item in enumerate(original_headers, 1):
        level = item.get('level', '?')
        page = item.get('page', '?')
        print(f"  {idx:2d}. [Page {page}] [Level {level}] {item['text']}")
    
    print(f"\n🔧 Corrected to section headers: {len(corrected_headers)}")
    for idx, item in enumerate(corrected_headers, 1):
        page = item.get('page', '?')
        section_type = item.get('section_type', 'unknown')
        confidence = item.get('confidence', 0)
        original = item.get('original_label', '?')
        print(f"  {idx:2d}. [Page {page}] [{section_type}] {item['text']}")
        print(f"       ↳ Was: {original} | Confidence: {confidence:.2f}")
    
    print(f"\n📝 OTHER LABELS: {len(results['other_labels'])} items")
    labels_count = {}
    for item in results['other_labels']:
        label = item['label']
        labels_count[label] = labels_count.get(label, 0) + 1
    
    for label, count in sorted(labels_count.items(), key=lambda x: x[1], reverse=True):
        print(f"  • {label}: {count} items")


def save_corrected_results(results: Dict[str, List[dict]], output_dir: Path, input_filename: str):
    """Save corrected results to files with unique names based on input file."""
    output_dir.mkdir(exist_ok=True)
    
    # Extract base name from input file (without .json extension)
    base_name = Path(input_filename).stem
    
    # Save section headers with unique filename
    headers_file = output_dir / f"{base_name}_section_headers_corrected.json"
    with open(headers_file, 'w', encoding='utf-8') as f:
        json.dump(results['section_headers'], f, indent=2, ensure_ascii=False)
    print(f"✅ Saved corrected section headers to: {headers_file}")


def main():
    json_path = "scratch/Akshat_SDE1.json"
    
    print("\n" + "🎯" * 40)
    print("SECTION HEADER CORRECTION TOOL")
    print("🎯" * 40)
    print(f"\n📄 Processing: {json_path}\n")
    
    # Option 1: Use semantic matching (requires Azure OpenAI)
    use_semantic = True  # Set to False for exact matching only
    
    # Enable verbose logging for first few items (set to True to see detailed matching)
    verbose_mode = True  # Show detailed embedding calculations
    
    # Extract and correct
    results = extract_and_correct_labels(json_path, use_semantic=use_semantic, verbose=verbose_mode)
    
    # Print results
    print_detailed_results(results)
    
    # Save to files
    output_dir = Path("scratch/corrected_labels")
    print("\n" + "=" * 80)
    print("💾 SAVING RESULTS")
    print("=" * 80)
    save_corrected_results(results, output_dir, json_path)
    
    print("\n" + "✅" * 40)
    print("CORRECTION COMPLETE!")
    print("✅" * 40)


if __name__ == "__main__":
    main()
