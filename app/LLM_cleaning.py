from openai import AzureOpenAI
from typing import Dict, List, Optional
import json
from pydantic import BaseModel, Field
from datetime import datetime
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
try:
    from app.Prompts.prompts import work_experience_system_prompt, work_experience_user_prompt, education_system_prompt, education_user_prompt, skills_system_prompt, projects_system_prompt, projects_user_prompt, certifications_system_prompt, certifications_user_prompt, skills_user_prompt, personal_info_system_prompt, personal_info_user_prompt, unknown_sections_system_prompt, unknown_sections_user_prompt, link_mapping_system_prompt, link_mapping_user_prompt
except ImportError:
    from Prompts.prompts import work_experience_system_prompt, work_experience_user_prompt, education_system_prompt, education_user_prompt, skills_system_prompt, projects_system_prompt, projects_user_prompt, certifications_system_prompt, certifications_user_prompt, skills_user_prompt, personal_info_system_prompt, personal_info_user_prompt, unknown_sections_system_prompt, unknown_sections_user_prompt, link_mapping_system_prompt, link_mapping_user_prompt
import numpy as np
from dotenv import load_dotenv
import os
import time
import sys
import traceback
try:
    from app.integrated_resume_processor import IntegratedResumeProcessor
except ImportError:
    from integrated_resume_processor import IntegratedResumeProcessor
load_dotenv()

class AzureGPT4oConfig:
    """Azure OpenAI configuration."""
    def __init__(
        self,
        endpoint: str,
        api_key: str,
        deployment_name: str,
        api_version: str = "2024-08-01-preview"
    ):
        self.endpoint = endpoint
        self.api_key = api_key
        self.deployment_name = deployment_name
        self.api_version = api_version


class AzureGPT4oExtractor:
    """
    Production-grade entity extractor using Azure GPT-4o.
    Optimized for resume processing with structured outputs.
    """
    
    def __init__(self, config: AzureGPT4oConfig):
        self.client = AzureOpenAI(
            azure_endpoint=config.endpoint,
            api_key=config.api_key,
            api_version=config.api_version
        )
        self.deployment = config.deployment_name
        
        # Token usage tracking
        self.total_tokens_used = 0
        self.total_cost = 0.0
        # Last structured error for debugging/observability
        self.last_error: Optional[Dict] = None
        
        # Pricing (Azure GPT-4o as of Oct 2025)
        self.pricing = {
            'input': 0.005 / 1000,   # $0.005 per 1K input tokens
            'output': 0.015 / 1000   # $0.015 per 1K output tokens
        }

    def _record_error(self, function_name: str, exc: Exception) -> None:
        """Capture rich error details to aid debugging for new developers."""
        exc_type, _, exc_tb = sys.exc_info()
        tb_summary = traceback.extract_tb(exc_tb)
        last_frame = tb_summary[-1] if tb_summary else None
        error_detail = {
            'function': function_name,
            'exception_type': exc_type.__name__ if exc_type else type(exc).__name__,
            'message': str(exc),
            'file': last_frame.filename if last_frame else None,
            'line': last_frame.lineno if last_frame else None,
            'in_function': last_frame.name if last_frame else None,
            'code_context': last_frame.line if last_frame else None,
            'stack': ''.join(traceback.format_exception(exc_type, exc, exc_tb))
        }
        self.last_error = error_detail
        print(f"[ERROR] {error_detail['function']} -> {error_detail['exception_type']} at {error_detail['file']}:{error_detail['line']} in {error_detail['in_function']}: {error_detail['message']}")
    
    def extract_work_experience(self, section_content: str) -> List[Dict]:
        """
        Extract work experience entries with structured output.
        """
        
        # Enhanced prompt with pre-extracted context
        system_prompt = work_experience_system_prompt
    
        user_prompt = f"{work_experience_user_prompt.format(section_content=section_content)}"

        start_time = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,  # Low temperature for consistency
                # max_tokens=2000
            )
            
            duration = time.time() - start_time
            response_content = response.choices[0].message.content
            
            # Track token usage
            usage = response.usage
            self.total_tokens_used += usage.total_tokens
            cost = (usage.prompt_tokens * self.pricing['input'] + 
                   usage.completion_tokens * self.pricing['output'])
            self.total_cost += cost
            
            # Parse response
            result = json.loads(response_content)
            # Handle multiple response formats
            if isinstance(result, list):
                return result
            elif isinstance(result, dict):
                # Check if it's wrapped in a key
                if 'experiences' in result:
                    return result['experiences'] if isinstance(result['experiences'], list) else [result['experiences']]
                elif 'work_experience' in result:
                    return result['work_experience'] if isinstance(result['work_experience'], list) else [result['work_experience']]
                elif 'experience' in result:
                    return result['experience'] if isinstance(result['experience'], list) else [result['experience']]
                # Check if it's a single experience object (has typical work experience fields)
                elif all(key in result for key in ['company', 'title']):
                    # Single experience object - wrap in array
                    return [result]
                elif len(result) == 1:
                    # Single key object - extract value
                    first_value = list(result.values())[0]
                    if isinstance(first_value, list):
                        return first_value
                    elif isinstance(first_value, dict) and 'company' in first_value:
                        return [first_value]
            # Fallback: return empty list
            return []
                
        except Exception as e:
            duration = time.time() - start_time
            self._record_error('extract_work_experience', e)
            return []
    
    def extract_education(self, section_content: str) -> List[Dict]:
        """
        Extract education entries from section content.
        """
        
        system_prompt = education_system_prompt

        user_prompt = f"{education_user_prompt.format(section_content_limited=section_content, table_context='')}"

        start_time = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            
            duration = time.time() - start_time
            response_content = response.choices[0].message.content
            
            usage = response.usage
            self.total_tokens_used += usage.total_tokens
            self.total_cost += (usage.prompt_tokens * self.pricing['input'] + 
                              usage.completion_tokens * self.pricing['output'])
            
            result = json.loads(response_content)
            # print(f"extract_education result: {result}")
            return result.get('education', [])
            
        except Exception as e:
            duration = time.time() - start_time
            self._record_error('extract_education', e)
            return []
    
    def extract_skills(self, section_content: str, work_experience: List[Dict] = None, projects: List[Dict] = None) -> Dict:
        """
        Extract skills with context from experience and projects.
        """        
        system_prompt = skills_system_prompt

        # Add context from experience/projects
        context = ""
        if work_experience:
            techs = []
            for exp in work_experience:
                techs.extend(exp.get('technologies_used', []))
            context += f"\n\nTechnologies from work experience: {list(set(techs))}"
        
        if projects:
            techs = []
            for proj in projects:
                techs.extend(proj.get('technologies', []))
            context += f"\nTechnologies from projects: {list(set(techs))}"

        user_prompt = f"{skills_user_prompt.format(section_content=section_content, context=context)}"

        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                # max_tokens=1000
            )
            
            response_content = response.choices[0].message.content
            usage = response.usage
            self.total_tokens_used += usage.total_tokens
            self.total_cost += (usage.prompt_tokens * self.pricing['input'] + 
                              usage.completion_tokens * self.pricing['output'])
            
            result = json.loads(response_content)
            # print(f"extract_skills result: {result}")
            # Normalize return to a dict shape for downstream code
            if isinstance(result, dict) and 'skills' in result:
                return result['skills'] or {}
            elif isinstance(result, dict):
                return result
            else:
                return {}
            
        except Exception as e:
            duration = time.time() - start_time
            self._record_error('extract_skills', e)
            return {}
    
    def extract_projects(self,section_content: str) -> List[Dict]:
        """
        Extract project details with achievements.
        """
        
        system_prompt = projects_system_prompt

        user_prompt = f"{projects_user_prompt.format(section_content_limited=section_content)}"

        start_time = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                # max_tokens=2000
            )
            
            duration = time.time() - start_time
            response_content = response.choices[0].message.content
            
            usage = response.usage
            self.total_tokens_used += usage.total_tokens
            self.total_cost += (usage.prompt_tokens * self.pricing['input'] + 
                              usage.completion_tokens * self.pricing['output'])
            
            result = json.loads(response_content)
            # print(f"extract_projects result: {result}")
            return result.get('projects', [])
            
        except Exception as e:
            duration = time.time() - start_time
            self._record_error('extract_projects', e)
            return []
    
    def _map_embedded_links(self, embedded_links: List[str], projects: List[Dict], work_experience: List[Dict]) -> Dict[str, str]:
        """
        Map embedded links to relevant projects or work experience entries.
        Returns a dict mapping entry_type_entry_index to link URL.
        """
        if not embedded_links:
            return {}
        
        system_prompt = link_mapping_system_prompt
        
        # Format projects and work_experience for the prompt
        projects_str = json.dumps(projects, indent=2) if projects else "[]"
        work_experience_str = json.dumps(work_experience, indent=2) if work_experience else "[]"
        links_str = "\n".join([f"- {link}" for link in embedded_links])
        
        user_prompt = link_mapping_user_prompt.format(
            embedded_links=links_str,
            projects=projects_str,
            work_experience=work_experience_str
        )
        
        start_time = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=2000
            )
            
            duration = time.time() - start_time
            response_content = response.choices[0].message.content
            
            usage = response.usage
            self.total_tokens_used += usage.total_tokens
            self.total_cost += (usage.prompt_tokens * self.pricing['input'] + 
                              usage.completion_tokens * self.pricing['output'])
            
            result = json.loads(response_content)
            mappings = result.get('mappings', [])
            
            # Convert mappings to a dict for easy lookup
            link_mapping = {}
            for mapping in mappings:
                entry_type = mapping.get('entry_type')
                entry_index = mapping.get('entry_index')
                link = mapping.get('link')
                if entry_type and entry_index is not None and link:
                    key = f"{entry_type}_{entry_index}"
                    link_mapping[key] = link
            
            print(f"  ✓ Linked {len(link_mapping)} URLs to entries")
            return link_mapping
            
        except Exception as e:
            duration = time.time() - start_time
            self._record_error('_map_embedded_links', e)
            return {}
    
    def _parse_markdown_sections(self, markdown_content: str) -> List[Dict]:
        """Parse markdown content into sections based on headers."""
        import re
        
        sections = []
        lines = markdown_content.split('\n')
        current_section = None
        current_content = []
        
        for line in lines:
            # Check if it's a header (# Header or ## Header)
            header_match = re.match(r'^#{1,3}\s+(.+)$', line)
            
            if header_match:
                # Save previous section
                if current_section:
                    sections.append({
                        'original_header': current_section,
                        'type': self._classify_section_type(current_section),
                        'content': '\n'.join(current_content).strip()
                    })
                
                # Start new section
                current_section = header_match.group(1).strip()
                current_content = []
            else:
                if current_section:
                    current_content.append(line)
        
        # Add last section
        if current_section:
            sections.append({
                'original_header': current_section,
                'type': self._classify_section_type(current_section),
                'content': '\n'.join(current_content).strip()
            })
        
        return sections
    
    def _classify_section_type(self, header: str) -> str:
        """Classify section type based on header text."""
        header_lower = header.lower().strip()
        
        # Define standard section types and their aliases
        type_mapping = {
            'work_experience': ['work experience', 'professional experience', 'employment history',
                'career history', 'professional background', 'work history',
                'employment', 'experience', 'professional summary',
                'career summary', 'relevant experience', 'industry experience'],
            'education': ['education', 'academic background', 'academic qualifications',
                'educational background', 'qualifications', 'academic history',
                'degrees', 'academic credentials', 'university'],
            'skills': ['skills', 'technical skills', 'core competencies', 'expertise',
                'proficiencies', 'capabilities', 'technical proficiencies',
                'key skills', 'professional skills', 'technologies',
                'tools & technologies', 'technical expertise'],
            'projects': ['projects', 'key projects', 'notable projects', 'project experience',
                'personal projects', 'academic projects', 'professional projects',
                'portfolio', 'work samples'],
            'certifications': ['certifications', 'licenses & certifications', 'professional certifications',
                'certificates', 'credentials', 'professional development',
                'training & certifications', 'licenses'],
            'achievements': ['achievements', 'awards', 'honors', 'accomplishments',
                'recognition', 'awards & honors', 'scholastic achievements',
                'professional achievements', 'notable achievements'],
            'summary': ['summary', 'professional summary', 'profile', 'about me',
                'career objective', 'objective', 'executive summary',
                'professional profile', 'introduction', 'overview'],
            'languages': ['languages', 'language proficiency', 'language skills',
                'spoken languages', 'foreign languages'],
            'interests': ['interests', 'hobbies', 'personal interests', 'activities',
                'extra-curricular activities', 'hobbies & interests'],
            'volunteer': ['volunteer experience', 'volunteer work', 'community service',
                'volunteering', 'community involvement', 'social work'],
            'publications': ['publications', 'research publications', 'papers',
                'articles', 'research', 'published work']
        }
        
        # Find matching type
        for section_type, aliases in type_mapping.items():
            if any(alias in header_lower for alias in aliases):
                return section_type
        
        return 'unknown'
    
    def extract_complete_profile(self, markdown_content: str, contact_info: Dict = None, embedded_links: List[str] = None) -> Dict:
        """
        Complete extraction orchestrator using markdown content from integrated processor.
        Processes sections in parallel for speed.
        
        Args:
            markdown_content: Cleaned markdown from integrated_resume_processor
            contact_info: Contact information from hybrid_resume_extractor
            embedded_links: List of embedded links from PDF
        """
        
        # Parse markdown into sections
        sections = self._parse_markdown_sections(markdown_content)
        
        # Organize sections by type
        section_map = {}
        unknown_sections_map = []
        
        # Get standard section types for unknown section mapping
        standard_section_types = {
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
        section_map = {}
        unknown_sections_map = []
        standard_section_types_string = json.dumps(standard_section_types, indent=2)
        for section in sections:
            section_type = str(section['type']).strip().lower()

            if section_type != 'unknown':
                # ensure bucket and append
                if section_type not in section_map:
                    section_map[section_type] = []
                section_map[section_type].append(section['content'])
        for section in sections:
            if section['type'] == 'unknown':
                unknown_sections_map.append(section['original_header'] + ': ' + section['content'])
                system_prompt = unknown_sections_system_prompt
                user_prompt = f"{unknown_sections_user_prompt.format(section_type=section_type, unknown_section_content=unknown_sections_map[-1], standard_section_types=standard_section_types_string)}"
                response = self.client.chat.completions.create(
                    model=self.deployment,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    max_tokens=1000
                )
                response_content = response.choices[0].message.content
                result = json.loads(response_content)
                mapped_type = str(result.get('section_type', '')).strip().lower()
                content_to_add = result.get('section_content', section['content'])
                # print(f"result: {result}")
                if not mapped_type:
                    print("[WARN] LLM did not return section_type; skipping mapping.")
                else:
                    bucket = section_map.setdefault(mapped_type, [])
                    before_len = len(bucket)
                    bucket.append(content_to_add)
                    after_len = len(bucket)
                    # print(f"length of section_map[{mapped_type}] before adding: {before_len}")
                    # print(f"length of section_map[{mapped_type}] after adding: {after_len}")
                    # print(f"section_map[{mapped_type}][-1]: {bucket[-1][:160]}...")
                    # print("="*100)

        # print(f"finalsection_map: {section_map}")
                
        # 1. Education
        education = []
        if 'education' in section_map:
            edu_content = '\n\n'.join(section_map['education'])
            # print(f"edu_content: {edu_content}")
            education = self.extract_education(edu_content)
            print(f"  ✓ Education: {len(education)} entries extracted")
        
        # 2. Work Experience 
        work_experience = []
        
        # Check explicit work_experience sections
        if 'work_experience' in section_map:
            exp_content = '\n\n'.join(section_map['work_experience'])
            # print(f"exp_content: {exp_content}")
            work_experience = self.extract_work_experience(exp_content)
            print(f"  ✓ Work Experience: {len(work_experience)} entries extracted")
        
        # 3. Projects (also check unknown sections that might be individual projects)
        projects = []
        
        # Check explicit projects sections
        if 'projects' in section_map:
            proj_content = '\n\n'.join(section_map['projects'])
            # print(f"proj_content: {proj_content}")
            projects = self.extract_projects(proj_content)
            print(f"  ✓ Projects: {len(projects)} entries extracted")
        
        # 4. Skills (needs context from experience and projects)
        skills = {}
        if 'skills' in section_map:
            skills_content = '\n\n'.join(section_map['skills'])
            # print(f"skills_content: {skills_content}")
            skills = self.extract_skills(skills_content, work_experience, projects)
            if isinstance(skills, dict):
                count = sum(len(v) for v in skills.values() if isinstance(v, list))
            elif isinstance(skills, list):
                count = len(skills)
            else:
                count = 0
            print(f"  ✓ Skills: {count} skills extracted")
        
        # 5. Extract achievements/certifications if present
        achievements = []
        if 'achievements' in section_map:
            achievements = self._extract_achievements(section_map)
            print(f"  ✓ Achievements: {len(achievements)} entries extracted")

            
        certifications = []
        if 'certifications' in section_map:
            certifications_content = '\n\n'.join(section_map['certifications'])
            certifications = self._extract_certifications(certifications_content)
            print(f"  ✓ Certifications: {len(certifications)} entries extracted")
        
        # 5. Extract languages
        languages = []
        if 'languages' in section_map:
            languages_content = '\n\n'.join(section_map['languages'])
            languages = self._extract_languages(languages_content)
            print(f"  ✓ Languages: {len(languages)} entries extracted")
        
        # 6. Extract interests
        interests = []
        if 'interests' in section_map:
            interests_content = '\n\n'.join(section_map['interests'])
            interests = self._extract_interests(interests_content)
            print(f"  ✓ Interests: {len(interests)} entries extracted")
        
        # 7. Extract volunteer experience
        volunteer_experience = []
        if 'volunteer' in section_map:
            volunteer_content = '\n\n'.join(section_map['volunteer'])
            volunteer_experience = self._extract_volunteer_experience(volunteer_content)
            print(f"  ✓ Volunteer Experience: {len(volunteer_experience)} entries extracted")
        
        # 8. Extract publications
        publications = []
        if 'publications' in section_map:
            publications_content = '\n\n'.join(section_map['publications'])
            publications = self._extract_publications(publications_content)
            print(f"  ✓ Publications: {len(publications)} entries extracted")
        
        # 9. Extract summary
        summary = None
        if 'summary' in section_map:
            summary = '\n\n'.join(section_map['summary'])
        
        # 10. Extract declaration
        full_content = '\n\n'.join([s['content'] for s in sections])
        declaration = self._extract_declaration(full_content)

        # 11. Map embedded links to projects and work experience
        if embedded_links:
            print("\nMapping embedded links to entries...")
            link_mapping = self._map_embedded_links(embedded_links, projects, work_experience)
            
            # Update projects with matched URLs
            for idx, project in enumerate(projects):
                key = f"project_{idx}"
                if key in link_mapping:
                    project['repository_url'] = link_mapping[key]
            
            # Update work_experience with matched URLs
            for idx, exp in enumerate(work_experience):
                key = f"work_experience_{idx}"
                if key in link_mapping:
                    exp['repository_url'] = link_mapping[key]

        # Use contact_info passed as parameter
        personal_info = self._extract_personal_info(section_map, contact_info)
        
        # Combine everything in the exact schema format
        complete_profile = {
            'personal_info': personal_info,
            'summary': summary,
            'work_experience': work_experience,
            'education': education,
            'projects': projects,
            'skills': skills,
            'certifications': certifications,
            'achievements': [{'title': a, 'description': a, 'issuer': None, 'date': None} for a in achievements],
            'languages': languages,
            'interests': interests,
            'volunteer_experience': volunteer_experience,
            'publications': publications,
            'declaration': declaration,
            'contact_preferences': {
                'preferred_email': personal_info.get('email'),
                'preferred_phone': personal_info.get('phone')
            },
            'extraction_metadata': {
                'total_tokens_used': self.total_tokens_used,
                'total_cost_usd': round(self.total_cost, 6),
                'extracted_at': datetime.now().isoformat(),
                'model': self.deployment,
                'sections_processed': len(sections)
            }
        }
        print(f"\n  Total tokens used: {self.total_tokens_used}")
        print(f"  Total cost: ${self.total_cost:.6f}")

        return complete_profile
    
    def _extract_personal_info(self, section_map: Dict, contact_info: Dict = None) -> Dict:
        """Extract personal information from the sections and contact info."""
        system_prompt = personal_info_system_prompt
        user_prompt = f"{personal_info_user_prompt.format(section_map=section_map)}"

        start_time = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            
            duration = time.time() - start_time
            response_content = response.choices[0].message.content
            
            usage = response.usage
            self.total_tokens_used += usage.total_tokens
            self.total_cost += (usage.prompt_tokens * self.pricing['input'] + 
                              usage.completion_tokens * self.pricing['output'])
            
            result = json.loads(response_content)
            personal_info = result.get('personal_info', {})
            
            # Merge with contact_info from hybrid extractor if available
            if contact_info:
                # Helper to check if a value is empty/not found/invalid
                def is_empty(val):
                    if not val:
                        return True
                    if isinstance(val, str):
                        val_lower = val.lower().strip()
                        # Check for common invalid values
                        if val_lower in ['not found', 'n/a', 'null', 'none', '']:
                            return True
                        # Check for invalid URLs (too short or just fragments)
                        if val.startswith('/') and len(val) < 20:  # Fragment like "/github"
                            return True
                    return False
                
                # Override email if LLM didn't find it or found "Not Found"
                if is_empty(personal_info.get('email')) and contact_info.get('emails'):
                    # Prefer cleaner emails (without special characters or concatenated text)
                    emails = contact_info['emails']
                    # Sort by length and cleanliness - prefer shorter, valid-looking emails
                    valid_emails = [e for e in emails if '@' in e and not any(c.isupper() for c in e.split('@')[1])]
                    if valid_emails:
                        personal_info['email'] = sorted(valid_emails, key=len)[0]
                    else:
                        personal_info['email'] = emails[0]
                
                # Override phone if LLM didn't find it or found "Not Found"
                if is_empty(personal_info.get('phone')) and contact_info.get('phones'):
                    personal_info['phone'] = contact_info['phones'][0]
                
                # Process links
                if contact_info.get('links'):
                    # Collect all github links first
                    github_links = [link for link in contact_info['links'] if 'github.com' in link.lower()]
                    linkedin_links = [link for link in contact_info['links'] if 'linkedin.com' in link.lower()]
                    twitter_links = [link for link in contact_info['links'] if 'twitter.com' in link.lower() or 'x.com' in link.lower()]
                    
                    # Assign GitHub URL (prefer profile over specific repos)
                    if is_empty(personal_info.get('github_url')) and github_links:
                        # Prefer shorter URLs (usually profile) over longer ones (specific repos)
                        personal_info['github_url'] = sorted(github_links, key=len)[0]
                    
                    # Assign LinkedIn URL
                    if is_empty(personal_info.get('linkedin_url')) and linkedin_links:
                        personal_info['linkedin_url'] = linkedin_links[0]
                    
                    # Assign Twitter URL
                    if is_empty(personal_info.get('twitter_url')) and twitter_links:
                        personal_info['twitter_url'] = twitter_links[0]
            
            # Ensure all fields exist
            personal_info.setdefault('full_name', None)
            personal_info.setdefault('email', None)
            personal_info.setdefault('phone', None)
            personal_info.setdefault('location', None)
            personal_info.setdefault('linkedin_url', None)
            personal_info.setdefault('github_url', None)
            personal_info.setdefault('twitter_url', None)
            personal_info.setdefault('portfolio_url', None)
            
            return personal_info
        except Exception as e:
            duration = time.time() - start_time
            self._record_error('_extract_personal_info', e)
            return {
                'full_name': None, 'email': None, 'phone': None, 'location': None,
                'linkedin_url': None, 'github_url': None, 'twitter_url': None, 'portfolio_url': None
            }

    
    def _extract_achievements(self, section_data) -> List[str]:
        """Extract achievements from dedicated section. Accepts either section_map or raw content list/string."""
        # Build content string resiliently
        content = ''
        if isinstance(section_data, dict) and 'achievements' in section_data:
            # Items may be dicts or strings
            items = section_data['achievements']
            parts = []
            for item in items:
                if isinstance(item, dict):
                    parts.append(item.get('content', ''))
                else:
                    parts.append(str(item))
            content = '\n\n'.join([p for p in parts if p])
        elif isinstance(section_data, list):
            content = '\n\n'.join([str(x) for x in section_data])
        elif isinstance(section_data, str):
            content = section_data
        if not content:
            return []
        
        # Enhanced extraction: handle all bullet styles
        achievements = []
        
        # Split by various bullet patterns
        import re
        # Match lines starting with bullets or numbered items
        bullet_pattern = r'^[\s]*[-•\*\→\d+\.)]\s+(.+)$'
        
        for line in content.split('\n'):
            line = line.strip()
            if not line:
                continue
                
            # Check for bullet patterns
            if re.match(r'^[\s]*[-•\*\→]', line):
                achievement = re.sub(r'^[\s]*[-•\*\→]\s*', '', line).strip()
                if achievement and len(achievement) > 10:  # Filter out very short entries
                    achievements.append(achievement)
            # Check for numbered achievements
            elif re.match(r'^\d+[\.)]\s+', line):
                achievement = re.sub(r'^\d+[\.)]\s+', '', line).strip()
                if achievement and len(achievement) > 10:
                    achievements.append(achievement)
            # Check if line looks like an achievement (starts with action verb, has numbers/metrics)
            elif re.match(r'^(Selected|Secured|Completed|Won|Achieved|Earned|Ranked)', line, re.IGNORECASE):
                if len(line) > 10:
                    achievements.append(line)
        
        # Deduplicate while preserving order
        seen = set()
        unique_achievements = []
        for ach in achievements:
            ach_lower = ach.lower().strip()
            if ach_lower not in seen:
                seen.add(ach_lower)
                unique_achievements.append(ach)
        
        return unique_achievements
    
    def _extract_certifications(self, content: str) -> List[Dict]:
        """Extract certifications."""
        system_prompt = certifications_system_prompt
        section_content_limited = content[:1500] if len(content) > 1500 else content
        user_prompt = f"{certifications_user_prompt.format(section_content_limited=section_content_limited)}"

        start_time = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=800
            )
            
            duration = time.time() - start_time
            response_content = response.choices[0].message.content
            
            usage = response.usage
            self.total_tokens_used += usage.total_tokens
            self.total_cost += (usage.prompt_tokens * self.pricing['input'] + 
                              usage.completion_tokens * self.pricing['output'])
            
            
            result = json.loads(response_content)
            return result.get('certifications', [])
        except Exception as e:
            self._record_error('_extract_certifications', e)
            return []
    
    def _extract_languages(self, content: str) -> List[Dict]:
        """Extract language proficiencies."""
        system_prompt = """You are an expert at extracting language proficiency information from resumes.
        Extract all languages mentioned with their proficiency levels.
        Return JSON: {"languages": [{"language_name": str, "proficiency": "Native|Fluent|Conversational|Intermediate|Basic|null"}]}"""
        
        user_prompt = f"Extract language proficiencies from:\n\n{content[:1000]}"
        
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=500
            )
            
            response_content = response.choices[0].message.content
            usage = response.usage
            self.total_tokens_used += usage.total_tokens
            self.total_cost += (usage.prompt_tokens * self.pricing['input'] + 
                              usage.completion_tokens * self.pricing['output'])
            
            result = json.loads(response_content)
            return result.get('languages', [])
        except Exception as e:
            self._record_error('_extract_languages', e)
            return []
    
    def _extract_interests(self, content: str) -> List[Dict]:
        """Extract interests and hobbies."""
        system_prompt = """You are an expert at extracting interests and hobbies from resumes.
        Return JSON: {"interests": [{"name": str, "description": "string|null"}]}"""
        
        user_prompt = f"Extract interests and hobbies from:\n\n{content[:1000]}"
        
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=500
            )
            
            response_content = response.choices[0].message.content
            usage = response.usage
            self.total_tokens_used += usage.total_tokens
            self.total_cost += (usage.prompt_tokens * self.pricing['input'] + 
                              usage.completion_tokens * self.pricing['output'])
            
            result = json.loads(response_content)
            return result.get('interests', [])
        except Exception as e:
            self._record_error('_extract_interests', e)
            return []
    
    def _extract_volunteer_experience(self, content: str) -> List[Dict]:
        """Extract volunteer experience."""
        system_prompt = """You are an expert at extracting volunteer experience from resumes.
        Return JSON with structure matching: {"volunteer_experience": [{"organization": str, "role": str, "cause": "Education|Environment|Health|Social|Tech|null", "location": str, "start_date": str, "end_date": str, "is_ongoing": bool, "responsibilities": [], "achievements": []}]}"""
        
        user_prompt = f"Extract volunteer experience from:\n\n{content[:1500]}"
        
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=1000
            )
            
            response_content = response.choices[0].message.content
            usage = response.usage
            self.total_tokens_used += usage.total_tokens
            self.total_cost += (usage.prompt_tokens * self.pricing['input'] + 
                              usage.completion_tokens * self.pricing['output'])
            
            result = json.loads(response_content)
            return result.get('volunteer_experience', [])
        except Exception as e:
            self._record_error('_extract_volunteer_experience', e)
            return []
    
    def _extract_publications(self, content: str) -> List[Dict]:
        """Extract publications and research papers."""
        system_prompt = """You are an expert at extracting publications from resumes.
        Return JSON: {"publications": [{"title": str, "authors": [], "publisher": str, "publication_type": "Journal|Conference|Article|Blog|Research Paper|null", "published_date": str, "url": str, "description": str}]}"""
        
        user_prompt = f"Extract publications from:\n\n{content[:1500]}"
        
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=1000
            )
            
            response_content = response.choices[0].message.content
            usage = response.usage
            self.total_tokens_used += usage.total_tokens
            self.total_cost += (usage.prompt_tokens * self.pricing['input'] + 
                              usage.completion_tokens * self.pricing['output'])
            
            result = json.loads(response_content)
            return result.get('publications', [])
        except Exception as e:
            self._record_error('_extract_publications', e)
            return []
    
    def _extract_declaration(self, content: str) -> Optional[str]:
        """Extract declaration statement from resume."""
        # Simple pattern matching for declaration
        import re
        declaration_pattern = r'(?i)(?:declaration|hereby declare)[:\s]+(.+?)(?=\n\n|\Z)'
        match = re.search(declaration_pattern, content, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None


class EnhancedResumeProcessor:
    """
    Complete pipeline: Markdown parsing + Azure GPT-4o extraction.
    Production-ready with error handling and monitoring.
    """
    
    def __init__(self, azure_config: AzureGPT4oConfig):
        self.extractor = AzureGPT4oExtractor(azure_config)
        # Metrics
        self.processing_stats = {
            'total_processed': 0,
            'successful': 0,
            'failed': 0,
            'total_cost': 0.0,
            'avg_processing_time': 0.0
        }
    
    def process_resume(self, markdown_content: str, resume_id: str, contact_info: Dict = None, metadata: Dict = None, embedded_links: List[str] = None) -> Dict:
        """
        Complete processing pipeline with error handling.
        
        Args:
            markdown_content: Cleaned markdown from integrated_resume_processor
            resume_id: Unique identifier for the resume
            contact_info: Contact information from hybrid_resume_extractor
            metadata: Additional metadata
            embedded_links: List of embedded links from PDF
            
        Returns:
            {
                'resume_id': str,
                'status': 'success' | 'failed',
                'data': {
                    'structured_profile': {...}
                },
                'metrics': {...}
            }
        """
        start_time = datetime.now()
        
        try:
            print(f"\n{'='*80}")
            print(f"Processing Resume: {resume_id}")
            print(f"{'='*80}")
            
            print("\nLLM Extraction...")
            
            structured_profile = self.extractor.extract_complete_profile(
                markdown_content=markdown_content,
                contact_info=contact_info,
                embedded_links=embedded_links
            )
            
            # Calculate processing time
            processing_time = (datetime.now() - start_time).total_seconds()
            
            # Update metrics
            self.processing_stats['total_processed'] += 1
            self.processing_stats['successful'] += 1
            self.processing_stats['total_cost'] += structured_profile['extraction_metadata']['total_cost_usd']
            
            result = {
                'resume_id': resume_id,
                'status': 'success',
                'data': {
                    'structured_profile': structured_profile
                },
                'metrics': {
                    'processing_time_seconds': processing_time,
                    'extraction_cost_usd': structured_profile['extraction_metadata']['total_cost_usd'],
                    'tokens_used': structured_profile['extraction_metadata']['total_tokens_used']
                }
            }
            
            print(f"\n✓ Processing complete: {processing_time:.2f}s, ${result['metrics']['extraction_cost_usd']:.6f}")
            
            return result
            
        except Exception as e:
            self.processing_stats['total_processed'] += 1
            self.processing_stats['failed'] += 1
            
            print(f"\n✗ Processing failed: {str(e)}")
            
            return {
                'resume_id': resume_id,
                'status': 'failed',
                'error': str(e),
                'processing_time': (datetime.now() - start_time).total_seconds()
            }
    
    def get_stats(self) -> Dict:
        """Get processing statistics."""
        if self.processing_stats['successful'] > 0:
            self.processing_stats['avg_cost_per_resume'] = (
                self.processing_stats['total_cost'] / self.processing_stats['successful']
            )
        return self.processing_stats
    
def main():
    # Azure OpenAI Configuration
    config = AzureGPT4oConfig(
        endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
    )
    
    # Initialize processors
    print("\n" + "🚀"*40)
    print("INITIALIZING RESUME PROCESSOR")
    print("🚀"*40)
    
    llm_processor = EnhancedResumeProcessor(config)
    integrated_processor = IntegratedResumeProcessor()
    
    print("\n" + "🎯"*40)
    print("PROCESSOR READY")
    print("🎯"*40 + "\n")
    
    # List of PDFs to process
    pdf_files = [
        "adil_sde_oc.pdf"

        # Add more PDF filenames here
    ]
    
    results = []
    output_dir = Path("llm_extracted_output")
    output_dir.mkdir(exist_ok=True)
    
    # Process multiple resumes in a loop
    for idx, pdf_filename in enumerate(pdf_files, 1):
        print("\n" + "="*100)
        print(f"📄 RESUME {idx}/{len(pdf_files)}: {pdf_filename}")
        print("="*100)
        
        pdf_path = Path(f"docling/resumes/{pdf_filename}")
        if not pdf_path.exists():
            print(f"⚠️  Error: PDF file not found at {pdf_path}")
            continue

        try:
            # Step 1: Use integrated processor to get markdown + contact info
            print("\n🔄 STEP 1: Processing PDF (structure fixing + contact extraction)...")
            integrated_result = integrated_processor.process_resume_complete(
                str(pdf_path),
                str(output_dir),
                extract_contact_with_ocr=True
            )
            
            # Get the corrected markdown and contact info
            markdown_content = integrated_result['corrected_markdown']
            contact_info = integrated_result['contact_info']
            embedded_links = contact_info.get('links', [])
            
            print(f"✅ Integrated processing complete:")
            print(f"   - Markdown: {len(markdown_content)} chars")
            print(f"   - Emails: {len(contact_info.get('emails', []))}")
            print(f"   - Phones: {len(contact_info.get('phones', []))}")
            print(f"   - Links: {len(embedded_links)}")
            
            # Step 2: LLM extraction
            print("\n🔄 STEP 2: LLM extraction (structured data)...")
            result = llm_processor.process_resume(
                markdown_content=markdown_content,
                resume_id=f"resume_{idx:03d}",
                contact_info=contact_info,
                metadata={'source': 'integrated_pipeline', 'filename': pdf_filename},
                embedded_links=embedded_links
            )
            
            # Add contact info to result for reference
            if result['status'] == 'success':
                result['data']['contact_info_raw'] = contact_info
            
            results.append(result)
            
            # Step 3: Save the structured output
            if result['status'] == 'success':
                output_file = output_dir / f"{Path(pdf_filename).stem}_structured.json"
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(result['data']['structured_profile'], f, indent=2, ensure_ascii=False)
                
                print(f"\n✅ Resume {idx} processing complete!")
                print(f"   - Name: {result['data']['structured_profile']['personal_info'].get('full_name', 'N/A')}")
                print(f"   - Email: {result['data']['structured_profile']['personal_info'].get('email', 'N/A')}")
                print(f"   - Phone: {result['data']['structured_profile']['personal_info'].get('phone', 'N/A')}")
                print(f"   - Work Experience: {len(result['data']['structured_profile']['work_experience'])} entries")
                print(f"   - Education: {len(result['data']['structured_profile']['education'])} entries")
                print(f"   - Projects: {len(result['data']['structured_profile']['projects'])} entries")
                print(f"   - Skills categories: {len(result['data']['structured_profile']['skills'])}")
                print(f"   - Certifications: {len(result['data']['structured_profile']['certifications'])} entries")
                print(f"   - Cost: ${result['metrics']['extraction_cost_usd']:.6f}")
                print(f"   - Output saved to: {output_file}")
            else:
                print(f"\n❌ Resume {idx} processing failed: {result.get('error', 'Unknown error')}")
            
        except Exception as e:
            print(f"❌ Error processing {pdf_filename}: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "🎉"*40)
    print("BATCH PROCESSING COMPLETE")
    print("🎉"*40)
    print(f"\n📊 Summary:")
    print(f"   - Total resumes processed: {len(results)}")
    print(f"   - Successful: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"   - Failed: {sum(1 for r in results if r['status'] == 'failed')}")
    print(f"   - Total cost: ${sum(r['metrics']['extraction_cost_usd'] for r in results if r['status'] == 'success'):.6f}")
    print(f"   - Output directory: {output_dir}\n")

if __name__ == "__main__":
    main()
