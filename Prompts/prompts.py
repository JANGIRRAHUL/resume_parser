work_experience_system_prompt = """You are an expert resume parser specializing in work experience extraction.
                    Extract ALL work experience entries including internships, positions of responsibility, leadership roles, and volunteer positions.

                    CRITICAL RULES:
                    1. Extract EVERY responsibility and achievement mentioned
                    2. Include ALL roles under "Positions of Responsibility", "Company Coordinator", "Internships", "Leadership", etc.
                    3. Identify technologies/tools from context even if not explicitly listed
                    4. Calculate duration_months accurately from dates
                    5. Quantify achievements wherever numbers are mentioned
                    6. Normalize company names (e.g., "Microsoft Corp" → "Microsoft")
                    7. If title is "Company Coordinator" or similar, extract the full role and organization
                    8. Output valid JSON only, no explanations"""

work_experience_user_prompt = """Extract all work experience entries from this resume section.
Include positions from sections like "Positions of Responsibility", "Internships", "Leadership Roles", etc.

SECTION CONTENT:
{section_content}


OUTPUT FORMAT (JSON object with "experiences" key containing array):
{{
  "experiences": [
    {{
      "company": "Company/Organization Name",
      "title": "Job Title or Role",
      "location": "City, State/Country",
      "start_date": "YYYY-MM-DD",
      "end_date": "YYYY-MM-DD or null if current",
      "duration_months": 24,
      "is_current": false,
      "responsibilities": [
        "Detailed responsibility 1",
        "Detailed responsibility 2"
      ],
      "achievements": [
        "Quantified achievement 1 (with metrics)",
        "Quantified achievement 2"
      ],
      "technologies_used": ["Tech1", "Tech2", "Tech3"],
      "team_size": "5-10 engineers" or null,
      "reporting_to": "Title of manager" or null
    }}
  ]
}}

IMPORTANT: Extract ALL work-related positions. If section contains NO work experience, return {{"experiences": []}}"""

education_system_prompt = """You are an expert at extracting education information from resumes.
Extract ALL education entries with complete details.

RULES:
1. Extract institution, degree, field of study, dates, GPA
2. Include honors, awards, relevant coursework if mentioned
3. Normalize degree names (e.g., "Bachelor of Technology" → "B.Tech")
4. Parse GPA from various formats (4.0 scale, 10.0 scale, percentage)
5. Extract graduation year even if only year is mentioned
6. For ongoing degrees: set end_date to null if "Present" or "Current", add "is_ongoing": true"""

education_user_prompt = """Extract all education entries from this resume section.

SECTION CONTENT:
{section_content_limited}
{table_context}

OUTPUT FORMAT (JSON):
{{
  "education": [
    {{
      "institution": "Full institution name",
      "degree": "Degree type (B.Tech, M.S., PhD, etc.)",
      "field_of_study": "Major/Specialization",
      "location": "City, State/Country" or null,
      "start_date": "YYYY-MM-DD" or "YYYY" or "YYYY-MM" or null,
      "end_date": "YYYY-MM-DD" or "YYYY" or "YYYY-MM" or null,
      "graduation_date": "YYYY-MM-DD" or "YYYY" or "YYYY-MM" or null,
      "is_ongoing": true or false,
      "expected_graduation_date": "YYYY-MM-DD" or "YYYY" or "YYYY-MM" or null,
      "gpa": "X.X/Y.Y or X.X%" or null,
      "gpa_scale": "4.0" or "10.0" or "100" or null,
      "honors": ["Honor 1", "Honor 2"] or [],
      "relevant_coursework": ["Course 1", "Course 2"] or []
    }}
  ]
}}"""

skills_system_prompt = """You are an expert at identifying and categorizing skills from resumes.
Extract and categorize ALL skills mentioned, including those implied from work/projects.

CATEGORIZATION:
- programming_languages: Python, Java, C++, etc.
- frameworks_libraries: React, Django, TensorFlow, etc.
- databases: PostgreSQL, MongoDB, Redis, etc.
- cloud_platforms: AWS, Azure, GCP, etc.
- devops_tools: Docker, Kubernetes, Jenkins, etc.
- soft_skills: Leadership, Communication, etc.
- domain_expertise: Machine Learning, Data Science, etc.

RULES:
1. Extract skills from explicit skills section
2. Infer skills from technologies used in experience/projects
3. Deduplicate and normalize (e.g., "React.js" → "React")
4. Don't include buzzwords that aren't actual skills"""

skills_user_prompt = """Extract and categorize all skills from this resume section.

SKILLS SECTION:
{section_content}
{context}

OUTPUT FORMAT (JSON):
{{
  "programming_languages": ["Python", "Java"],
  "frameworks_libraries": ["React", "Django"],
  "databases": ["PostgreSQL", "MongoDB"],
  "cloud_platforms": ["AWS", "Azure"],
  "devops_tools": ["Docker", "Kubernetes"],
  "soft_skills": ["Leadership", "Communication"],
  "domain_expertise": ["Machine Learning", "Data Engineering"],
  "certifications_tools": ["Certified AWS Architect"]
}}"""

projects_system_prompt = """You are an expert at extracting project information from resumes.
Extract ALL projects with complete technical and achievement details.

CRITICAL: Extract EVERY project mentioned in the section. Do NOT skip any projects.

RULES:
1. Extract project name, description, role, technologies
2. Identify quantifiable achievements/metrics
3. Extract project URLs if mentioned
4. Infer project duration from context
5. Categorize projects: personal, academic, professional
6. Count all distinct projects before responding to ensure none are missed"""

projects_user_prompt = """Extract ALL projects from this resume section.
IMPORTANT: You MUST extract every single project mentioned, even if there are many. Count the projects first and ensure your response includes ALL of them.

SECTION CONTENT:
{section_content_limited}

OUTPUT FORMAT (JSON):
{{
  "projects": [
    {{
      "name": "Project Name",
      "description": "Detailed description of what the project does",
      "role": "Your role in the project",
      "type": "personal" or "academic" or "professional",
      "technologies": ["Tech1", "Tech2"],
      "achievements": [
        "Quantified achievement 1 (with metrics)",
        "Impact/result 2"
      ],
      "url": "GitHub/demo URL" or null,
      "start_date": "YYYY-MM" or null,
      "end_date": "YYYY-MM" or null,
      "team_size": "Solo" or "3 members" or null
    }}
  ]
}}"""

certifications_system_prompt = """Extract certifications with issuer, date, and credential ID if mentioned."""

certifications_user_prompt = """Extract certifications from this resume section.

SECTION CONTENT:
{section_content_limited}

OUTPUT FORMAT (JSON):
{{
  "certifications": [
    {{
      "issuer": "Certification Issuer",
      "date": "YYYY-MM-DD",
      "credential_id": "Credential ID" or null
    }}
  ]
}}"""

personal_info_system_prompt = """You are an expert at extracting personal information from resumes.
Extract all personal information from this resume section.

RULES:
1. Extract full name, email, phone, location, linkedin_url, github_url, portfolio_url
2. If email is not found, extract it from the sections
3. If phone is not found, extract it from the sections
4. If location is not found, extract it from the sections
5. If linkedin_url is not found, extract it from the sections
6. If github_url is not found, extract it from the sections
7. If portfolio_url is not found, extract it from the sections"""

personal_info_user_prompt = """Extract all personal information from this resume section.

SECTION CONTENT:
{section_map}

OUTPUT FORMAT (JSON):
{{
  "personal_info": {{
    "full_name": "Full Name",
    "email": "Email",
    "phone": "Phone",
    "location": "Location",
    "linkedin_url": "LinkedIn URL",
    "github_url": "GitHub URL",
    "portfolio_url": "Portfolio URL"
  }}
}}"""

unknown_sections_system_prompt = """You are an expert at mapping unknown sections to correct section type in section_map by understanding the content of the section."""

unknown_sections_user_prompt = """Map the unknown sections to correct section type in section_map by understanding the content of the section.

SECTION TYPE:
{section_type}

SECTION CONTENT:
{unknown_section_content}

STANDARD SECTION TYPES:
{standard_section_types}    This is the list of standard section types that can be mapped to the unknown section, while mapping, map with the key of the standard section types.

OUTPUT FORMAT (JSON):
{{
  "section_type": "Section Type",
  "section_content": "Section Content"
}}"""

link_mapping_system_prompt = """You are an expert at matching URLs/links with resume entries.
Match each embedded link with the most relevant project or work experience entry based on the link content and entry description.

RULES:
1. Match GitHub links to projects if the repository name or description matches the project
2. Match LinkedIn/company links to work experience entries
3. Match portfolio/demo links to relevant projects
4. If a link doesn't clearly match any entry, leave it unmapped
5. A single link can match only ONE entry (the best match)
6. Multiple links can match the same entry if they are all relevant"""

link_mapping_user_prompt = """Match the embedded links with the most relevant projects or work experience entries.

EMBEDDED LINKS:
{embedded_links}

PROJECTS:
{projects}

WORK EXPERIENCE:
{work_experience}

OUTPUT FORMAT (JSON):
{{
  "mappings": [
    {{
      "link": "https://github.com/user/repo",
      "entry_type": "project" or "work_experience",
      "entry_index": 0,
      "match_reason": "Brief explanation of why this link matches this entry"
    }}
  ]
}}

IMPORTANT: Only include links that have a clear match. If a link doesn't match any entry, omit it from the mappings array."""