"""
Shared variation definitions for data augmentation.

These variations are used across different modules for generating
diverse training data. Customize DOMAIN_VARIATIONS for your specific use case.
"""

from dataclasses import dataclass, asdict
from typing import List


@dataclass
class Variation:
    """Represents a single variation for data augmentation."""
    type: str
    value: str
    description: str

    def to_dict(self):
        return asdict(self)


# Language Variations - different speaking patterns and styles
LANGUAGE_VARIATIONS: List[Variation] = [
    Variation("language_patterns", "formal", "Uses polite constructions, proper grammar, complete sentences. Common phrases: 'Would you please assist me', 'I require assistance', 'Could you kindly explain'"),
    Variation("language_patterns", "casual", "Relaxed, informal language with contractions and colloquialisms. Common phrases: 'Hey, can you', 'I need help with', 'Quick question'"),
    Variation("language_patterns", "context_setting", "Provides background information before request. Common patterns: 'I'm working on X and trying to', 'I have this problem where', 'So I'm dealing with'"),
    Variation("language_patterns", "minimal", "Brief, direct requests with minimal context or politeness markers. Common patterns: 'explain X', 'what's X', 'help with X'"),
    Variation("language_patterns", "technical", "Uses domain-specific terminology and commands. Common patterns: 'Parse this JSON', 'Debug this code', 'Analyze this dataset'"),
    Variation("language_patterns", "urgent", "Emphasizes time pressure and immediacy. Common patterns: 'ASAP', 'urgent help needed', 'quick question', 'need this right now'"),
    Variation("language_patterns", "exploratory", "Open-ended, thinking-out-loud style. Common patterns: 'I wonder if', 'What if we tried', 'I'm exploring', 'Could there be'"),
    Variation("language_patterns", "academic", "Formal academic writing style. Common patterns: 'To what extent', 'In what ways', 'Analyze the implications', 'Please evaluate'"),
    Variation("language_patterns", "business", "Professional corporate communication. Common patterns: 'Per our discussion', 'I'm reaching out to', 'Would you be able to assist with', 'Following up on'"),
    Variation("language_patterns", "tutorial", "Learning-focused requests. Common patterns: 'Can you explain step by step', 'Help me understand', 'Show me how to', 'Walk me through'"),
    Variation("language_patterns", "skeptical", "Questioning or doubtful tone. Common patterns: 'Are you sure', 'How do I know', 'Can you prove', 'Is this accurate'"),
    Variation("language_patterns", "collaborative", "Team-oriented language. Common patterns: 'Let's figure this out', 'Can we work on', 'How about we', 'What do you think about'"),
    Variation("language_patterns", "debugging", "Problem-solving focused. Common patterns: 'Why isn't this working', 'What's wrong with', 'How do I fix', 'Getting this error'"),
    Variation("language_patterns", "comparative", "Seeking alternatives or comparisons. Common patterns: 'What's better', 'Which is more', 'Compare these', 'Pros and cons of'"),
    Variation("language_patterns", "iterative", "Refinement-focused requests. Common patterns: 'Can you improve this', 'Make it more', 'Refine this', 'Another version but'"),
    Variation("language_patterns", "hypothetical", "Speculative scenarios. Common patterns: 'What would happen if', 'Suppose that', 'In case of', 'Imagine if'"),
    Variation("language_patterns", "procedural", "Process-oriented requests. Common patterns: 'What are the steps to', 'How do I go about', 'What's the process for', 'Guide me through'"),
    Variation("language_patterns", "clarifying", "Seeking additional explanation. Common patterns: 'Could you elaborate on', 'What do you mean by', 'I don't understand', 'Please clarify'"),
    Variation("language_patterns", "verification", "Confirmation-seeking. Common patterns: 'Is this correct', 'Am I right that', 'Can you confirm', 'Does this look right'"),
    Variation("language_patterns", "experiential", "Personal experience focused. Common patterns: 'In my experience', 'When I tried', 'I've been working with', 'I noticed that'"),
]

# Seniority Variations - different experience levels
SENIORITY_VARIATIONS: List[Variation] = [
    Variation("seniority", "Entry-Level", "0-2 years experience"),
    Variation("seniority", "Mid-Level", "3-6 years experience"),
    Variation("seniority", "Management-Level", "6-10 years experience"),
    Variation("seniority", "Senior Management", "10-15 years experience"),
    Variation("seniority", "Executive-Level", "15+ years experience"),
    Variation("seniority", "Subject Matter Expert", "Cross-Level"),
]

# Domain Variations - different expertise areas
# Customize these for your specific domain/industry
DOMAIN_VARIATIONS: List[Variation] = [
    Variation("domain", "Technical Support", "Technical troubleshooting and problem-solving expert"),
    Variation("domain", "Implementation", "System implementation and deployment expert"),
    Variation("domain", "Configuration", "System configuration and customization expert"),
    Variation("domain", "Integration", "System integration and API expert"),
    Variation("domain", "Analytics", "Data analytics and reporting expert"),
    Variation("domain", "Administration", "System administration and operations expert"),
]

# University Variations - different educational backgrounds
UNIVERSITY_VARIATIONS: List[Variation] = [
    # United States
    Variation("university", "MIT", "Strong technical and system architecture focus"),
    Variation("university", "Stanford", "Innovation and business process optimization"),
    Variation("university", "UC Berkeley", "Data-driven process analysis approach"),
    Variation("university", "Georgia Tech", "Technical implementation focus"),
    Variation("university", "Purdue University", "Industrial process management focus"),
    Variation("university", "Northwestern University", "Business process integration focus"),
    Variation("university", "University of Texas Austin", "Enterprise systems specialization"),
    Variation("university", "Carnegie Mellon", "Software systems and automation focus"),

    # India
    Variation("university", "IIT Bombay", "Technical process engineering focus"),
    Variation("university", "IIT Delhi", "Systems integration and automation"),
    Variation("university", "IIT Madras", "Enterprise architecture focus"),
    Variation("university", "IIT Kanpur", "Process optimization approach"),
    Variation("university", "BITS Pilani", "Technical implementation focus"),

    # Canada
    Variation("university", "University of Toronto", "Enterprise systems research focus"),
    Variation("university", "University of British Columbia", "Business process management"),
    Variation("university", "McGill University", "Integration and automation focus"),
    Variation("university", "University of Waterloo", "Technical systems approach"),

    # Mexico
    Variation("university", "UNAM", "Business process implementation focus"),
    Variation("university", "Tecnológico de Monterrey", "Enterprise systems integration"),
    Variation("university", "IPN", "Technical process management"),

    # Brazil
    Variation("university", "University of São Paulo", "Process engineering focus"),
    Variation("university", "UNICAMP", "Systems implementation approach"),
    Variation("university", "Federal University of Rio de Janeiro", "Enterprise automation"),

    # Russia
    Variation("university", "Moscow State University", "Systematic process approach"),
    Variation("university", "ITMO University", "Technical systems focus"),
    Variation("university", "Bauman Moscow State Technical University", "Engineering process focus"),

    # China
    Variation("university", "Tsinghua University", "Enterprise systems engineering"),
    Variation("university", "Peking University", "Business process optimization"),
    Variation("university", "Shanghai Jiao Tong University", "Technical implementation"),
    Variation("university", "Zhejiang University", "Process automation focus"),

    # Singapore
    Variation("university", "NUS", "Enterprise systems integration"),
    Variation("university", "NTU", "Technical process management"),

    # Japan
    Variation("university", "University of Tokyo", "Systematic approach to processes"),
    Variation("university", "Kyoto University", "Technical systems optimization"),
    Variation("university", "Waseda University", "Business process engineering"),

    # South Korea
    Variation("university", "Seoul National University", "Enterprise systems focus"),
    Variation("university", "KAIST", "Technical process automation"),

    # Germany
    Variation("university", "TU Munich", "Engineering systems approach"),
    Variation("university", "RWTH Aachen", "Technical process engineering"),

    # UK
    Variation("university", "University of Cambridge", "Systems analysis focus"),
    Variation("university", "Imperial College London", "Technical implementation"),

    # Australia
    Variation("university", "University of Melbourne", "Enterprise systems management"),
    Variation("university", "University of Sydney", "Business process integration"),
]


def get_random_variations(
    language: bool = True,
    seniority: bool = True,
    domain: bool = True,
    university: bool = True
) -> List[Variation]:
    """
    Get a random set of variations for augmentation.

    Args:
        language: Include a random language variation
        seniority: Include a random seniority variation
        domain: Include a random domain variation
        university: Include a random university variation

    Returns:
        List of randomly selected Variation objects
    """
    import random

    variations = []

    if language:
        variations.append(random.choice(LANGUAGE_VARIATIONS))
    if seniority:
        variations.append(random.choice(SENIORITY_VARIATIONS))
    if domain:
        variations.append(random.choice(DOMAIN_VARIATIONS))
    if university:
        variations.append(random.choice(UNIVERSITY_VARIATIONS))

    return variations
