import re
from app.chunking.base import count_tokens
from app.chunking.recursive import recursive_split

# Matches markdown headings AND all-caps section titles common in legal/financial docs
_HEADING = re.compile(
    r"^(#{1,4}\s.+|[A-Z][A-Z\s\-]{4,}:?\s*)$",
    re.MULTILINE,
)
_MAX_SECTION = 700


def section_aware_split(text: str, max_size: int = _MAX_SECTION) -> list[str]:
    """
    Split at document section headings first, preserving structural
    boundaries. Each section is then recursively split if it exceeds
    max_size. Best for structured documents: legal contracts, research
    papers, financial filings, technical manuals.

    Heading detection covers:
    - Markdown: ## Introduction
    - ALL CAPS: RISK FACTORS, ITEM 1. BUSINESS
    - Numbered: 1. Overview, Section 2.3
    """
    boundaries = [m.start() for m in _HEADING.finditer(text)]
    if not boundaries:
        return recursive_split(text, size=max_size)

    boundaries = [0] + boundaries + [len(text)]
    sections = [text[boundaries[i]:boundaries[i + 1]].strip()
                for i in range(len(boundaries) - 1)
                if text[boundaries[i]:boundaries[i + 1]].strip()]

    chunks = []
    for section in sections:
        if count_tokens(section) <= max_size:
            chunks.append(section)
        else:
            chunks.extend(recursive_split(section, size=max_size))
    return [c for c in chunks if c.strip()]
