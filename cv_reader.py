"""Pick the form's fields out of a CV without any AI service."""
import re
from datetime import date

EDUCATION = [
    ("PhD", r"\bph\.?\s?d\b|\bdoctorate\b|\bdoctor of philosophy\b"),
    ("Master's Degree", r"\bmaster(?:'s|’s|s)?\b(?=\s+(?:degree|of|in)\b)|\bm\.?sc\b|\bmba\b"),
    ("Bachelor's Degree", r"\bbachelor(?:'s|’s|s)?\b|\bb\.?sc\b|\bb\.?eng\b"),
    ("High School", r"\bhigh school\b|\bsecondary school\b"),
]


def read_cv(text: str, job_titles: list[str], today: date | None = None) -> dict:
    """Return age, years_of_experience, gender, education_level and job_title; None when not found."""
    low = re.sub(r"\s+", " ", text).lower()
    year = (today or date.today()).year

    age = re.search(r"\bage\s*[:\-]?\s*(\d{2})\b", low)
    born = re.search(r"\b(?:born|date of birth|birth date|dob)\b.{0,25}?((?:19|20)\d{2})", low)
    years = re.findall(r"\b(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b(?=[^.]{0,40}\bexperience\b)", low)
    years += re.findall(r"\bexperience\b\s*[:\-]?\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b", low)
    gender = re.search(r"\b(?:gender|sex)\s*[:\-]?\s*(female|male)\b", low)

    # The title nearest the top is the current one; "Senior Data Engineer" beats "Data Engineer".
    found = []
    for title in job_titles:
        hit = re.search(rf"(?<!\w){re.escape(title.lower())}(?!\w)", low)
        if hit:
            found.append((hit.end(), -len(title), title))

    return {
        "age": int(age[1]) if age else year - int(born[1]) if born else None,
        "years_of_experience": max(map(int, years)) if years else None,
        "gender": gender[1].title() if gender else None,
        "education_level": next((level for level, words in EDUCATION if re.search(words, low)), None),
        "job_title": min(found)[2] if found else None,
    }
