"""Unit tests for the skill dictionary and the entry-level pattern.

Spark evaluates these regexes with Java's engine; the patterns only use syntax that
behaves the same in Python's `re`, so we can test them here quickly.
Run: python -m pytest tests
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skills import ENTRY_PATTERN, SKILLS  # noqa: E402

PAT = {k: re.compile(p) for k, p in SKILLS.items()}


def found(text):
    t = text.lower()
    return {k for k, p in PAT.items() if p.search(t)}


def test_java_is_not_javascript():
    assert "Java" not in found("Senior JavaScript developer")
    assert "JavaScript" in found("Senior JavaScript developer")
    assert "Java" in found("Java / Spring Boot engineer")


def test_c_family_boundaries():
    s = found("We use C# and .NET, some C++ for drivers")
    assert {"C#", "C++"} <= s
    assert "C" not in s


def test_go_needs_context():
    assert "Go" not in found("ready to go live next week")
    assert "Go" in found("Golang developer")


def test_ukrainian_soft_skills():
    assert "English" in found("Англійська на рівні B2")
    assert "Communication" in found("Комунікабельність та відповідальність")


def test_entry_pattern():
    hit = lambda t: re.search(ENTRY_PATTERN, t.lower()) is not None
    assert hit("Шукаємо студента старших курсів")
    assert hit("Trainee QA engineer, no experience required")
    assert hit("Стажування для початківців, навчимо з нуля")
    assert not hit("Senior engineer with 5+ years of experience")


def test_every_pattern_compiles_and_is_specific():
    # no pattern should match an empty or trivial text
    assert found("") == set()
    assert found("the a and of") == set()


def test_cv_match_ranks_relevant_job_first():
    import pandas as pd
    from cv_match import cv_skills, match
    jobs = pd.DataFrame({
        "title": ["Junior Python Developer", "Senior Java Engineer", "Sales Manager", "Python Data Analyst"],
        "description": ["python sql django remote", "java spring kafka", "b2b sales crm", "python pandas sql"],
        "skills": [["Python", "SQL", "Django"], ["Java", "Spring", "Kafka"], ["B2B Sales", "CRM"], ["Python", "Pandas", "SQL"]],
        "exp_years": [0, 6, 2, 0], "entry_level": [True, False, False, True], "remote": [True] * 4,
        "cities": [[]] * 4, "category": ["Python", "Java", "Sales", "Analyst"], "cities_raw": [""] * 4,
        "salary_raw": [""] * 4, "published": [""] * 4, "url": ["u1", "u2", "u3", "u4"], "company": ["a"] * 4})
    cv = "Student. I know Python, pandas and SQL."
    assert {"Python", "Pandas", "SQL"} <= set(cv_skills(cv))
    res = match(cv, cv_skills(cv), 0, jobs, 3)
    assert res["url"][0] in ("u1", "u4") and "u2" not in list(res["url"][:2])
