from src.engine import extract_skills, load_demo
from src.parser import parse_resume


def test_skill_extraction():
    assert extract_skills("Python and SQL") == {"Python", "SQL"}


def test_recommendation():
    category, results = load_demo().analyze("Python SQL Excel data analyst", 2)
    assert category == "Data Analytics"
    assert len(results) == 2
    assert results[0]["similarity"] >= results[1]["similarity"]


def test_text_parser():
    assert parse_resume("resume.txt", b"Python SQL") == "Python SQL"
