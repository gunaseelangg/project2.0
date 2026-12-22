from src.skill_gap import find_skills, gap_report


def test_aliases_and_boundaries():
    skills = find_skills("JavaScript, sklearn and PowerBI")
    assert {"JavaScript", "Scikit-learn", "Power BI"} <= skills
    assert "Java" not in skills


def test_gap_report():
    report = gap_report(find_skills("Python SQL"), "Python, SQL and Power BI")
    assert report["matched"] == ["Python", "SQL"]
    assert report["missing"] == ["Power BI"]
    assert report["coverage"] == 2 / 3
    assert report["practice"][0][0] == "Power BI"


def test_no_known_skills():
    assert gap_report(set(), "General office duties")["coverage"] is None
