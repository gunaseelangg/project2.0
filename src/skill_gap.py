"""Compare recognized resume skills with skills mentioned in a job."""
import re

ALIASES = {
    "Python": ("python",), "SQL": ("sql",), "Pandas": ("pandas",),
    "NumPy": ("numpy",), "Excel": ("excel", "microsoft excel"),
    "Power BI": ("power bi", "powerbi"), "Tableau": ("tableau",),
    "Java": ("java",), "JavaScript": ("javascript", "java script"),
    "TypeScript": ("typescript",), "React": ("react", "react.js", "reactjs"),
    "HTML": ("html", "html5"), "CSS": ("css", "css3"),
    "Git": ("git",), "Statistics": ("statistics", "statistical analysis"),
    "Recruitment": ("recruitment", "recruiting"), "Communication": ("communication",),
    "Accounting": ("accounting",), "Marketing": ("marketing",),
    "Machine Learning": ("machine learning",), "Scikit-learn": ("scikit-learn", "sklearn"),
    "C++": ("c++",), "C#": ("c#",), "Django": ("django",),
    "Flask": ("flask",), "FastAPI": ("fastapi",), "Node.js": ("node.js", "nodejs"),
    "Tableau Prep": ("tableau prep",), "Project Management": ("project management",),
    "Data Analysis": ("data analysis",), "Data Visualization": ("data visualization", "data visualisation"),
    "Financial Reporting": ("financial reporting",), "Customer Service": ("customer service",),
}

PATTERNS = {
    name: re.compile(r"(?<!\w)(?:" + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
                     + r")(?!\w)", re.IGNORECASE)
    for name, aliases in ALIASES.items()
}

PRACTICE = {
    "Python": "Build a small script that reads a CSV and summarizes its rows.",
    "SQL": "Practice SELECT, JOIN and GROUP BY on a sample database.",
    "Pandas": "Clean a public CSV and summarize it with groupby.",
    "NumPy": "Practice array operations and indexing on a small dataset.",
    "Excel": "Create a workbook with lookup formulas and a pivot table.",
    "Power BI": "Build a dashboard from a sample sales dataset.",
    "Tableau": "Create an interactive dashboard using a public dataset.",
    "Java": "Build a small Java application using classes and collections.",
    "JavaScript": "Build an interactive page with events and data fetching.",
    "React": "Build a small React interface using components and state.",
    "HTML": "Create a semantic page with forms and headings.",
    "CSS": "Style a responsive page using Flexbox and Grid.",
    "Git": "Practice commits, branches and merging in a sample repository.",
    "Statistics": "Practice descriptive statistics and hypothesis testing on sample data.",
    "Machine Learning": "Train and evaluate a baseline model on a public dataset.",
    "Scikit-learn": "Build a preprocessing and classification pipeline with scikit-learn.",
    "Recruitment": "Practice writing a role description and an interview scorecard.",
    "Accounting": "Practice journal entries and financial statement preparation.",
    "Marketing": "Draft a campaign plan and define its success measures.",
    "Communication": "Write a concise project summary and practice presenting it.",
}


def find_skills(text):
    return {name for name, pattern in PATTERNS.items() if pattern.search(str(text))}


def gap_report(candidate_skills, job_text):
    mentioned = find_skills(job_text)
    matched = sorted(mentioned & set(candidate_skills))
    missing = sorted(mentioned - set(candidate_skills))
    return {
        "matched": matched,
        "missing": missing,
        "coverage": len(matched) / len(mentioned) if mentioned else None,
        "practice": [
            (skill, PRACTICE.get(skill, f"Review {skill} fundamentals and complete a small practical exercise."))
            for skill in missing
        ],
    }
