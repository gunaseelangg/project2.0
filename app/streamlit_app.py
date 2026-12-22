import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from src.engine import load_app_engine
from src.parser import parse_resume
from src.skill_gap import find_skills, gap_report

st.set_page_config(page_title="SmartHire", page_icon="💼", layout="wide")
st.title("SmartHire")
st.caption("Resume matching and career guidance")

page = st.sidebar.radio("Explore SmartHire", ["Resume analysis", "Job families"])
if page == "Job families":
    report = Path(__file__).resolve().parents[1] / "reports" / "clustering"
    families = json.loads((report / "examples.json").read_text(encoding="utf-8"))
    st.header("Job families")
    st.write("Explore similar careers, common skills and example listings before choosing a direction.")
    families.sort(key=lambda family: family["label"].casefold())
    default = next((i for i, f in enumerate(families) if f["label"] == "Software engineering"), 0)
    selected_family = st.selectbox("Choose a career group", range(len(families)), index=default,
                                   format_func=lambda i: families[i]["label"])
    family = families[selected_family]
    st.subheader(family["label"])
    st.metric("Listings in this group", f"{family['jobs']:,}")
    st.markdown("**Common skills and keywords**")
    st.write(" · ".join(family["common_skills"]) or "No known skills detected.")
    st.subheader("Example listings")
    for job in family["listings"]:
        with st.container(border=True):
            st.markdown(f"**{job['title']}**")
            st.write(f"{job['company'] or 'Company not listed'} · {job['location'] or 'Location not listed'}")
            st.caption("Detected skills: " + (", ".join(job["skills"]) or "None in the vocabulary"))
    with st.expander("How are these groups created?"):
        st.write("Machine learning groups similar job titles and skills. The labels summarize each group and may include mixed roles.")
    st.info("To find jobs for your own resume, open Resume analysis in the sidebar.")
    st.stop()


@st.cache_resource
def get_engine():
    return load_app_engine()


with st.sidebar:
    st.header("Resume analysis")
    count = st.slider("Number of job results", 1, 10, 5)
    location = st.text_input("Location filter", placeholder="Any location")
    experience = st.selectbox("Experience filter",
                              ["Any", "Entry / internship", "Associate", "Mid / senior",
                               "Director / executive", "Not specified"])
    st.caption("Year ranges are grouped approximately. Jobs without a matching level are excluded.")
    st.caption("Recommendations use the saved Naukri and LinkedIn job corpus.")
    if st.button("Clear results"):
        st.session_state.pop("analysis", None)
        st.session_state.pop("selected_job", None)

uploaded = st.file_uploader("Upload a resume", type=["pdf", "docx", "txt"])
text = st.text_area("Or paste resume text", height=160)
if st.button("Analyze resume", type="primary"):
    st.session_state.pop("analysis", None)
    st.session_state.pop("selected_job", None)
    try:
        resume = parse_resume(uploaded.name, uploaded.getvalue()) if uploaded else text
        if not resume.strip():
            st.warning("Please provide readable resume text. Scanned PDFs are not supported.")
        else:
            with st.spinner("Ranking jobs and checking skills..."):
                category, jobs = get_engine().analyze(resume, count, location, experience)
                st.session_state["analysis"] = {
                    "category": category, "jobs": jobs, "skills": find_skills(resume)
                }
    except Exception as error:
        st.error(f"Could not analyze this resume: {error}")

if "analysis" in st.session_state:
    result = st.session_state["analysis"]
    jobs = result["jobs"]
    st.divider()
    st.metric("Predicted category", result["category"])
    st.caption("Category prediction is experimental. Similarity does not predict hiring.")
    if not jobs:
        st.warning("No matching jobs found. Try a broader location or experience filter.")
    else:
        matches, gaps = st.tabs(["Matched jobs", "Skill gap & learning plan"])
        with matches:
            for rank, job in enumerate(jobs, 1):
                with st.container(border=True):
                    st.subheader(f"{rank}. {job['title']}")
                    st.write(f"{job['company']} · {job['location']}")
                    st.caption(f"Source: {job['source']}")
                    st.metric("Text similarity", f"{job['similarity']:.1%}")
                    if job.get("experience"):
                        st.write("Experience:", job["experience"])
                    explanation = gap_report(result["skills"], job.get("skills_text", "") + " " + job["description"])
                    if explanation["matched"]:
                        st.write("Why this matches: shared skills include " + ", ".join(explanation["matched"]) + ".")
                    else:
                        st.write("This result matches your resume text. No shared known skills were detected.")
                    with st.expander("Job description excerpt"):
                        st.write(job["description"])
        with gaps:
            st.subheader("Skill gap analysis")
            selected = st.selectbox(
                "Choose a recommended job", range(len(jobs)), key="selected_job",
                format_func=lambda i: f"{i + 1}. {jobs[i]['title']} · {jobs[i]['company']}"
            )
            job = jobs[selected]
            report = gap_report(result["skills"], job.get("skills_text", "") + " " + job["description"])
            left, middle, right = st.columns(3)
            left.metric("Matched skills", len(report["matched"]))
            middle.metric("Skills to develop", len(report["missing"]))
            right.metric("Detected skill coverage",
                         f"{report['coverage']:.0%}" if report["coverage"] is not None else "N/A")
            st.caption("Coverage compares recognized skill terms in the job text and resume. Job mentions may include preferred skills.")
            st.markdown("**Matched skills**")
            st.write(", ".join(report["matched"]) or "No matching skills detected.")
            st.markdown("**Skills to develop**")
            st.write(", ".join(report["missing"]) or "No missing recognized skills detected.")
            if report["practice"]:
                st.markdown("**Learning plan**")
                for skill, activity in report["practice"]:
                    st.write(f"- **{skill}** — {activity}")
            st.caption("Skill detection uses a fixed vocabulary and may miss synonyms or context.")
