# Dataset sources

Public mirrors were used because the direct Kaggle download returned HTTP 403.
Raw files are kept unchanged. Review the upstream usage terms before redistributing data.

| Local file | Original dataset | Download mirror |
| --- | --- | --- |
| UpdatedResumeDataSet.csv | https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset | https://huggingface.co/datasets/brackozi/Resume |
| naukri_com-job_sample.csv | https://www.kaggle.com/datasets/PromptCloudHQ/jobs-on-naukricom | https://huggingface.co/datasets/jason1966/PromptCloudHQ_jobs-on-naukricom |
| linkedin_postings.csv.zip | https://www.kaggle.com/datasets/arshkon/linkedin-job-postings | https://huggingface.co/datasets/MichaelYitzchak/LinkedInJobPostings |

The LinkedIn archive contains postings.csv. Its skills_desc column is often empty. A later step can extract known skills from descriptions or join the original dataset's skill tables.

Run `python -m src.prepare_data` from the project folder to generate processed files. Identical resume texts are deduplicated, and conflicting labels are excluded. Jobs without a title or description are dropped. Job deduplication uses title, company, location and description.
