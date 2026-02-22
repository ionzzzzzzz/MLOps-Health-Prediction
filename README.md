# 🏥 Multi-Disease Prediction Hub (MLOps Pipeline)

## 👥 Team Information
| Role | Name | Student ID | Disease Model Assigned |
| :--- | :--- | :--- | :--- |
| **Team Leader** | [Bryan Gan Zijun] | [234024M] | Alzheimer's Disease |
| **Team Member** | [Ban Jia Hao] | [234363E] | Heart Failure |
| **Team Member** | [Lim Kai Heng Titus] | [232409L] | Lung Cancer |

---

## 🔗 Project URLs
* **GitHub Repository:** [Insert Link to your GitHub repo here]
* **Deployed Web Application:** [Insert Link to your Streamlit Cloud / Render / Heroku app here]
* **Demonstration Video:** [Insert Link to your MP4 video or YouTube link here]

---

## 📁 Folder Structure
This repository is organized according to MLOps best practices:

```text
├── .github/workflows/       # CI/CD pipelines (GitHub Actions)
├── data/                    # Tracked by DVC (Do not commit large CSVs directly to Git)
│   ├── cancer patient data sets.csv
│   └── [other datasets].csv
├── models/                  # Saved PyCaret ML pipelines
│   ├── alzheimers_final_pipeline.pkl
│   ├── heart_failure_pipeline.pkl
│   └── lung_cancer_pipeline.pkl
├── notebooks/               # Jupyter notebooks for EDA and initial model training
│   └── lung_cancer_analysis.ipynb
├── src/                     # Source code for the application
│   └── app.py               # Main Streamlit web application
├── conf/                    # Hydra configuration files
│   └── config.yaml          
├── .gitignore               # Ignored files (e.g., .venv, mlruns/)
├── Dockerfile               # Docker configuration for containerized deployment
├── pyproject.toml           # Poetry dependency management file
├── requirements.txt         # Exported dependencies for standard pip installs
└── README.md                # Project documentation