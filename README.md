# Fake Job Detection System

## Project Overview
The Fake Job Detection System is a Machine Learning-based web application developed using Python and Flask. It helps identify whether a job posting is genuine or fake by analyzing the job description.

## Technologies Used
- Python
- Flask
- Machine Learning
- Scikit-learn
- Pandas
- TF-IDF Vectorization
- Logistic Regression
- HTML and CSS

## Key Features
- Job description input
- Fake and legitimate job classification
- Machine Learning-based prediction
- Job recommendations for legitimate postings
- User-friendly web interface

## Project Structure
```text
Fake-Job-Detection-System/
│
├── app.py
├── train_model.py
├── fake_job_model.pkl
├── vectorizer.pkl
├── fake_job_postings.csv
├── requirements.txt
├── templates/
│   ├── index.html
│   └── recommendations.html
└── README.md
```

## Installation and Setup

1. Clone the repository:
```bash
git clone https://github.com/PMGAWADE/Fake-Job-Detection-System.git
```

2. Navigate to the project folder:
```bash
cd Fake-Job-Detection-System
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
python app.py
```

5. Open the local URL displayed in the terminal in your browser.

## Machine Learning Approach
- TF-IDF for text feature extraction.
- Logistic Regression for job classification.
- Joblib for saving and loading the trained model and vectorizer.

## Author
**Pavan Gawade**

GitHub: https://github.com/PMGAWADE
