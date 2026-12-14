
# 📧 Email Spam Detection

🚀 **[Click Here to View Live Project](https://email-spam-detection-zx7obmfgx3jhlznujyvcke.streamlit.app/)**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://email-spam-detection-zx7obmfgx3jhlznujyvcke.streamlit.app/)

Machine Learning Based Email Spam Classification System

# Email Spam Classifier

A Machine Learning based Email Spam Detection System built using Python, NLP and Streamlit.

## Features
- Email subject and body analysis
- Spam and Not Spam classification
- TF-IDF text vectorization
- Logistic Regression classifier
- Spam probability estimation
- Interactive Streamlit dashboard
- Prediction history and statistics

## Technologies
- Python
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit

## Dataset
Enron Spam Email Dataset.

Download:
https://github.com/MWiechmann/enron_spam_data/raw/master/enron_spam_data.zip

Extract `enron_spam_data.csv` into the project root folder.

## Installation

```bash
pip install -r requirements.txt
```

## Train the model

```bash
python train.py
```

## Run the application

```bash
python -m streamlit run app.py
```

## Model Evaluation
Test accuracy: 98.89% on the current train/test split.

## Author
Your Name
