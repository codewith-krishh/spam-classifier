# SMS Spam Classifier

A machine learning pipeline that classifies SMS messages as spam or ham using TF-IDF + Multinomial Naive Bayes.

## What it does
- Detects spam messages with ~97% accuracy
- Shows confidence score alongside prediction
- Interactive Streamlit UI for real-time testing

## Tech stack
- scikit-learn (TfidfVectorizer + MultinomialNB)
- Streamlit
- pandas, SMS Spam Collection dataset (UCI)

## How to run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Results
| Metric | Score |
|--------|-------|
| Accuracy | ~97% |
| Precision (spam) | ~99 % |
| Recall (spam) | ~90% |

## What I learned
TF-IDF converts text into numerical vectors by scoring how important a word is 
to a document relative to the whole corpus — rare but frequent-in-spam words 
like "FREE" or "WIN" get high scores. Naive Bayes then classifies based on 
word probability distributions.