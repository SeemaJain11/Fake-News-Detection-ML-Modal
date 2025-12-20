# Fake News Detector


## Setup
pip install -r requirements.txt


## Prepare data
Put your CSV at data/raw/news.csv with columns: text, label (fake/real)


## Train
python src/train.py --data data/raw/news.csv --out models/pipeline.joblib


## Evaluate
python src/evaluate.py --model models/pipeline.joblib --data data/raw/news.csv


## Run web app
python app/app.py