# 🔍 Fake News Detection System

An AI-powered web application that detects fake news using Machine Learning and Natural Language Processing.  Built with **FastAPI**, **Scikit-learn**, and **NLTK**.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 🎯 Project Overview

This project implements a **fake news detection system** that: 
- ✅ Automatically classifies news articles as **Real** or **Fake**
- ✅ Uses **TF-IDF** for feature extraction and **Logistic Regression** for classification
- ✅ Provides a **web interface** for real-time predictions
- ✅ Achieves high accuracy through advanced NLP preprocessing

**Live Demo:** [Add link if deployed]

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🤖 **AI-Powered** | Uses Machine Learning trained on thousands of articles |
| ⚡ **Real-time Analysis** | Instant predictions via FastAPI backend |
| 🎯 **High Accuracy** | Optimized preprocessing pipeline with lemmatization |
| 🌐 **Web Interface** | Beautiful, responsive UI for easy testing |
| 📊 **Confidence Scores** | Provides probability scores with predictions |
| 🔒 **Privacy-First** | No data storage, processed locally |

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | XX% |
| **Precision** | XX% |
| **Recall** | XX% |
| **F1-Score** | XX% |

*Note: Replace XX with your actual metrics after training*

---

## 🛠️ Technologies Used

**Backend:**
- Python 3.8+
- FastAPI (Web framework)
- Scikit-learn (Machine Learning)
- NLTK (Natural Language Processing)
- Pandas & NumPy (Data processing)
- Uvicorn (ASGI server)

**Frontend:**
- HTML5, CSS3, JavaScript
- Responsive design

**Model:**
- TF-IDF Vectorization (up to 50k features, 1-3 ngrams)
- Logistic Regression with SAGA solver
- Class balancing for imbalanced data

---

## 📁 Project Structure

```
fake-news-detection/
│
├── app.py                      # FastAPI application
├── run.py                      # Server launcher
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
│
├── src/
│   ├── train.py               # Model training script
│   ├── evaluate. py            # Model evaluation
│   ├── predict.py             # Prediction class
│   ├── preprocess.py          # Text preprocessing
│   └── features.py            # Feature engineering pipeline
│
├── templates/
│   └── index.html             # Web interface
│
├── models/
│   └── pipeline. joblib        # Trained model (not in repo - see below)
│
└── data/
    └── raw/
        └── news.csv           # Dataset (not in repo - see below)
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone Repository
```bash
git clone https://github.com/SeemaJain11/Fake-News-Detection-ML-Modal.git
cd Fake-News-Detection-ML-Modal
```

### Step 2: Create Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download NLTK Data
```python
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"
```

### Step 5: Get Dataset & Model

**Option A: Train Your Own Model**
1. Download a fake news dataset (e.g., [Kaggle Fake News Dataset](https://www.kaggle.com/c/fake-news/data))
2. Place it at `data/raw/news.csv`
3. Run training:
```bash
python src/train.py --data data/raw/news.csv --out models/pipeline.joblib
```

**Option B: Use Pre-trained Model**
Download from:  [Google Drive Link - Add your link]

Place `pipeline.joblib` in the `models/` folder.

---

## 💻 Usage

### 1. Train the Model
```bash
python src/train.py --data data/raw/news.csv --out models/pipeline.joblib
```

**Arguments:**
- `--data`: Path to CSV with `text` and `label` columns
- `--out`: Where to save trained model
- `--test-size`: Train/test split ratio (default: 0.2)

### 2. Evaluate Model
```bash
python src/evaluate.py --model models/pipeline.joblib --data data/raw/news.csv
```

### 3. Command-Line Prediction
```bash
# Single prediction
python src/predict.py --text "Your news article text here"

# Interactive mode
python src/predict.py
```

### 4. Run Web Application
```bash
python run.py
```

Then open:  **http://127.0.0.1:8000**

---

## 🌐 Web Interface

The web app provides:
- 📝 **Home**:  Real-time news verification
- ℹ️ **About**: Project information
- ⚙️ **How It Works**: System explanation
- 📧 **Contact**: Get in touch

### API Endpoints

**GET /** - Home page
```
http://127.0.0.1:8000/
```

**POST /predict** - Predict news authenticity
```json
{
  "text": "Your news article here"
}
```

Response:
```json
{
  "label": 1,           // 0 = Fake, 1 = Real
  "confidence": 87.5    // Confidence percentage
}
```

---

## 🧠 How It Works

### 1. **Text Preprocessing**
- Lowercase conversion
- URL/email/number replacement
- Contraction expansion (don't → do not)
- HTML tag removal
- Tokenization

### 2. **Feature Extraction**
- POS-aware lemmatization
- Stopword removal (preserving negations)
- TF-IDF vectorization (1-3 ngrams, 50k features)

### 3. **Classification**
- Logistic Regression with SAGA solver
- Class balancing for imbalanced data
- Probability calibration for confidence scores

### 4. **Prediction**
- Real-time inference via FastAPI
- Returns label (0/1) + confidence score

---

## 📈 Dataset Format

Your CSV should have these columns: 

| Column | Type | Required | Description |
|--------|------|----------|-------------|
| `text` | string | ✅ Yes | Article content |
| `label` | string/int | ✅ Yes | 'fake'/'real' or 0/1 |
| `title` | string | ❌ Optional | Article title (combined with text) |

**Example:**
```csv
text,label,title
"Breaking news: .. .",fake,"Shocking Discovery"
"According to officials.. .",real,"Government Announces"
```

---

## 🔧 Configuration

### Modify Model Hyperparameters

Edit `src/features.py`:
```python
pipe = build_pipeline(
    max_features=50_000,      # Vocabulary size
    ngram_range=(1, 3),       # Unigrams to trigrams
    class_weight='balanced',  # Handle imbalance
    random_state=42
)
```

### Adjust Preprocessing

Edit `src/preprocess.py`:
```python
preprocess_text(
    text,
    remove_stopwords=True,
    lemmatize=True,
    keep_punctuation=False
)
```

---

## 📸 Screenshots

### Web Interface
![Home Page](screenshots/homepage.png)
*Add screenshots to `screenshots/` folder*

### Prediction Results
![Results](screenshots/prediction. png)

---

## 🎓 What I Learned

This project demonstrates:
- ✅ **NLP Pipeline Development** - Text preprocessing, tokenization, lemmatization
- ✅ **Machine Learning** - Binary classification, TF-IDF, model evaluation
- ✅ **Web Development** - FastAPI backend, REST API design
- ✅ **Deployment** - Model serialization with joblib
- ✅ **Automation** - End-to-end ML pipeline from training to inference

---

## 🔮 Future Enhancements

- [ ] Add deep learning models (BERT, RoBERTa)
- [ ] Implement fact-checking API integration
- [ ] Multi-class classification (satire, propaganda, clickbait)
- [ ] Browser extension for real-time detection
- [ ] Deployment to cloud (AWS/GCP/Heroku)
- [ ] Add multilingual support
- [ ] Implement explainability (LIME/SHAP)

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Seema Jain**

- GitHub: [@SeemaJain11](https://github.com/SeemaJain11)
- LinkedIn: [Your LinkedIn Profile](https://linkedin.com/in/yourprofile)
- Portfolio: [Your Portfolio](https://yourportfolio.com)

---

## 🙏 Acknowledgments

- Dataset:  [Kaggle Fake News Dataset](https://www.kaggle.com/c/fake-news/data)
- Inspiration:  Combating misinformation in the digital age
- Tools:  Scikit-learn, NLTK, FastAPI communities

---

## 📞 Support

For questions or issues:
- 📧 Email: your.email@example.com
- 🐛 Issues: [GitHub Issues](https://github.com/SeemaJain11/Fake-News-Detection-ML-Modal/issues)

---

**⭐ If you found this project helpful, please consider giving it a star!**

---

*Developed as part of AI/ML learning journey • Educational purposes*
