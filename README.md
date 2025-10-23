# 🎬 IMDb Sentiment Analysis & Movie Recommendation System

**Author:** [Sorrow Grajales](https://github.com/SfromtheAbyss)  
**Date:** October 2025  
**Technologies:** Python, Scikit-learn, NLTK, TF-IDF, Logistic Regression, Streamlit  

---

## 📌 Project Overview

This project performs a **Sentiment Analysis** on movie reviews from the **IMDb dataset**, aiming to automatically classify whether a review expresses a **positive or negative sentiment**.  

In addition, it includes a **Movie Recommendation System** that suggests similar films based on their plot descriptions using **TF-IDF vectorization** and **cosine similarity**.

The project showcases practical skills in **Natural Language Processing (NLP)**, **Machine Learning**, and **data storytelling**, forming part of my **professional Data Science portfolio**.

---

## 🧱 Project Structure

```bash
imdb-sentiment-recommender/
│
├── data/
│   └── imdb_reviews.csv               # Original dataset
│
├── notebooks/
│   └── imdb_sentiment_analysis.ipynb  # Main analysis & model training notebook
│
├── src/
│   ├── data.py                        # Data loading and cleaning utilities
│   ├── preprocess.py                  # Text preprocessing and TF-IDF vectorization
│   ├── model.py                       # Model training, evaluation, and saving
│   └── recommend.py                   # Movie recommendation engine
│
├── models/
│   └── best_model.joblib              # Trained Logistic Regression model
│
├── reports/
│   └── figures/                       # Visual outputs and plots
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📊 Model Performance

The final model is a **TF-IDF + Logistic Regression** pipeline trained on 50,000 IMDb reviews.

### ⚙️ Test Metrics

| Metric       | Value  |
|---------------|--------|
| **Accuracy**  | 0.8996 |
| **Precision** | 0.8907 |
| **Recall**    | 0.911  |
| **F1-score**  | 0.9007 |

**Confusion Matrix:**

|                | Predicted Negative | Predicted Positive |
|----------------|--------------------|--------------------|
| **Actual Neg.** | 4441 | 559 |
| **Actual Pos.** | 445  | 4555 |

---

## 🔍 Model Interpretation

- The model achieves **~90% overall accuracy**, which is excellent for a classical TF-IDF text classification setup.  
- **High recall (91%)** shows that the model effectively detects most positive reviews.  
- **F1-score (0.90)** indicates a great balance between precision and recall.  
- The model’s errors mostly occur with **ambiguous or sarcastic** reviews where the sentiment is subtle.  

**Conclusion:**  
This model is **accurate, robust, and production-ready**.  
It’s a strong baseline that can be extended with more advanced embeddings such as **BERT** or **DistilBERT** for deeper semantic understanding.

---

## 🎥 Movie Recommendation System

Based on movie plot summaries, a **TF-IDF matrix** and **cosine similarity** are used to recommend similar movies.

**Example usage:**

```python
from src.recommend import recommend_movie

recommend_movie("The Dark Knight", top_n=5)
```
Expected output:
```
Base movie: The Dark Knight
Top 5 similar recommendations:
1. Batman Begins
2. The Dark Knight Rises
3. Inception
4. Joker
5. Man of Steel
```
---

## ⚙️ Setup & Usage

### 1️⃣ Clone the repository

```
git clone git@github.com:YOUR_USERNAME/imdb-sentiment-recommender.git
cd imdb-sentiment-recommender
```

### 2️⃣ Create a virtual environment

```
python -m venv venv
source venv/bin/activate
```

### 3️⃣ Install dependencies

```
pip install -r requirements.txt
```

### 4️⃣ Run the notebook

```
jupyter notebook notebooks/imdb_sentiment_analysis.ipynb
```

---

## 🧠 Technologies & Libraries

- **Python 3.11**
- **Pandas / NumPy** – Data manipulation and analysis  
- **Scikit-learn** – Machine learning and TF-IDF vectorization  
- **NLTK / re** – Text preprocessing and stopword removal  
- **Joblib** – Model persistence (saving and loading trained models)  
- **Cosine Similarity** – Recommendation logic  
- *(Optional)* **Streamlit** – Interactive web interface  

---

## 🚀 Next Steps

1. Integrate **transformer-based embeddings** (e.g., BERT, DistilBERT) for richer semantic understanding.  
2. Deploy as a **FastAPI REST API** for real-time sentiment predictions.  
3. Create a **Streamlit dashboard** for users to input reviews and get recommendations interactively.  
4. Extend to **multilingual movie reviews** for a global dataset.

---

## 👤 Author

📌 **Sorrow Grajales**  
📍 Barcelona, Spain  
🔗 [LinkedIn](https://linkedin.com/in/sforsorrow)  
💻 [GitHub](https://github.com/SfromtheAbyss)

---

## ✨ *“Cinema reflects emotions — data helps us understand them.”*