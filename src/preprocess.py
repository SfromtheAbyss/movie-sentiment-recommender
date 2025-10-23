import re
import nltk
from nltk.corpus import stopwords
# run once: nltk.download('stopwords') and nltk.download('punkt', quiet=True)
from sklearn.feature_extraction.text import TfidfVectorizer

def basic_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    text = re.sub(r"[^a-z0-9\s]", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def build_vectorizer(corpus, max_features=20000, ngram_range=(1,2)):
    tfidf = TfidfVectorizer(
        preprocessor=basic_clean,
        stop_words=stopwords.words('english'),
        max_features=max_features,
        ngram_range=ngram_range
    )
    tfidf.fit(corpus)
    return tfidf