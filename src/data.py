import pandas as pd
from typing import Tuple

def load_reviews(path: str = "../data/imdb_reviews.csv") -> pd.DataFrame:
    """
    Carga CSV con columnas mínimas: ['review', 'sentiment', 'title' (opcional)]
    """
    df = pd.read_csv(path)
    # normalizar nombres
    df.columns = [c.strip().lower() for c in df.columns]
    # renombrar columnas comunes
    if 'review' not in df.columns:
        # intentar detectar columna texto
        for c in df.columns:
            if df[c].dtype == object:
                df = df.rename(columns={c: 'review'})
                break
    return df

def train_val_test_split_text(df: pd.DataFrame, text_col='review', target_col='sentiment',
                              test_size=0.2, val_size=0.1, random_state=42) -> Tuple:
    from sklearn.model_selection import train_test_split
    X = df[[text_col]].copy()
    y = df[target_col].copy()
    X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    val_rel = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=val_rel, stratify=y_trainval, random_state=random_state)
    return X_train.reset_index(drop=True), X_val.reset_index(drop=True), X_test.reset_index(drop=True), y_train.reset_index(drop=True), y_val.reset_index(drop=True), y_test.reset_index(drop=True)