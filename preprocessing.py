"""Text cleaning and data preparation.

The code here is the same logic as Notebook 2 (02_data_preparation.ipynb),
so the web app cleans tweets exactly like the training data was cleaned.
"""
import html
import re

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#(\w+)")
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
SPACES_PATTERN = re.compile(r"\s+")


def clean_tweet(text):
    """Clean one tweet: decode HTML, drop URLs/mentions, keep hashtag words, lowercase."""
    text = html.unescape(str(text))
    text = URL_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = HASHTAG_PATTERN.sub(r" \1 ", text)  # keep the word, drop the '#'
    text = text.lower()
    text = NON_ALNUM_PATTERN.sub(" ", text)
    return SPACES_PATTERN.sub(" ", text).strip()


def load_and_split(csv_path):
    """Notebook 2 pipeline: clean, remove conflicting/duplicate texts, 80:20 stratified split."""
    df = pd.read_csv(csv_path).drop(columns=["location"])
    df["text_clean"] = df["text"].apply(clean_tweet)

    labels_per_text = df.groupby("text_clean")["target"].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index
    df = df[~df["text_clean"].isin(conflicting)]
    df = df.drop_duplicates(subset="text_clean", keep="first").reset_index(drop=True)

    return train_test_split(
        df["text_clean"], df["target"],
        test_size=0.20, stratify=df["target"], random_state=RANDOM_STATE,
    )
