import re
import string

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem.snowball import SnowballStemmer


stop_words = set(stopwords.words('english'))
snowball = SnowballStemmer('english')


def remove_html(text):
    text = re.sub(r"<script.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    return text


def remove_reuters(text):
    text = re.sub(r"\(?\s*Reuters\s*\)?", " ", text, flags=re.IGNORECASE)
    return text


def remove_urls(text):
    text = re.sub(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+", " ", text, flags=re.IGNORECASE)
    return text


def remove_usernames(text):
    text = re.sub(r'@\w+', ' ', text)
    return text


def lowercase_text(text):
    return text.lower()


def remove_punctuation(text):
    return ''.join(
        char if char not in string.punctuation else ' '
        for char in text
    )


def clean_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()


def tokenize_text(text):
    return word_tokenize(text)


def remove_stopwords(tokens):
    return [
        word for word in tokens 
        if word not in stop_words
    ]


def stem_tokens(tokens):
    return [
        snowball.stem(word) for word in tokens
    ]


def join_tokens(tokens):
    return ' '.join(tokens)