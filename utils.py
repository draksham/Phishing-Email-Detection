import re
import json
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

STOPWORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

SUSPICIOUS_WORDS = set([
    'verify', 'account', 'login', 'password', 'click', 'urgent', 'update',
    'billing', 'confirm', 'bank', 'security', 'suspend', 'deactivate', 'limited'
])

URL_REGEX = re.compile(r"https?://[\w\-\./?%&=+#~:;,]*", re.IGNORECASE)
IP_REGEX = re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b")


def clean_html(text: str) -> str:
    if not isinstance(text, str):
        return ''
    soup = BeautifulSoup(text, 'lxml')
    return soup.get_text(separator=' ')


def extract_urls(text: str):
    return URL_REGEX.findall(text or '')


def extract_ips(text: str):
    return IP_REGEX.findall(text or '')


def count_suspicious_words(text: str):
    tokens = re.findall(r"\w+", text.lower())
    return sum(1 for t in tokens if t in SUSPICIOUS_WORDS)


def basic_feat_counts(text: str):
    text = text or ''
    urls = extract_urls(text)
    ips = extract_ips(text)
    num_urls = len(urls)
    num_ips = len(ips)
    num_digits = sum(c.isdigit() for c in text)
    num_chars = len(text)
    num_suspicious_words = count_suspicious_words(text)
    return {
        'num_urls': num_urls,
        'num_ips': num_ips,
        'num_digits': num_digits,
        'num_chars': num_chars,
        'num_suspicious_words': num_suspicious_words,
        'urls': urls,
        'ips': ips
    }


def preprocess_text(text: str) -> str:
    text = clean_html(text)
    tokens = nltk.word_tokenize(text.lower())
    tokens = [t for t in tokens if t.isalpha() and t not in STOPWORDS]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return ' '.join(tokens)


def extract_information(text: str):
    text_raw = text or ''
    feats = basic_feat_counts(text_raw)
    cleaned = preprocess_text(text_raw)
    return {
        'cleaned_text': cleaned,
        **feats
    }


# Helper functions used by scikit-learn pipelines. Placing them here
# ensures they're importable by other modules (train.py, app.py) and
# picklable by joblib when pipelines reference them.
def select_text(x):
    return x['cleaned']


def select_nums(x):
    return x[['num_urls', 'num_ips', 'num_digits', 'num_chars', 'num_suspicious_words']].values


def to_csr(arr):
    from scipy.sparse import csr_matrix
    return csr_matrix(arr)
