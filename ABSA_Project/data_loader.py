# Loads all five data sources and puts them in one common table with these columns:
# sentence, aspect term, start, end, label and domain.
# 1. SemEval 2014 Laptop and Restaurant (gold aspects and labels)
# 2. Cross_Domain_Dataset.csv (10 domains, one aspect per sentence)
# 3. Customer_Sentiment.csv (sentence level label, aspects found automatically)
# 4. amazon_review.csv (star ratings turned into weak labels)
# 5. AllProductReviews.csv (earphone reviews from Kaggle, star ratings turned into weak labels)

import os, glob, zipfile
import pandas as pd
import config
import preprocessing as prep
import aspect_extraction as ae


# Unzips every archive and finds the dataset files by name.
def prepare_data_dir():
    os.makedirs(config.EXTRACT_DIR, exist_ok=True)
    for z in glob.glob(os.path.join(config.DATA_DIR, "**", "*.zip"), recursive=True):
        tgt = os.path.join(config.EXTRACT_DIR, os.path.splitext(os.path.basename(z))[0])
        if not os.path.isdir(tgt):
            with zipfile.ZipFile(z) as f:
                f.extractall(tgt)
    found = {}
    for key, fname in config.FILES.items():
        hits = [h for h in glob.glob(os.path.join(config.DATA_DIR, "**", fname), recursive=True) if os.path.isfile(h)]
        if hits:
            found[key] = hits[0]
    missing = [k for k in config.FILES if k not in found]
    print("Datasets found:", {k: os.path.relpath(v, config.DATA_DIR) for k, v in found.items()})
    if missing:
        print("WARNING - missing:", missing)
    return found


# Keeps only the labels negative, neutral and positive.
def _norm_label(x):
    x = str(x).strip().lower()
    return x if x in config.LABELS else None


# SemEval Laptop or Restaurant. The conflict label is dropped.
def load_semeval(paths, domain):
    keys = ("laptop_train", "laptop_trial") if domain == "laptop" else ("rest_train", "rest_trial")
    frames = []
    for k in keys:
        if k in paths:
            frames.append(pd.read_csv(paths[k]))
    raw = pd.concat(frames, ignore_index=True)
    df = pd.DataFrame({
        "sent_id": raw["id"].astype(str), "sentence": raw["Sentence"], "term": raw["Aspect Term"],
        "start": raw["from"], "end": raw["to"], "label": raw["polarity"].map(_norm_label),
        "domain": domain})
    df = df.dropna(subset=["label"])
    df = df.drop_duplicates(subset=["sentence", "term", "start"]).reset_index(drop=True)
    return df


# The same 225 sentences are repeated many times in this file, so we remove the duplicates.
def load_cross_domain(paths):
    raw = pd.read_csv(paths["cross_domain"])
    rows = []
    for r in raw.itertuples(index=False):
        text, term = str(r.Review_Text), str(r.Aspect_Term)
        s = text.lower().find(term.lower())
        if s < 0:
            continue
        rows.append((text, term, s, s + len(term), _norm_label(r.Sentiment_Label), r.Domain))
    df = pd.DataFrame(rows, columns=["sentence", "term", "start", "end", "label", "domain"])
    df = df.dropna(subset=["label"]).drop_duplicates(["sentence", "term"]).reset_index(drop=True)
    df.insert(0, "sent_id", ["cd%d" % i for i in range(len(df))])
    return df


# For raw text with no gold aspects we find the aspects automatically, one row per aspect.
def _auto_instances(sentences, labels, ids, domain):
    docs = prep.parse_sentences(list(sentences))
    rows = []
    for sid, s, d, lab in zip(ids, sentences, docs, labels):
        found = ae.extract_aspects(d) or [ae.fallback_aspect(d)]
        for (a, b, txt) in found:
            rows.append((sid, s, txt, a, b, lab, domain))
    return pd.DataFrame(rows, columns=["sent_id", "sentence", "term", "start", "end", "label", "domain"])


# 25,000 rows but only 15 different sentences, so duplicates are removed.
def load_customer_sentiment(paths):
    raw = pd.read_csv(paths["customer"])
    raw["label"] = raw["sentiment"].map(_norm_label)
    raw = raw.dropna(subset=["label"]).drop_duplicates("review_text").reset_index(drop=True)
    return _auto_instances(raw["review_text"], raw["label"], ["cs%d" % i for i in raw.index], "customer")


# Star ratings become weak labels: 1 to 2 stars negative, 3 neutral, 4 to 5 positive.
# Only short reviews are used, and this data is only for testing transfer.
def _weak_star_instances(raw, text_col, star_col, domain, prefix, max_words=40, max_reviews=2500):
    raw = raw.dropna(subset=[text_col, star_col]).copy()
    raw[text_col] = raw[text_col].astype(str)
    raw[star_col] = pd.to_numeric(raw[star_col], errors="coerce")
    raw = raw.dropna(subset=[star_col])
    raw = raw[raw[text_col].str.split().str.len().between(3, max_words)]
    raw["label"] = raw[star_col].map(lambda r: "negative" if r <= 2 else ("neutral" if r == 3 else "positive"))
    # Keep every non positive review and only a sample of positive ones, so the classes are less lopsided.
    pos = raw[raw.label == "positive"].sample(min(1200, (raw.label == "positive").sum()), random_state=config.SEED)
    raw = pd.concat([raw[raw.label != "positive"], pos]).sample(frac=1, random_state=config.SEED)
    raw = raw.head(max_reviews).reset_index(drop=True)
    return _auto_instances(raw[text_col], raw["label"], ["%s%d" % (prefix, i) for i in raw.index], domain)


def load_amazon(paths):
    raw = pd.read_csv(paths["amazon"])
    return _weak_star_instances(raw, "reviewText", "overall", "amazon", "am")


# AllProductReviews.csv (Kaggle earphones reviews): ReviewTitle, ReviewBody, ReviewStar, Product.
def load_earphones(paths):
    raw = pd.read_csv(paths["earphones"])
    raw.columns = [c.strip() for c in raw.columns]
    return _weak_star_instances(raw, "ReviewBody", "ReviewStar", "earphones", "ep")


# Summary table of all datasets.
def dataset_statistics(dfs):
    rows = []
    for name, df in dfs.items():
        vc = df["label"].value_counts()
        rows.append({"Dataset": name, "Sentences": df["sentence"].nunique(), "Instances": len(df),
                     "Positive": int(vc.get("positive", 0)), "Neutral": int(vc.get("neutral", 0)),
                     "Negative": int(vc.get("negative", 0)),
                     "Avg words": round(df["sentence"].drop_duplicates().str.split().str.len().mean(), 1)})
    return pd.DataFrame(rows)
