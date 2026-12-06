"""
Dataset preparation script for AI Scam Shield.
Downloads the public UCI SMS Spam Collection and combines it with the curated
Indian digital scam & multilingual corpus using strict stratified train/val/test splits.
Uses Python standard library `csv` for portability.
"""
import csv
import io
import zipfile
import urllib.request
from collections import Counter
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"

UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def load_uci_sms_collection() -> list[dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    uci_txt = RAW_DIR / "SMSSpamCollection"
    if not uci_txt.exists():
        print(f"[dataset] Downloading UCI SMS Spam Collection from {UCI_URL} ...")
        req = urllib.request.Request(UCI_URL, headers={"User-Agent": "AI-Scam-Shield-Research/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            zip_bytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            zf.extractall(RAW_DIR)

    rows = []
    with open(uci_txt, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) != 2:
                continue
            raw_label, text = parts
            label = 1 if raw_label.strip().lower() == "spam" else 0
            rows.append(
                {
                    "text": text.strip(),
                    "label": label,
                    "category": "uci_spam" if label == 1 else "uci_ham",
                    "language": "en",
                    "source": "uci_sms",
                }
            )
    print(f"[dataset] Loaded {len(rows)} rows from UCI SMS Spam Collection.")
    return rows


def load_indian_corpus() -> list[dict]:
    csv_path = DATA_DIR / "indian_scam_corpus.csv"
    rows = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "text": str(row["text"]).strip(),
                    "label": int(row["label"]),
                    "category": str(row["category"]).strip(),
                    "language": str(row["language"]).strip(),
                    "source": "indian_curated",
                }
            )
    print(f"[dataset] Loaded {len(rows)} rows from indian_scam_corpus.csv.")
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = ["text", "label", "category", "language", "source"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r[c] for c in cols})


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    uci_rows = load_uci_sms_collection()
    ind_rows = load_indian_corpus()

    # Deduplicate exact text keeping curated Indian label if duplicated
    dedup = {}
    for row in uci_rows + ind_rows:
        dedup[row["text"]] = row
    combined = list(dedup.values())

    strat_keys = [f"{r['source']}_{r['language']}_{r['label']}" for r in combined]

    train_rows, temp_rows, _, temp_strat = train_test_split(
        combined,
        strat_keys,
        test_size=0.30,
        random_state=42,
        stratify=strat_keys,
    )
    val_rows, test_rows = train_test_split(
        temp_rows,
        test_size=0.50,
        random_state=42,
        stratify=temp_strat,
    )

    write_csv(SPLITS_DIR / "train.csv", train_rows)
    write_csv(SPLITS_DIR / "val.csv", val_rows)
    write_csv(SPLITS_DIR / "test.csv", test_rows)

    print(
        f"[dataset] Split sizes -> train: {len(train_rows)}, val: {len(val_rows)}, test: {len(test_rows)}"
    )
    print("[dataset] Test label distribution:", dict(Counter(r["label"] for r in test_rows)))
    print("[dataset] Test language distribution:", dict(Counter(r["language"] for r in test_rows)))


if __name__ == "__main__":
    main()
