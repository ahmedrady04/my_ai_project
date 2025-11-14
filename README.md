# Arabic Misinformation & Propaganda Detector 📰

End-to-end system for detecting **Arabic fake news, misleading content, and propaganda** using:

- Baseline TF-IDF + LinearSVC
- Fine-tuned AraBERT transformer (multi-class)
- Sentence-level propaganda span detection
- FastAPI backend + PostgreSQL
- Streamlit dashboard
- RSS/news ingestion + batch inference

---

## Project Structure

```bash
arabic_misinfo_detector/
├── data/
│   ├── raw/
│   ├── processed/
│   └── models/
├── logs/
├── notebooks/
├── src/
│   ├── config/
│   ├── data_ingestion/
│   ├── preprocessing/
│   ├── models/
│   ├── api/
│   ├── db/
│   ├── dashboard/
│   └── utils/
├── scripts/
├── requirements.txt
└── README.md