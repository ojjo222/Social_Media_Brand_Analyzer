# Model Evaluation Run: `legacy_v2_vs_tfidf_sample500`

- **Test dataset:** `data/benchmark/distilbert_v2/test.csv` (`500` samples)
- **Calibration dataset:** `None (uncalibrated)`

| Model | Accuracy | Macro F1 | Weighted F1 | ECE | Brier |
|---|---:|---:|---:|---:|---:|
| `DistilBertSentimentAnalyzer:v2` | 0.8560 | 0.8557 | 0.8559 | 0.0434 | 0.2116 |
| `SentimentAnalyzer:tfidf_demo_only` | 0.3840 | 0.3591 | 0.3614 | 0.0934 | 0.6642 |

- **Sarcasm/Adversarial Accuracy (n=35):** DistilBERT `0.5143` vs TF-IDF `0.5143`
- **Clustering (`embedding_kmeans` on 162 negative samples):** uncertain=80.86%, purity=N/A (no human category labels)
