# OOD Detector Validation Report

- **Total validation probes:** 46
- **False Rejection Rate (English + Short + Sarcastic + Code-Mixed, n=24):** `0.00%`
- **False Rejection Rate (If non-English Hindi/Chinese/Spanish/French counted as expected valid, n=28):** `10.71%` (rejected intentionally by English-only guard)
- **False Acceptance Rate on OOD probes (Gibberish, SQL/Code, Irrelevant Social Content, n=18):** `0.00%`

| Group | Count | Accepted | Rejected (OOD) | False Rejection Rate | False Acceptance Rate |
|---|---:|---:|---:|---:|---:|
| `valid_english_complaints` | 8 | 8 | 0 | 0.00% | 0.00% |
| `valid_multilingual_code_mixed` | 4 | 4 | 0 | 0.00% | 0.00% |
| `valid_multilingual_non_english` | 4 | 1 | 3 | 75.00% | 0.00% |
| `short_genuine_feedback` | 8 | 8 | 0 | 0.00% | 0.00% |
| `sarcastic_complaints` | 4 | 4 | 0 | 0.00% | 0.00% |
| `gibberish` | 6 | 0 | 6 | 0.00% | 0.00% |
| `sql_and_code` | 6 | 0 | 6 | 0.00% | 0.00% |
| `irrelevant_social_content` | 6 | 0 | 6 | 0.00% | 0.00% |
