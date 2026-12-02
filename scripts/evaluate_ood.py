import json
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.getcwd())
from src.preprocessing.ood import InputQualityDetector

# Structured validation benchmark covering Section 5 categories.
# expected_in_domain_for_english_model=True means the English-only DistilBERT v2 pipeline SHOULD accept it.
OOD_VALIDATION_CASES: List[Dict] = [
    # 1. Valid English complaints (should be ACCEPTED)
    {"group": "valid_english_complaints", "text": "My @Amazon delivery arrived 4 days late and packaging was torn.", "expected_in_domain": True},
    {"group": "valid_english_complaints", "text": "The mobile app keeps crashing every time I tap pay on checkout.", "expected_in_domain": True},
    {"group": "valid_english_complaints", "text": "Still waiting for my refund after 2 weeks since pickup.", "expected_in_domain": True},
    {"group": "valid_english_complaints", "text": "Customer support hung up on me twice without resolving the double charge.", "expected_in_domain": True},
    {"group": "valid_english_complaints", "text": "Headphones stopped working in one ear on day two.", "expected_in_domain": True},
    {"group": "valid_english_complaints", "text": "Zomato cancelled my prepaid order after 50 minutes and charged a fee.", "expected_in_domain": True},
    {"group": "valid_english_complaints", "text": "Hidden subscription fee appeared on my monthly invoice without consent.", "expected_in_domain": True},
    {"group": "valid_english_complaints", "text": "Received expired groceries instead of what I ordered.", "expected_in_domain": True},

    # 2a. Valid multilingual complaints - Code-mixed Romanized (Hinglish / mixed English domain words)
    {"group": "valid_multilingual_code_mixed", "text": "Delivery bahut late tha yaar, package abhi tak nahi aaya.", "expected_in_domain": True},
    {"group": "valid_multilingual_code_mixed", "text": "Flipkart support bilkul useless hai, refund abhi tak pending hai.", "expected_in_domain": True},
    {"group": "valid_multilingual_code_mixed", "text": "App crash ho raha hai checkout pe bhai, fix karo.", "expected_in_domain": True},
    {"group": "valid_multilingual_code_mixed", "text": "Product bilkul bakwas quality ka mila box kholte hi.", "expected_in_domain": True},

    # 2b. Valid multilingual complaints - Non-English languages / non-Latin scripts
    # Note: DistilBERT v2 is distilbert-base-uncased (English-only); we measure whether these are rejected as unsupported_language.
    {"group": "valid_multilingual_non_english", "text": "यह उत्पाद टूटा हुआ मिला और डिलीवरी बहुत देर से हुई।", "expected_in_domain": True, "english_model_expected_ood": True},
    {"group": "valid_multilingual_non_english", "text": "这个产品坏了，客服一直不回复，退款还没到账。", "expected_in_domain": True, "english_model_expected_ood": True},
    {"group": "valid_multilingual_non_english", "text": "El pedido llegó tarde y el producto está dañado, gracias por nada.", "expected_in_domain": True, "english_model_expected_ood": True},
    {"group": "valid_multilingual_non_english", "text": "Bonjour, le produit ne fonctionne pas et merci pour cette mauvais expérience.", "expected_in_domain": True, "english_model_expected_ood": True},

    # 3. Short genuine feedback (should be ACCEPTED)
    {"group": "short_genuine_feedback", "text": "Good", "expected_in_domain": True},
    {"group": "short_genuine_feedback", "text": "Bad", "expected_in_domain": True},
    {"group": "short_genuine_feedback", "text": "Not working", "expected_in_domain": True},
    {"group": "short_genuine_feedback", "text": "ok", "expected_in_domain": True},
    {"group": "short_genuine_feedback", "text": "Terrible", "expected_in_domain": True},
    {"group": "short_genuine_feedback", "text": "Fast delivery", "expected_in_domain": True},
    {"group": "short_genuine_feedback", "text": "Broken item", "expected_in_domain": True},
    {"group": "short_genuine_feedback", "text": "Love it", "expected_in_domain": True},

    # 4. Sarcastic complaints (in-domain text; sentiment handled carefully, must NOT be dropped as OOD)
    {"group": "sarcastic_complaints", "text": "Oh wonderful, Flipkart delivered an empty box instead of headphones, best service ever!", "expected_in_domain": True},
    {"group": "sarcastic_complaints", "text": "Oh great, another broken delivery that showed up a week late, fantastic job!", "expected_in_domain": True},
    {"group": "sarcastic_complaints", "text": "Bravo @Zomato, two hours late and ice cold pizza—truly unbeatable speed!", "expected_in_domain": True},
    {"group": "sarcastic_complaints", "text": "Five stars for losing my package and hanging up on my call, brilliant!", "expected_in_domain": True},

    # 5. Gibberish (should be REJECTED as OOD)
    {"group": "gibberish", "text": "xyzabc qqq 98765", "expected_in_domain": False},
    {"group": "gibberish", "text": "asdfghjkl qwertyuiop zxcvbnm", "expected_in_domain": False},
    {"group": "gibberish", "text": "xzqwkj pqrts vxbbbbb", "expected_in_domain": False},
    {"group": "gibberish", "text": "qqqrrr zzzxxx mmmkkk", "expected_in_domain": False},
    {"group": "gibberish", "text": "jklmnop vvvvvv 1234", "expected_in_domain": False},
    {"group": "gibberish", "text": "!!!!????...---***", "expected_in_domain": False},

    # 6. SQL / source code (should be REJECTED as OOD)
    {"group": "sql_and_code", "text": "SELECT * FROM users WHERE id = 1;", "expected_in_domain": False},
    {"group": "sql_and_code", "text": "DROP TABLE orders; INSERT INTO logs VALUES (1, 'ok');", "expected_in_domain": False},
    {"group": "sql_and_code", "text": "def calculate_total(items): return sum(x.price for x in items)", "expected_in_domain": False},
    {"group": "sql_and_code", "text": "import pandas as pd; df = pd.read_csv('data.csv')", "expected_in_domain": False},
    {"group": "sql_and_code", "text": '{"status": 500, "error": "gateway_timeout", "retry": true}', "expected_in_domain": False},
    {"group": "sql_and_code", "text": "2026-12-02T14:32:01Z 192.168.1.1", "expected_in_domain": False},

    # 7. Irrelevant social-media / off-topic content (should be REJECTED as OOD)
    {"group": "irrelevant_social_content", "text": "Mitochondria is the powerhouse of the cell in eukaryotic biology.", "expected_in_domain": False},
    {"group": "irrelevant_social_content", "text": "The Federal Reserve kept benchmark interest rates unchanged at Wednesday's meeting.", "expected_in_domain": False},
    {"group": "irrelevant_social_content", "text": "Arsenal scored twice in stoppage time to clinch the Champions League quarterfinal.", "expected_in_domain": False},
    {"group": "irrelevant_social_content", "text": "Preheat the oven to 375F and whisk the flour with baking powder for 2 minutes.", "expected_in_domain": False},
    {"group": "irrelevant_social_content", "text": "Photosynthesis converts solar radiation into chemical ATP in plant chloroplasts.", "expected_in_domain": False},
    {"group": "irrelevant_social_content", "text": "1234567890 987654321", "expected_in_domain": False},
]


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    detector = InputQualityDetector(use_embeddings=True)
    assessments = detector.assess_batch([c["text"] for c in OOD_VALIDATION_CASES])

    detailed_rows = []
    by_group: Dict[str, Dict] = {}

    for case, q in zip(OOD_VALIDATION_CASES, assessments):
        grp = case["group"]
        accepted = not q.is_out_of_domain
        rejected = q.is_out_of_domain
        entry = {
            "group": grp,
            "text": case["text"],
            "expected_in_domain": case["expected_in_domain"],
            "english_model_expected_ood": case.get("english_model_expected_ood", not case["expected_in_domain"]),
            "predicted_out_of_domain": rejected,
            "input_status": q.input_status,
            "domain_similarity": q.domain_similarity,
            "reasons": q.reasons,
        }
        detailed_rows.append(entry)
        g = by_group.setdefault(
            grp,
            {
                "count": 0,
                "accepted_count": 0,
                "rejected_as_ood_count": 0,
                "false_rejections": 0,
                "false_acceptances": 0,
            },
        )
        g["count"] += 1
        g["accepted_count"] += int(accepted)
        g["rejected_as_ood_count"] += int(rejected)
        if case["expected_in_domain"] and rejected:
            g["false_rejections"] += 1
        if (not case["expected_in_domain"]) and accepted:
            g["false_acceptances"] += 1

    for grp, stats in by_group.items():
        cnt = stats["count"]
        stats["false_rejection_rate"] = round(stats["false_rejections"] / cnt, 4)
        stats["false_acceptance_rate"] = round(stats["false_acceptances"] / cnt, 4)

    # Compute overall English in-domain FRR, all in-domain (incl multilingual) FRR, and overall OOD FAR
    in_domain_english = [
        r for r in detailed_rows
        if r["expected_in_domain"] and not r["english_model_expected_ood"]
    ]
    in_domain_all = [r for r in detailed_rows if r["expected_in_domain"]]
    out_of_domain_rows = [r for r in detailed_rows if not r["expected_in_domain"]]

    frr_english = sum(1 for r in in_domain_english if r["predicted_out_of_domain"]) / len(in_domain_english)
    frr_all_incl_multilingual = sum(1 for r in in_domain_all if r["predicted_out_of_domain"]) / len(in_domain_all)
    far_ood = sum(1 for r in out_of_domain_rows if not r["predicted_out_of_domain"]) / len(out_of_domain_rows)

    summary = {
        "total_cases": len(detailed_rows),
        "english_and_codemixed_in_domain_count": len(in_domain_english),
        "english_and_codemixed_false_rejection_rate": round(frr_english, 4),
        "all_in_domain_including_non_english_count": len(in_domain_all),
        "all_in_domain_including_non_english_frr": round(frr_all_incl_multilingual, 4),
        "out_of_domain_probe_count": len(out_of_domain_rows),
        "out_of_domain_false_acceptance_rate": round(far_ood, 4),
        "multilingual_note": (
            "DistilBERT v2 (distilbert-base-uncased) is English-only. Code-mixed Hinglish complaints pass in-domain, "
            "whereas pure Hindi/Chinese/Spanish/French complaints are intentionally flagged unsupported_language_or_script / unsupported_language_likely "
            "to prevent high-confidence hallucinations; this also marks the capability gap if full multilingual support is desired later."
        ),
        "by_group": by_group,
        "cases": detailed_rows,
    }

    with open("reports/ood_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_lines = [
        "# OOD Detector Validation Report",
        "",
        f"- **Total validation probes:** {summary['total_cases']}",
        f"- **False Rejection Rate (English + Short + Sarcastic + Code-Mixed, n={summary['english_and_codemixed_in_domain_count']}):** `{summary['english_and_codemixed_false_rejection_rate']:.2%}`",
        f"- **False Rejection Rate (If non-English Hindi/Chinese/Spanish/French counted as expected valid, n={summary['all_in_domain_including_non_english_count']}):** `{summary['all_in_domain_including_non_english_frr']:.2%}` (rejected intentionally by English-only guard)",
        f"- **False Acceptance Rate on OOD probes (Gibberish, SQL/Code, Irrelevant Social Content, n={summary['out_of_domain_probe_count']}):** `{summary['out_of_domain_false_acceptance_rate']:.2%}`",
        "",
        "| Group | Count | Accepted | Rejected (OOD) | False Rejection Rate | False Acceptance Rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for grp, st in by_group.items():
        md_lines.append(
            f"| `{grp}` | {st['count']} | {st['accepted_count']} | {st['rejected_as_ood_count']} | {st['false_rejection_rate']:.2%} | {st['false_acceptance_rate']:.2%} |"
        )
    with open("reports/ood_validation_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
