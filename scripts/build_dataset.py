"""Make data/cukurova_ceng_faq.csv from the original Hugging Face dataset.

Source: Naholav/cukurova_university_chatbot (CC-BY-4.0)
https://huggingface.co/datasets/Naholav/cukurova_university_chatbot

The original has about 22,500 rows (Turkish + English) and many of them are the same
answer rephrased 10+ times, so I picked one English row per fact. Some facts in the
original don't agree with each other (e.g. two different staff counts), so I only kept
rows that are consistent. The question and answer text is copied as-is; I only added
the category column myself.

Usage:
  python scripts/build_dataset.py path/to/cukurova_ceng_chatbot_dataset.jsonl
"""

import csv
import json
import sys
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "cukurova_ceng_faq.csv"

# original row id -> category (my own labels)
SELECTED = {
    # undergraduate program
    2231: "Program", 2160: "Program", 2127: "Program", 2141: "Program",
    3042: "Program", 22061: "Program", 22168: "Program", 21532: "Program",
    3231: "Program", 5135: "Program", 7364: "Program",
    # internships
    2212: "Internship", 21238: "Internship", 5876: "Internship",
    # grading
    3151: "Grading", 3173: "Grading", 3192: "Grading", 3211: "Grading", 3303: "Grading",
    20074: "Grading",
    # courses
    21854: "Courses", 21935: "Courses", 22246: "Courses", 22376: "Courses",
    22356: "Courses", 21644: "Courses", 21660: "Courses", 21811: "Courses",
    21711: "Courses", 21695: "Courses", 22202: "Courses", 22218: "Courses",
    22294: "Courses",
    # graduate programs
    2299: "Graduate", 2312: "Graduate", 2350: "Graduate", 2351: "Graduate",
    2522: "Graduate", 2560: "Graduate", 6969: "Graduate", 6456: "Graduate",
    # staff
    15043: "Staff", 2752: "Staff", 13958: "Staff", 14026: "Staff",
    # labs
    2929: "Labs", 2831: "Labs", 2942: "Labs", 2851: "Labs", 2979: "Labs",
    9297: "Labs", 16030: "Labs",
    # summer school
    11696: "Summer School", 12933: "Summer School", 15006: "Summer School",
    12307: "Summer School", 13038: "Summer School",
    # contact
    16548: "Contact", 4687: "Contact", 4780: "Contact", 4657: "Contact",
}

# To test the cleaning step I add 2 exact duplicates and 2 copies of real rows with
# one field blanked out (one without an answer, one without a question).
DUPLICATE_IDS = (2212, 12933)
NO_ANSWER_ID = 2350
NO_QUESTION_ID = 2160


def main(source: str) -> None:
    rows = {}
    with open(source, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in SELECTED:
                rows[row["id"]] = row

    missing = set(SELECTED) - set(rows)
    if missing:
        sys.exit(f"These ids were not found in the source file: {sorted(missing)}")

    out = [
        {"id": i, "category": SELECTED[i], "question": rows[i]["question"], "answer": rows[i]["answer"]}
        for i in SELECTED
    ]
    by_id = {r["id"]: r for r in out}
    out += [by_id[i] for i in DUPLICATE_IDS]
    out += [
        {**by_id[NO_ANSWER_ID], "id": 90001, "answer": ""},
        {**by_id[NO_QUESTION_ID], "id": 90002, "question": ""},
    ]

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "category", "question", "answer"])
        writer.writeheader()
        writer.writerows(out)
    print(f"Wrote {len(out)} rows to {OUT_PATH}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
