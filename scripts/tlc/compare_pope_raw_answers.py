import json
from pathlib import Path


def main():
    base = Path("playground/data/my_eval/pope_test_compare_20260427")
    for split in ["random", "popular", "adversarial"]:
        baseline_path = base / f"baseline_{split}.jsonl"
        tlc_path = base / f"tlc_{split}.jsonl"

        baseline_lines = baseline_path.read_text(encoding="utf-8").splitlines()
        tlc_lines = tlc_path.read_text(encoding="utf-8").splitlines()
        exact_same = sum(
            1 for baseline, tlc in zip(baseline_lines, tlc_lines) if baseline == tlc
        )

        baseline_items = [json.loads(line) for line in baseline_lines if line.strip()]
        tlc_items = [json.loads(line) for line in tlc_lines if line.strip()]
        baseline_by_id = {item["question_id"]: item for item in baseline_items}
        tlc_by_id = {item["question_id"]: item for item in tlc_items}
        common_ids = sorted(set(baseline_by_id) & set(tlc_by_id))

        same_text = [
            qid
            for qid in common_ids
            if baseline_by_id[qid].get("text") == tlc_by_id[qid].get("text")
        ]
        diff_text = [
            qid
            for qid in common_ids
            if baseline_by_id[qid].get("text") != tlc_by_id[qid].get("text")
        ]

        print(f"=== {split} ===")
        print(f"baseline lines: {len(baseline_lines)}")
        print(f"tlc lines     : {len(tlc_lines)}")
        print(f"exact same JSON lines: {exact_same}/{min(len(baseline_lines), len(tlc_lines))}")
        print(f"same raw text       : {len(same_text)}/{len(common_ids)}")
        print(f"different raw text  : {len(diff_text)}/{len(common_ids)}")
        if diff_text:
            print("examples:")
            for qid in diff_text[:5]:
                print(f"  qid={qid}")
                print(f"    baseline: {baseline_by_id[qid].get('text')}")
                print(f"    tlc     : {tlc_by_id[qid].get('text')}")
        print()


if __name__ == "__main__":
    main()
