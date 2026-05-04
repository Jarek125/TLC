import json
from pathlib import Path


def normalize_pope_answer(text: str) -> str:
    first_sentence = text.split(".", 1)[0] if "." in text else text
    words = first_sentence.replace(",", "").split(" ")
    return "no" if {"No", "not", "no"} & set(words) else "yes"


def main():
    repo_root = Path(__file__).resolve().parents[2]
    compare_dir = repo_root / "playground/data/my_eval/pope_test_compare_20260427"
    question_dir = repo_root / "POPE-main/output/custom_split_20260426/coco_test"
    out_path = compare_dir / "raw_answer_differences.md"

    lines = [
        "# POPE Raw Answer Differences",
        "",
        "本文件汇总 baseline 与 TLC 在 POPE test split 中 raw answer 不同的样本。",
        "注意：这些差异没有改变 POPE 的 yes/no 归一化判定，因此最终指标一致。",
        "",
    ]

    total_diff = 0
    for split in ["random", "popular", "adversarial"]:
        baseline_path = compare_dir / f"baseline_{split}.jsonl"
        tlc_path = compare_dir / f"tlc_{split}.jsonl"
        question_path = question_dir / f"coco_test_pope_{split}.json"

        baseline_items = [
            json.loads(line)
            for line in baseline_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tlc_items = [
            json.loads(line)
            for line in tlc_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        question_items = [
            json.loads(line)
            for line in question_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        baseline_by_id = {item["question_id"]: item for item in baseline_items}
        tlc_by_id = {item["question_id"]: item for item in tlc_items}
        question_by_id = {item["question_id"]: item for item in question_items}
        common_ids = sorted(set(baseline_by_id) & set(tlc_by_id))
        diff_ids = [
            qid
            for qid in common_ids
            if baseline_by_id[qid].get("text") != tlc_by_id[qid].get("text")
        ]
        total_diff += len(diff_ids)

        lines.extend(
            [
                f"## {split}",
                "",
                f"- 样本数：{len(common_ids)}",
                f"- raw text 不同：{len(diff_ids)}",
                "",
            ]
        )

        for index, qid in enumerate(diff_ids, start=1):
            question = question_by_id.get(qid, {})
            baseline_text = baseline_by_id[qid].get("text", "")
            tlc_text = tlc_by_id[qid].get("text", "")
            baseline_norm = normalize_pope_answer(baseline_text)
            tlc_norm = normalize_pope_answer(tlc_text)

            lines.extend(
                [
                    f"### {index}. question_id={qid}",
                    "",
                    f"- image: `{question.get('image', '')}`",
                    f"- label: `{question.get('label', '')}`",
                    f"- question: {question.get('text', '')}",
                    f"- normalized: baseline=`{baseline_norm}`, TLC=`{tlc_norm}`",
                    "",
                    "**baseline**",
                    "",
                    baseline_text,
                    "",
                    "**TLC**",
                    "",
                    tlc_text,
                    "",
                ]
            )

    lines.insert(5, f"- 总差异样本数：{total_diff}")
    lines.insert(6, "")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
