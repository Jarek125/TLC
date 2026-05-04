import json
from pathlib import Path


def main():
    base = Path("playground/data/my_eval")
    files = [
        "answers_no_tlc_default.jsonl",
        "answers_cn_128.jsonl",
        "answers_cn_strict_128.jsonl",
    ]
    out_path = base / "answers_readable.txt"

    lines = []
    for name in files:
        path = base / name
        if not path.exists():
            continue
        lines.append(f"===== {name} =====")
        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                item = json.loads(raw)
                qid = item.get("question_id", "")
                prompt = item.get("prompt", "")
                text = item.get("text", "")
                lines.append(f"Q{qid}: {prompt}")
                lines.append(f"A{qid}: {text}")
                lines.append("")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(out_path.as_posix())


if __name__ == "__main__":
    main()
