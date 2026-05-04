import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert POPE question file to LLaVA training format."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to POPE file (.json/.jsonl). Supports JSONL or JSON array.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output LLaVA training JSON file.",
    )
    parser.add_argument(
        "--answer-yes",
        type=str,
        default="Yes",
        help="Assistant answer text for positive label.",
    )
    parser.add_argument(
        "--answer-no",
        type=str,
        default="No",
        help="Assistant answer text for negative label.",
    )
    parser.add_argument(
        "--human-prefix",
        type=str,
        default="<image>\n",
        help="Prefix inserted before each POPE question.",
    )
    return parser.parse_args()


def load_pope(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    # First try JSON array.
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("JSON input must be a list.")
        return data

    # Fallback to JSONL.
    data = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        data.append(json.loads(line))
    return data


def label_to_answer(label: str, yes_text: str, no_text: str) -> str:
    normalized = str(label).strip().lower()
    if normalized == "yes":
        return yes_text
    if normalized == "no":
        return no_text
    raise ValueError(f"Unknown label: {label!r}. Expected 'yes' or 'no'.")


def convert_records(
    pope_items: List[Dict[str, Any]],
    yes_text: str,
    no_text: str,
    human_prefix: str,
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []

    for idx, item in enumerate(pope_items):
        question_id = item.get("question_id", idx)
        image = item.get("image")
        text = item.get("text")
        label = item.get("label")

        if image is None or text is None or label is None:
            raise ValueError(
                f"Missing required key in sample index={idx}. "
                f"Need image/text/label, got keys={list(item.keys())}"
            )

        output.append(
            {
                "id": f"pope_{question_id}",
                "image": image,
                "conversations": [
                    {"from": "human", "value": f"{human_prefix}{text}"},
                    {
                        "from": "gpt",
                        "value": label_to_answer(label, yes_text, no_text),
                    },
                ],
            }
        )

    return output


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.output)

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    pope_items = load_pope(in_path)
    llava_items = convert_records(
        pope_items=pope_items,
        yes_text=args.answer_yes,
        no_text=args.answer_no,
        human_prefix=args.human_prefix,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(llava_items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Converted {len(llava_items)} samples")
    print(f"Input : {in_path}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
