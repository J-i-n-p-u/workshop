import argparse
import base64
import csv
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


@dataclass
class CountResult:
    plan_id: str
    doors_count: int
    windows_count: int
    notes: str = ""
    model: str = ""


JSON_SCHEMA: dict[str, Any] = {
    "name": "window_door_counts",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "plan_id": {"type": "string"},
            "doors_count": {"type": "integer", "minimum": 0},
            "windows_count": {"type": "integer", "minimum": 0},
            "notes": {"type": "string"},
        },
        "required": ["plan_id", "doors_count", "windows_count", "notes"],
    },
    "strict": True,
}


PROMPT = """You are counting windows and doors on an architectural floor plan image.

Follow these counting conventions unless the plan's legend clearly indicates otherwise:
- Count each door opening as 1 door. Double doors count as 1 door opening.
- Include sliding doors if they are architectural doors shown on the plan.
- Count each window opening as 1 window. Multi-panel windows count as 1 window opening.

Important:
- Use the plan's legend/symbols if present.
- Do NOT count the legend examples themselves as doors/windows.
- If something is ambiguous, make your best estimate and briefly explain in notes.

Return ONLY valid JSON matching the schema.
"""


def _b64_image(path: Path) -> str:
    data = path.read_bytes()
    return base64.b64encode(data).decode("utf-8")


def _extract_json(text: str) -> dict[str, Any]:
    # Best case: model returns raw JSON
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: find the first JSON object in the text
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON object found in model output.")
    return json.loads(match.group(0))


def count_one_image(client: OpenAI, *, model: str, image_path: Path, plan_id: str) -> CountResult:
    img_b64 = _b64_image(image_path)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a careful assistant that returns only valid JSON.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    {"type": "text", "text": f"plan_id must be exactly: {plan_id}"},
                    {
                        "type": "text",
                        "text": (
                            "JSON schema (informal): {"
                            '"plan_id": string, "doors_count": int>=0, '
                            '"windows_count": int>=0, "notes": string'
                            "}. Return ONLY the JSON object."
                        ),
                    },
                ],
            },
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )

    content = resp.choices[0].message.content or ""
    payload = _extract_json(content)
    return CountResult(
        plan_id=str(payload["plan_id"]),
        doors_count=int(payload["doors_count"]),
        windows_count=int(payload["windows_count"]),
        notes=str(payload.get("notes", "")),
        model=model,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Count windows/doors from floor plan images via OpenAI vision.")
    parser.add_argument("--input_dir", default="demo_data/drawing", help="Directory containing drawing*.png files.")
    parser.add_argument("--pattern", default="drawing*.png", help="Glob pattern for input images.")
    parser.add_argument("--output_dir", default="outputs", help="Where to write outputs.")
    parser.add_argument("--model", default=None, help="OpenAI model (default: OPENAI_MODEL env or gpt-4.1-mini).")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of images processed (0 = no limit).")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY is not set. Put it in .env or your shell environment.", file=sys.stderr)
        return 2

    model = args.model or os.getenv("OPENAI_MODEL") or "gpt-4.1-mini"
    client = OpenAI(api_key=api_key)

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"ERROR: input_dir not found: {input_dir}", file=sys.stderr)
        return 2

    images = sorted(input_dir.glob(args.pattern))
    if args.limit and args.limit > 0:
        images = images[: args.limit]
    if not images:
        print(f"ERROR: no images matched {args.pattern} in {input_dir}", file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jsonl_path = output_dir / f"predictions_{ts}.jsonl"
    csv_path = output_dir / f"predictions_{ts}.csv"

    results: list[CountResult] = []
    for img_path in images:
        plan_id = img_path.stem
        try:
            res = count_one_image(client, model=model, image_path=img_path, plan_id=plan_id)
            results.append(res)
            print(f"{plan_id}: doors={res.doors_count} windows={res.windows_count}")
        except Exception as e:
            print(f"{plan_id}: ERROR: {e}", file=sys.stderr)

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["plan_id", "doors_count", "windows_count", "notes", "model"])
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))

    print(f"\nWrote {len(results)} results:")
    print(f"- {jsonl_path}")
    print(f"- {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

