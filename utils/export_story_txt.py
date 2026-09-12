"""Export the finalized paragraph prose in story.json to story.txt."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def resolve_story_json(input_path: Path) -> Path:
    """Accept either an output directory or its story.json file."""
    story_json_path = input_path / "story.json" if input_path.is_dir() else input_path
    if not story_json_path.is_file():
        raise FileNotFoundError(f"story.json not found: {story_json_path}")
    return story_json_path


def extract_final_paragraphs(story_data: dict[str, Any]) -> list[str]:
    """Recover paragraph order from the finalized chapter contents."""
    story_chapters = story_data.get("story_chapters")
    if not isinstance(story_chapters, dict) or not story_chapters:
        raise ValueError("story.json has no non-empty 'story_chapters' object")

    paragraphs: list[str] = []
    for chapter_title, chapter_content in story_chapters.items():
        if not isinstance(chapter_content, str):
            raise ValueError(f"Chapter {chapter_title!r} is not stored as text in story.json")
        paragraphs.extend(line for line in chapter_content.splitlines() if line.strip())

    if not paragraphs:
        raise ValueError("No final story paragraphs found in story.json")
    return paragraphs


def format_story_txt(paragraphs: list[str]) -> str:
    blocks = [
        f"Paragraph {index}\n{paragraph}" for index, paragraph in enumerate(paragraphs, start=1)
    ]
    return "\n\n".join(blocks) + "\n\n"


def export_story_txt(story_json_path: Path, output_path: Path | None = None) -> Path:
    with story_json_path.open("r", encoding="utf-8") as story_json_file:
        story_data = json.load(story_json_file)

    if not isinstance(story_data, dict):
        raise ValueError("The top level of story.json must be an object")

    paragraphs = extract_final_paragraphs(story_data)
    destination = output_path or story_json_path.with_name("story.txt")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(format_story_txt(paragraphs), encoding="utf-8")
    print(f"Exported {len(paragraphs)} paragraphs to {destination}")
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export finalized story_chapters from an output directory (or "
            "story.json) as numbered Paragraph blocks."
        )
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Output directory or path to story.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output path; defaults to story.txt beside story.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        story_json_path = resolve_story_json(args.input_path)
        export_story_txt(story_json_path, args.output)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
