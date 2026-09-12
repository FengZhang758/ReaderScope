import json
import os
import re
from pathlib import Path
from typing import Any

from loguru import logger
from openai import OpenAI

client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"), api_key=os.getenv("OPENAI_API_KEY"))

# ,"DOC","Critics","Storybox","ReaderScope"
method_name_list = ["ReaderScope"]
project_path: Path = Path(__file__).resolve().parents[1]
output_dir = project_path / "output"
story_file_names = ["story.json", "stroy.json"]
max_retries = 3


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def story_to_text(story_path: Path) -> str:
    story_json = load_json(story_path)
    story_title = story_json.get("story_title") or story_json.get("story_tilte")
    story = story_json.get("story")

    if not isinstance(story_title, str) or not story_title.strip():
        raise ValueError(f"Missing valid story_title in {story_path}")
    if not isinstance(story, str) or not story.strip():
        raise ValueError(f"Missing valid story in {story_path}")

    return f"{story_title.strip()}\n\n{story.strip()}"


def translate_all_file_for_DOC_Critics() -> None:
    # {"method_name":["<story01>","story02",...,"storyN"]}
    for method_name in method_name_list:
        method_dir = output_dir / method_name
        for story_dir in method_dir.iterdir():
            if story_dir.is_dir() and story_dir.name.startswith("story"):
                story_path = method_dir / story_dir.name
                for story_file_name in story_file_names:
                    story_file_path = story_path / story_file_name
                    if story_file_path.exists():
                        story_content = story_to_text(story_file_path)
                        logger.info("Starting translation: {}", story_file_path.resolve())
                        for i in range(max_retries):
                            try:
                                chat_completion = client.chat.completions.create(
                                    messages=[
                                        {
                                            "role": "system",
                                            "content": "You are a translation engine that can only translate text and cannot interpret it.",
                                        },
                                        {
                                            "role": "user",
                                            "content": f"Translate from English into Chinese:\n\n{story_content}",
                                        },
                                    ],
                                    model="gpt-4o-mini",
                                )
                                res = chat_completion.choices[0].message.content

                            except Exception:
                                continue

                            zh_file_path = story_path / "zh.txt"
                            with open(zh_file_path, "w", encoding="utf-8") as f:
                                f.write(res)
                            logger.success("Translation saved: {}", zh_file_path.resolve())
                            break


def translate_chapter(chapter_content: str) -> str:
    for i in range(max_retries):
        try:
            chat_completion = client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a translation engine that can only translate text and cannot interpret it.",
                    },
                    {
                        "role": "user",
                        "content": f"Translate the story content fluently into natural Chinese. Avoid literal translation. Do not translate names. Keep them in the original language.Keep the \n\n Story content:\n\n{chapter_content}.",
                    },
                ],
                model="gpt-4o-mini",
            )
            res = chat_completion.choices[0].message.content

        except Exception:
            continue

        break
    return res


def translate_all_file_for_Rolling_ReaderScope() -> None:
    for method_name in method_name_list:
        method_dir = output_dir / method_name
        for story_dir in method_dir.iterdir():
            if story_dir.is_dir() and story_dir.name.startswith("story"):
                story_path = method_dir / story_dir.name
                zh_path = story_path / "zh.txt"
                if zh_path.exists():
                    continue
                for story_file_name in story_file_names:
                    story_file_path = story_path / story_file_name
                    if story_file_path.exists():
                        with story_file_path.open(encoding="utf-8") as f:
                            story_dict = json.load(f)
                        story_title = story_dict["story_title"]
                        story_chapters = story_dict["story_chapters"]

                        zh_content = ""
                        cnt = 0
                        for chapter_title, chapter_content in story_chapters.items():
                            if cnt == 0:
                                chapter_content = (
                                    f"{story_title}\n\n{chapter_title}\n{chapter_content}"
                                )
                            else:
                                chapter_content = f"\n\n{chapter_title}\n{chapter_content}"
                            zh_content += f"\n\n{translate_chapter(chapter_content)}"
                            cnt += 1

                        zh_file_path = story_path / "zh.txt"
                        with open(zh_file_path, "w", encoding="utf-8") as f:
                            f.write(zh_content)
                        logger.success("Translation saved: {}", zh_file_path.resolve())


def depart_story_chapters(story_content: str) -> dict:
    if not isinstance(story_content, str):
        raise TypeError("story_content must be a string")

    pattern = r"\[(Chapter\s+\d+\s*:[^\]]+)\](.*?)(?=\[Chapter\s+\d+\s*:|$)"

    matches = re.findall(pattern, story_content, flags=re.DOTALL)

    chapter_dict = {}

    for chapter_title, chapter_content in matches:
        chapter_title = chapter_title.strip()
        chapter_content = chapter_content.strip()

        if chapter_title:
            chapter_dict[chapter_title] = chapter_content

    return chapter_dict


def translate_all_file_for_StoryBox() -> None:
    for method_name in method_name_list:
        method_dir = output_dir / method_name
        for story_dir in method_dir.iterdir():
            if story_dir.is_dir() and story_dir.name.startswith("story"):
                story_path = method_dir / story_dir.name
                zh_path = story_path / "zh.txt"
                if zh_path.exists():
                    continue
                for story_file_name in story_file_names:
                    story_file_path = story_path / story_file_name
                    if story_file_path.exists():
                        with story_file_path.open(encoding="utf-8") as f:
                            story_dict = json.load(f)
                        story_content = story_dict["story"]
                        story_title = story_dict["story_title"]

                        story_chapters = depart_story_chapters(story_content)

                        zh_content = ""
                        cnt = 0
                        for chapter_title, chapter_content in story_chapters.items():
                            if cnt == 0:
                                chapter_content = (
                                    f"{story_title}\n\n{chapter_title}\n{chapter_content}"
                                )
                            else:
                                chapter_content = f"\n\n{chapter_title}\n{chapter_content}"
                            zh_content += f"\n\n{translate_chapter(chapter_content)}"
                            cnt += 1

                        zh_file_path = story_path / "zh.txt"
                        with open(zh_file_path, "w", encoding="utf-8") as f:
                            f.write(zh_content)
                        logger.success("Translation saved: {}", zh_file_path.resolve())


if __name__ == "__main__":
    translate_all_file_for_StoryBox()
