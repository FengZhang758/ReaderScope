import re

from loguru import logger

stories_stored_path = "online_writing/reader_dim/stories"


class Story:
    def __init__(self, story_id: int):
        self.story_id = story_id
        self.title, self.chapters_list = self._chapters_division(story_id)

    def _chapters_division(self, story_id: int) -> tuple[str, list[str]]:

        file_path = f"{stories_stored_path}/story{story_id}.txt"
        with open(file_path) as f:
            story_content = f.read()

        title, chapters_content = story_content.split("\n", 1)

        chapter_pattern = r"(CHAPTER .*)"
        chapters = re.split(chapter_pattern, chapters_content)
        chapter_match = [chapter for chapter in chapters if re.search(chapter_pattern, chapter)]
        logger.debug(
            "Chapter division completed: story_id={}, chapter_count={}",
            story_id,
            len(chapter_match),
        )

        chapter_list = [
            chapter.strip()
            for chapter in chapters
            if chapter.strip() and not re.search(chapter_pattern, chapter)
        ]
        return title, chapter_list

    def get_chapter_content(self, chapter_num):
        return self.chapters_list[chapter_num - 1]

    def __len__(self):
        return len(self.chapters_list)


if __name__ == "__main__":
    story = Story(37)
    print(len(story))
    # print(story.get_chapter_content(16))
