import re

from loguru import logger

stories_stored_path = "offline_reading/stories"


class Story:
    def __init__(self, story_id):
        self.story_id = story_id
        self.title, self.chapters_list = self._chapters_division(story_id)

    def _chapters_division(self, story_id):
        file_path = f"{stories_stored_path}/story{story_id}.txt"
        with open(file_path) as f:
            story_content = f.read()

        title, chapters_content = story_content.split("\n", 1)

        chapter_pattern = r"(CHAPTER .*)"
        chapters = re.split(chapter_pattern, chapters_content)
        chapters_list = [
            chapter.strip()
            for chapter in chapters
            if chapter.strip() and not re.search(chapter_pattern, chapter)
        ]
        return title, chapters_list

    def get_chapter_content(self, chapter_num):
        return self.chapters_list[chapter_num - 1]

    def __len__(self):
        return len(self.chapters_list)


if __name__ == "__main__":
    reading_list = [3]  # [3,4,5,7,8,9,11,12,13,14,15,16,17,18,20,22,24,31,36,37]
    for reading_no in reading_list:
        logger.info("Loading story: story_id={}", reading_no)
        story = Story(reading_no)
        print(len(story))
