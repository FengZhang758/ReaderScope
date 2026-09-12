import asyncio
import os
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from offline_reading.readers.llm import LLM
from offline_reading.readers.reader import Reader
from offline_reading.reading.story_loader import Story


class ReadingExtractor:
    model_type: str
    llm: LLM
    reader_id: int
    reader: Reader
    story_id: int
    story: Story
    log_dir: Path

    def __init__(self, model_type, reader_id, story_id):
        self.model_type = model_type
        self.llm = LLM(model_type)

        self.reader_id = reader_id
        self.reader = Reader(reader_id=reader_id, llm=self.llm)

        self.story_id = story_id
        self.story = Story(story_id=story_id)

        self.log_dir = Path(f"offline_reading/logs/Story{story_id}_reader{reader_id}_{model_type}")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.reader.base_dir = self.log_dir

    def __repr__(self):
        return f"Extractor(ID:{self.reader_id})"

    async def reading(self):
        # Reload reading memory from where it last exited abnormally, or begin from the first chapter.
        if self.reader.qg_json_file.exists() and os.stat(self.reader.qg_json_file).st_size != 0:
            logger.warning("Resuming reader after a previous failure.")
            start_chapter_num = self.reader.load_dimensions_scores_qg() + 1
            self.reader.memory_manager.load_memory(
                wk_path=self.reader.wk_json_file,
                ep_path=self.reader.ep_json_file,
                sm_path=self.reader.sm_json_file,
            )
        else:
            start_chapter_num = 1
            self.reader.begin_value_score = await self.reader.initial_value_score()

        logger.info(
            "Starting reader: reader_id={}, story_id={}, model={}, chapter={}",
            self.reader_id,
            self.story_id,
            self.model_type,
            start_chapter_num,
        )

        # read chapter by chapter from the last status.
        for chapter_num in tqdm(
            range(start_chapter_num, len(self.story.chapters_list) + 1),
            desc="reading progress",
            unit="chapter",
        ):
            try:
                self.reader.reading_chapter_num = chapter_num
                self.reader.reading_chapter_text = self.story.get_chapter_content(chapter_num)
                self.reader.reading_story_title = self.story.title

                self.reader.memory = await self.reader.memory_manager.process_chapter(
                    self.reader.reader_profile, self.reader.reading_chapter_text, chapter_num
                )

                self.reader.save_record(str_content=f"\n\nChapter {chapter_num}\n")
                tasks = [
                    self.reader.emotion_immersion_insight_merged(),
                    self.reader.entropy_feedback(),
                ]
                res1, entropy = await asyncio.gather(*tasks)
                emotion, immersion, insight = res1

                self.reader.emotion_cur.append(emotion)
                self.reader.entropy_cur.append(entropy)
                self.reader.immersion_cur.append(immersion)
                self.reader.insight_cur.append(insight)

            except Exception:
                logger.exception(
                    "Reader failed: reader_id={}, story_id={}, chapter={}",
                    self.reader_id,
                    self.story_id,
                    chapter_num,
                )
                try:
                    self.reader.save_question_guesses()
                except Exception:
                    logger.exception(
                        "Failed to save question guesses: reader_id={}, story_id={}",
                        self.reader_id,
                        self.story_id,
                    )

                try:
                    self.reader.memory_manager.save_memory(
                        self.reader.wk_json_file, self.reader.ep_json_file, self.reader.sm_json_file
                    )
                except Exception:
                    logger.exception(
                        "Failed to save memory: reader_id={}, story_id={}",
                        self.reader_id,
                        self.story_id,
                    )

                try:
                    self.reader.save_dimensions_scores()
                except Exception:
                    logger.exception(
                        "Failed to save dimension scores: reader_id={}, story_id={}",
                        self.reader_id,
                        self.story_id,
                    )

                logger.info(
                    "Finished attempting state recovery after reader failure: reader_id={}, story_id={}",
                    self.reader_id,
                    self.story_id,
                )
                raise

        self.reader.save_dimensions_scores()
        self.reader.draw_dimensions_cur(story_id=self.story_id, model_type=self.model_type)
