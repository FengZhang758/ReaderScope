import re
from pathlib import Path

from loguru import logger

from offline_reading.readers.llm import LLM
from offline_reading.readers.reader import Reader
from online_writing.config.config import Config
from online_writing.reader_dim.reading.writing_story import Story


class ReadingStorySingleReader:
    model_name: str
    llm: LLM
    reader_id: int
    reader: Reader
    story: Story
    log_dir: Path

    def __init__(self, reader_id, story_title):
        # === llm ===
        self.llm = LLM()
        self.model_name = self.llm.model_name

        self.reader_id = reader_id
        self.reader = Reader(reader_id=reader_id, llm=self.llm)
        self.memory_state = None

        self.story_name = Config.story_name
        self.story = Story(story_title)

        self.log_dir = Path(
            f"{Config.output_dir}/logs/{self.story_name}_reader{reader_id}_{self.model_name}"
        )
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.reader.base_dir = self.log_dir

    def __repr__(self):
        return f"Extractor(ID:{self.reader_id})"

    async def get_one_scene_feedback(
        self, scene_index: int, scene_content: str, update: bool = False
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        self.story.set_index_unit(scene_index, scene_content)

        paragraph_num = scene_index + 1
        try:
            self.reader.reading_chapter_num = paragraph_num
            self.reader.reading_chapter_text = scene_content
            self.reader.reading_story_title = self.story.story_title

            self.reader.memory = await self.reader.memory_manager.process_chapter(
                self.reader.reader_profile, self.reader.reading_chapter_text, paragraph_num
            )

            update_status: str = "update" if update else "new generated"
            self.reader.save_record(
                str_content=f"\n\nparagraph {paragraph_num} ({update_status} version)\n"
            )

            res1 = await self.reader.emotion_immersion_insight_merged()
            entropy = await self.reader.entropy_feedback()

            emotion, immersion, insight = res1

            if update:
                max_index = max(
                    scene_index,
                    len(self.reader.emotion_cur) - 1,
                    len(self.reader.entropy_cur) - 1,
                    len(self.reader.immersion_cur) - 1,
                    len(self.reader.insight_cur) - 1,
                )
                for cur in [
                    self.reader.emotion_cur,
                    self.reader.entropy_cur,
                    self.reader.immersion_cur,
                    self.reader.insight_cur,
                ]:
                    while len(cur) <= max_index:
                        cur.append(0.0)
                self.reader.emotion_cur[scene_index] = emotion
                self.reader.entropy_cur[scene_index] = entropy
                self.reader.immersion_cur[scene_index] = immersion
                self.reader.insight_cur[scene_index] = insight
            else:
                self.reader.emotion_cur.append(emotion)
                self.reader.entropy_cur.append(entropy)
                self.reader.immersion_cur.append(immersion)
                self.reader.insight_cur.append(insight)

        except Exception:
            logger.exception(
                "Failed to compute reader dimensions: reader_id={}, paragraph={}",
                self.reader_id,
                paragraph_num,
            )
            try:
                self.reader.save_question_guesses()
            except Exception:
                logger.exception(
                    "Failed to save question guesses: reader_id={}, paragraph={}",
                    self.reader_id,
                    paragraph_num,
                )

            try:
                self.reader.memory_manager.save_memory(
                    self.reader.wk_json_file, self.reader.ep_json_file, self.reader.sm_json_file
                )
            except Exception:
                logger.exception(
                    "Failed to save memory: reader_id={}, paragraph={}",
                    self.reader_id,
                    paragraph_num,
                )

            try:
                self.reader.save_dimensions_scores()
            except Exception:
                logger.exception(
                    "Failed to save dimension scores: reader_id={}, paragraph={}",
                    self.reader_id,
                    paragraph_num,
                )

            logger.info(
                "Finished attempting state recovery after reader failure: reader_id={}, paragraph={}",
                self.reader_id,
                paragraph_num,
            )
            raise
        return (
            self.reader.emotion_cur,
            self.reader.entropy_cur,
            self.reader.immersion_cur,
            self.reader.insight_cur,
        )

    async def get_six_paragraph_feedback(
        self, six_paragraph_dict: dict[str, str], update: bool = False
    ):
        if update:
            self.reader.memory_manager.load_memory_state(self.memory_state)
        else:
            self.memory_state = self.reader.memory_manager.save_memory_state()

        for paragraph_num_str, paragraph_content in six_paragraph_dict.items():
            paragraph_id = int(re.search(r"\d+", paragraph_num_str).group()) - 1
            self.story.set_index_unit(paragraph_id, paragraph_content)

            paragraph_num_int = paragraph_id + 1

            try:
                self.reader.reading_chapter_num = paragraph_num_int
                self.reader.reading_chapter_text = paragraph_content
                self.reader.reading_story_title = self.story.story_title

                self.reader.memory = await self.reader.memory_manager.process_chapter(
                    self.reader.reader_profile, self.reader.reading_chapter_text, paragraph_num_int
                )

                update_status: str = "update" if update else "new generated"
                self.reader.save_record(
                    str_content=f"{paragraph_num_str} ({update_status} version)"
                )

                res1 = await self.reader.emotion_immersion_insight_merged()
                entropy = await self.reader.entropy_feedback()

                emotion, immersion, insight = res1

                if update:
                    max_index = max(
                        paragraph_id,
                        len(self.reader.emotion_cur) - 1,
                        len(self.reader.entropy_cur) - 1,
                        len(self.reader.immersion_cur) - 1,
                        len(self.reader.insight_cur) - 1,
                    )
                    for cur in [
                        self.reader.emotion_cur,
                        self.reader.entropy_cur,
                        self.reader.immersion_cur,
                        self.reader.insight_cur,
                    ]:
                        while len(cur) <= max_index:
                            cur.append(0.0)
                    self.reader.emotion_cur[paragraph_id] = emotion
                    self.reader.entropy_cur[paragraph_id] = entropy
                    self.reader.immersion_cur[paragraph_id] = immersion
                    self.reader.insight_cur[paragraph_id] = insight
                else:
                    self.reader.emotion_cur.append(emotion)
                    self.reader.entropy_cur.append(entropy)
                    self.reader.immersion_cur.append(immersion)
                    self.reader.insight_cur.append(insight)

            except Exception:
                logger.exception(
                    "Failed to compute reader dimensions: reader_id={}, paragraph={}",
                    self.reader_id,
                    paragraph_num_int,
                )
                try:
                    self.reader.save_question_guesses()
                except Exception:
                    logger.exception(
                        "Failed to save question guesses: reader_id={}, paragraph={}",
                        self.reader_id,
                        paragraph_num_int,
                    )

                try:
                    self.reader.memory_manager.save_memory(
                        self.reader.wk_json_file, self.reader.ep_json_file, self.reader.sm_json_file
                    )
                except Exception:
                    logger.exception(
                        "Failed to save memory: reader_id={}, paragraph={}",
                        self.reader_id,
                        paragraph_num_int,
                    )

                try:
                    self.reader.save_dimensions_scores()
                except Exception:
                    logger.exception(
                        "Failed to save dimension scores: reader_id={}, paragraph={}",
                        self.reader_id,
                        paragraph_num_int,
                    )

                logger.info(
                    "Finished attempting state recovery after reader failure: reader_id={}, paragraph={}",
                    self.reader_id,
                    paragraph_num_int,
                )
                raise

        return (
            self.reader.emotion_cur,
            self.reader.entropy_cur,
            self.reader.immersion_cur,
            self.reader.insight_cur,
        )
