import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from online_writing.agent.story_composer import StoryComposer
from online_writing.config.config import Config

if TYPE_CHECKING:
    from online_writing.reader_dim.reading.reading_story_single_reader import (
        ReadingStorySingleReader,
    )


class ReaderResponseControllerWriter:
    readers_reading_list: list["ReadingStorySingleReader"]

    def __init__(self):
        self.story_composer = StoryComposer(Config.story_dir, Config.output_dir)
        # Comment out this block if the outline has already been generated.
        self.story_composer.generate_story_type()
        self.story_composer.generate_story_theme()
        self.story_composer.generate_story_background()
        self.story_composer.generate_story_character_arcs()
        self.story_composer.generate_story_title()
        self.story_composer.generate_story_acts_draft()
        self.story_composer.refine_story_acts()
        self.story_composer.save_tmp()

        self.story_composer.load_tmp()

        self.readers_reading_list = []
        self.readers_emotion_avg_cur: np.ndarray = np.array([])
        self.readers_entropy_avg_cur: np.ndarray = np.array([])
        self.readers_immersion_avg_cur: np.ndarray = np.array([])
        self.readers_insight_avg_cur: np.ndarray = np.array([])

        self.reader_enabled = bool(Config.reader_id_list)
        self.max_update_times = Config.novelist.get(
            "update_paragraph_max_try_times",
            1,
        )
        self.controller_enabled = self.reader_enabled and self.max_update_times > 0
        self.incremental_story_txt_enabled = not self.reader_enabled and self.max_update_times == 0
        self.story_txt_path = Path(Config.output_dir) / "story.txt"
        if self.controller_enabled:
            from online_writing.controller.narrative_controller import NarrativeController

            self.narrative_controller = NarrativeController()
        else:
            self.narrative_controller = None

    async def _initialize_readers(self, story_title: str):
        from online_writing.reader_dim.reading.reading_story_single_reader import (
            ReadingStorySingleReader,
        )

        reader_id_list = Config.reader_id_list
        for reader_id in reader_id_list:
            reading_story_single_reader_instance = ReadingStorySingleReader(reader_id, story_title)
            await reading_story_single_reader_instance.reader._load_premitive_state()
            self.readers_reading_list.append(reading_story_single_reader_instance)

    async def generate_reader_response_controlled_story(self):
        if self.incremental_story_txt_enabled:
            # A batch run may reuse an existing output directory. Start this run
            # with a clean file, then append each finalized group of paragraphs.
            self.story_txt_path.write_text("", encoding="utf-8")
            logger.info("Initialized incremental story text: {}", self.story_txt_path)

        if self.reader_enabled:
            await self._initialize_readers(self.story_composer.story_title)
        else:
            logger.info(
                "Reader feedback and narrative controller are disabled; "
                "generating the story directly."
            )

        previous_content_summaries = []
        for i, act in enumerate(self.story_composer.acts):
            act_two_parts = self.story_composer.divide_act_to_two_parts(
                "\n".join(previous_content_summaries), i
            )
            final_two_six_paragraphs_list = []
            for j, act_half_aim in enumerate(act_two_parts):
                six_paragraph = self.story_composer.generate_act_half_six_paragraph(
                    "\n".join(previous_content_summaries), i, j, act_half_aim
                )

                if self.reader_enabled:
                    await self.readers_reading_six_unit(
                        six_paragraph,
                        update=False,
                    )

                if self.controller_enabled:
                    last_unit_index = self.get_last_paragraph_index_from_act_and_half_index(i, j)
                    for _ in range(self.max_update_times):
                        controller_feedback_suggestion = self.controller_check_for_six_unit(
                            last_unit_index
                        )
                        if controller_feedback_suggestion == "valid":
                            break

                        six_paragraph = self.story_composer.rewrite_act_half_six_paragraph(
                            "\n".join(previous_content_summaries),
                            i + 1,
                            act_half_aim,
                            six_paragraph,
                            controller_feedback_suggestion,
                        )
                        await self.readers_reading_six_unit(
                            six_paragraph,
                            update=True,
                        )

                first_paragraph_number = i * 12 + j * 6 + 1
                self.log_final_paragraphs(
                    six_paragraph,
                    first_paragraph_number,
                )

                if self.incremental_story_txt_enabled:
                    self.append_final_paragraphs_to_story_txt(
                        six_paragraph,
                        first_paragraph_number,
                    )

                final_two_six_paragraphs_list.append(six_paragraph)
                previous_content_summaries.append(
                    self.story_composer.summarize_cur_six_paragraph(
                        previous_content_summaries, self.get_six_paragraph_content(six_paragraph)
                    )
                )

            chapter_title = act.get("act_title", f"Chapter {i + 1}")
            act_content = ""
            for six_paragraph_dict in final_two_six_paragraphs_list:
                act_content += self.get_six_paragraph_content(six_paragraph_dict)

            self.story_composer.story[chapter_title] = act_content
            logger.info(
                "Generated chapter: index={}, title={!r}, content_chars={}",
                i + 1,
                chapter_title,
                len(act_content),
            )

        if self.reader_enabled:
            self.save_all_readers_curv()
        self.story_composer.save()

    async def readers_reading_six_unit(self, six_paragraph: dict[str, str], update: bool):
        if not self.readers_reading_list:
            return

        tasks = [
            asyncio.create_task(sr.get_six_paragraph_feedback(six_paragraph, update))
            for sr in self.readers_reading_list
        ]

        done, pending = await asyncio.wait(tasks, return_when=asyncio.ALL_COMPLETED)
        errors = []
        results = []
        for task in done:
            if task.exception():
                errors.append(task.exception())
            else:
                results.append(task.result())

        if errors:
            logger.opt(exception=(type(errors[0]), errors[0], errors[0].__traceback__)).error(
                "Reader tasks failed: count={}", len(errors)
            )
            raise Exception("Something wrong and cann't go on with reading dimension")

        all_emotion_curs: list[list[float]] = []
        all_entropy_curs: list[list[float]] = []
        all_immersion_curs: list[list[float]] = []
        all_insight_curs: list[list[float]] = []

        for single_reader_reading in self.readers_reading_list:
            all_emotion_curs.append(single_reader_reading.reader.emotion_cur)
            all_entropy_curs.append(single_reader_reading.reader.entropy_cur)
            all_immersion_curs.append(single_reader_reading.reader.immersion_cur)
            all_insight_curs.append(single_reader_reading.reader.insight_cur)

        self.readers_emotion_avg_cur = np.mean(np.array(all_emotion_curs), axis=0)
        self.readers_entropy_avg_cur = np.mean(np.array(all_entropy_curs), axis=0)
        self.readers_immersion_avg_cur = np.mean(np.array(all_immersion_curs), axis=0)
        self.readers_insight_avg_cur = np.mean(np.array(all_insight_curs), axis=0)

    def controller_check_for_six_unit(self, cur_unit_index: int) -> str:
        if self.narrative_controller is None:
            return "valid"

        logger.debug("Checking narrative controller constraints.")
        four_dimension_curs = {
            "emotion_avg_cur": self.readers_emotion_avg_cur,
            "entropy_avg_cur": self.readers_entropy_avg_cur,
            "immersion_avg_cur": self.readers_immersion_avg_cur,
            "insight_avg_cur": self.readers_insight_avg_cur,
        }
        return self.narrative_controller.feedback_for_six_unit(four_dimension_curs, cur_unit_index)

    def save_all_readers_curv(self):
        logger.info("Saving all reader-dimension curves.")
        for reading_reader in self.readers_reading_list:
            reading_reader.reader.save_dimensions_scores()
            reading_reader.reader.draw_dimensions_cur(
                story_id=reading_reader.story_name, model_type=reading_reader.model_name
            )

    def get_six_paragraph_content(self, six_paragraph: dict[str, str]):
        half_act_content = ""
        for paragraph_num, paragraph_content in six_paragraph.items():
            half_act_content += f"{paragraph_content}\n"

        return half_act_content

    def log_final_paragraphs(
        self,
        six_paragraph: dict[str, str],
        first_paragraph_number: int,
    ) -> None:
        """Log one finalized half-act without writing an intermediate file."""
        paragraph_blocks = [
            f"Paragraph {first_paragraph_number + offset}\n{paragraph_content}"
            for offset, paragraph_content in enumerate(six_paragraph.values())
        ]
        last_paragraph_number = first_paragraph_number + len(six_paragraph) - 1
        logger.info(
            "Finalized story paragraphs {}-{}:\n{}",
            first_paragraph_number,
            last_paragraph_number,
            "\n\n".join(paragraph_blocks),
        )

    def append_final_paragraphs_to_story_txt(
        self,
        six_paragraph: dict[str, str],
        first_paragraph_number: int,
    ) -> None:
        """Append one finalized half-act using the same order as story.json."""
        with self.story_txt_path.open("a", encoding="utf-8") as story_txt:
            for offset, paragraph_content in enumerate(six_paragraph.values()):
                paragraph_number = first_paragraph_number + offset
                story_txt.write(f"Paragraph {paragraph_number}\n{paragraph_content}\n\n")

        last_paragraph_number = first_paragraph_number + len(six_paragraph) - 1
        logger.info(
            "Appended finalized story text: paragraphs={}-{}",
            first_paragraph_number,
            last_paragraph_number,
        )

    def get_last_paragraph_index_from_act_and_half_index(
        self, act_index: int, act_half_index: int
    ) -> int:
        return act_index * 12 + (act_half_index + 1) * 6 - 1


async def main():
    audience_response_controller_writer = ReaderResponseControllerWriter()
    await audience_response_controller_writer.generate_reader_response_controlled_story()


if __name__ == "__main__":
    logger.info("Starting story generation: story={}", Config.story_name)
    output_log_dir = Path(Config.output_dir)
    output_log_dir.mkdir(parents=True, exist_ok=True)
    logger.add(
        output_log_dir / "writing.log",
        level="INFO",
        encoding="utf-8",
        enqueue=True,
        rotation="20 MB",
        retention="14 days",
        compression="gz",
        backtrace=False,
        diagnose=False,
    )
    print(f"Current log directory: {output_log_dir}")
    asyncio.run(main())
