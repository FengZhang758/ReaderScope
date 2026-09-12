import json
import os
from typing import Any

from loguru import logger

from online_writing.config.config import Config
from online_writing.manager.prompt_manager import prompt_manager


class StoryComposer:
    def __init__(self, story_dir: str, output_dir: str):
        self.story_dir = story_dir
        self.output_dir: str = output_dir

        os.makedirs(self.output_dir, exist_ok=True)

        # meta info
        self.meta_info: dict = self._get_meta_data()
        # Story personas.
        self.story_title: str = ""
        # Story type.
        self.story_type: str = ""
        # Character arcs.
        self.character_arcs: dict[str, str] = {}
        # Story background.
        self.story_background: str = ""
        # Story theme.
        self.story_theme: str = ""
        # Act outline.
        self.acts: list[dict[str, str]] = []
        # Chapter title and prose content.
        self.story: dict[str, str] = {}

    def _get_meta_data(self) -> dict:
        with open(f"{self.story_dir}/meta.json", "r") as f:
            data = json.load(f)
        return data

    def generate_story_type(self):
        prompt_inputs = [json.dumps(self.meta_info, ensure_ascii=False, indent=2)]
        response = prompt_manager.chat_and_parse(
            "generate_story_type.txt",
            prompt_inputs,
            json_response=True,
            required_keys=["story_type"],
        )
        self.story_type = response.get("story_type")

    def generate_story_theme(self):
        prompt_inputs = [json.dumps(self.meta_info, ensure_ascii=False, indent=2), self.story_type]
        response = prompt_manager.chat_and_parse(
            "generate_story_theme.txt",
            prompt_inputs,
            json_response=True,
            required_keys=["story_theme"],
        )
        self.story_theme = response.get("story_theme")

    def generate_story_background(self):
        if self.story_background:
            logger.warning("Story background already exists; generation skipped.")
            return

        prompt_inputs = [
            json.dumps(self.meta_info, ensure_ascii=False, indent=2),
            self.story_type,
            self.story_theme,
        ]
        response = prompt_manager.chat_and_parse(
            "generate_story_background.txt",
            prompt_inputs,
            json_response=True,
            required_keys=["story_background"],
        )
        self.story_background = response.get("story_background")
        logger.info(
            "Story background generation completed: present={}",
            bool(self.story_background),
        )

    def generate_story_character_arcs(self):
        if self.character_arcs:
            logger.warning("Character arcs already exist; generation skipped.")
            return

        prompt_inputs = [
            self.meta_info.get("premise"),
            self._json_for_prompt(self.meta_info.get("characters")),
            self.story_type,
            self.story_theme,
            self.story_background,
        ]
        response = prompt_manager.chat_and_parse(
            "generate_story_character_arcs.txt",
            prompt_inputs,
            json_response=True,
            required_keys=["character_arcs"],
        )
        self.character_arcs = response.get("character_arcs")
        logger.info(
            "Character-arc generation completed: count={}",
            len(self.character_arcs or {}),
        )

    def generate_story_title(self):
        if self.story_title:
            logger.warning("Story title already exists; generation skipped.")
            return

        prompt_inputs = [
            self.story_type,
            self.story_theme,
            self.story_background,
            self._json_for_prompt(self.character_arcs),
        ]
        response = prompt_manager.chat_and_parse(
            "generate_story_title.txt",
            prompt_inputs,
            json_response=True,
            required_keys=["story_title"],
        )
        self.story_title = response.get("story_title")
        logger.info("Generated story title: {}", self.story_title)

    def generate_story_acts_draft(self):
        """Generate the first draft of the act outline."""
        if self.acts:
            logger.warning("Story acts already exist; draft generation skipped.")
            return

        act_count = Config.novelist.get("act_num_per_story", 5)
        prompt_inputs = [
            self.meta_info.get("premise"),
            self.story_title,
            self.story_type,
            self.story_theme,
            self._json_for_prompt(self.character_arcs),
            self.story_background,
            act_count,
        ]
        response = prompt_manager.chat_and_parse(
            "generate_acts_draft.txt",
            prompt_inputs,
            json_response=True,
            required_keys=["acts"],
        )
        self.acts = response["acts"]

        logger.info("Generated story-act draft: act_count={}", len(self.acts or []))

    def refine_story_acts(self):
        """Refine the act outline."""
        if not self.acts:
            self.generate_story_acts_draft()

        prompt_inputs = [
            self.story_title,
            self.story_type,
            self.story_theme,
            self._json_for_prompt(self.character_arcs),
            self.story_background,
            self._json_for_prompt(self.acts),
        ]
        response = prompt_manager.chat_and_parse(
            "refine_acts.txt",
            prompt_inputs,
            json_response=True,
            required_keys=["acts"],
        )
        self.acts = response["acts"]

        logger.info("Refined story acts: act_count={}", len(self.acts or []))

    def divide_act_to_two_parts(
        self, previous_content_summaries: str, to_divide_act_index: int
    ) -> list[dict[str, str]]:
        divided_two_parts = []
        prompt_inputs = [
            self.story_title,
            self.story_type,
            self.story_theme,
            self.story_background,
            self._json_for_prompt(self.character_arcs),
            self._json_for_prompt(self.acts),
            self._json_for_prompt(self.acts[to_divide_act_index]),
            to_divide_act_index + 1,
            previous_content_summaries,
        ]
        response = prompt_manager.chat_and_parse(
            "divide_act_to_two_parts.txt",
            prompt_inputs,
            json_response=True,
            required_keys=["parts"],
        )

        divided_two_parts = response.get("parts")
        return divided_two_parts

    def generate_act_half_six_paragraph(
        self, previous_content_summaries: str, act_index: int, act_half_index: int, act_aim: dict
    ) -> dict[str, str]:
        count = 0
        while True:
            paragraph_number_scope = list(
                range(
                    act_index * 12 + act_half_index * 6 + 1, act_index * 12 + act_half_index * 6 + 7
                )
            )
            prompt_inputs = [
                self.story_title,
                self.story_type,
                self.story_theme,
                self.story_background,
                self._json_for_prompt(self.character_arcs),
                self.get_acts_outline(),
                act_index + 1,
                previous_content_summaries,
                act_aim,
                paragraph_number_scope,
            ]
            generated_six_paragraph = prompt_manager.chat_and_parse(
                "generate_act_half_six_paragraph.txt", prompt_inputs, json_response=True
            )
            count += 1
            if len(generated_six_paragraph) == 6 or count > Config.max_retries:
                return generated_six_paragraph

    def rewrite_act_half_six_paragraph(
        self,
        previous_content_summaries: str,
        act_num: int,
        act_aim: dict,
        last_act_half_content,
        rewrite_suggestion: str,
    ) -> dict[str, str]:
        prompt_inputs = [
            self.get_acts_outline(),
            act_num,
            act_aim,
            previous_content_summaries,
            last_act_half_content,
            rewrite_suggestion,
        ]
        response = prompt_manager.chat_and_parse(
            "refine_rewrite_suggestion.txt",
            prompt_inputs,
            json_response=True,
            required_keys=["refined_suggestion"],
        )
        refined_suggestion = response.get("refined_suggestion")

        prompt_inputs = [
            self.story_title,
            self.story_type,
            self.story_theme,
            self.story_background,
            self._json_for_prompt(self.character_arcs),
            self.get_acts_outline(),
            act_num,
            previous_content_summaries,
            act_aim,
            last_act_half_content,
            refined_suggestion,
        ]
        refined_six_paragraph_dict = prompt_manager.chat_and_parse(
            "rewrite_act_half_six_paragraph.txt", prompt_inputs, json_response=True
        )
        return refined_six_paragraph_dict

    @staticmethod
    def _json_for_prompt(value: Any) -> str:
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False, indent=2)

    def save_tmp(self):
        tmp_file = f"{self.output_dir}/tmp.json"
        story_data = {
            "story_title": self.story_title,
            "story_theme": self.story_theme,
            "story_type": self.story_type,
            "character_arcs": self.character_arcs,
            "story_background": self.story_background,
            "story_acts": self.acts,
        }
        with open(tmp_file, "w") as f:
            json.dump(story_data, f, indent=2)

    def load_tmp(self):
        tmp_file = f"{self.output_dir}/tmp.json"
        with open(tmp_file, "r") as f:
            story_data = json.load(f)
        self.story_title = story_data.get("story_title")
        self.story_theme = story_data.get("story_theme")
        self.story_type = story_data.get("story_type")
        self.character_arcs = story_data.get("character_arcs")
        self.story_background = story_data.get("story_background")
        self.acts = story_data.get("story_acts")
        logger.info("Finished loading tmp ...")
        print(self.acts)

    def get_acts_outline(self) -> dict[str, str]:
        act_outline = {}
        for i, act_dict in enumerate(self.acts):
            act_id = act_dict.get("act_id", f"Act {i + 1}")
            act_main_plot = act_dict.get("main_plot", "")
            act_outline[act_id] = act_main_plot
        return act_outline

    def summarize_cur_six_paragraph(self, previous_summaries: list, cur_six_paragraph_content):
        prompt_inputs = ["\n".join(previous_summaries), cur_six_paragraph_content]
        response = prompt_manager.chat_and_parse(
            "summarize_cur_six_paragraph.txt",
            prompt_inputs,
            json_response=True,
            required_keys=["current_content_summary"],
        )
        return response.get("current_content_summary")

    def get_story(self) -> str:
        story_content: str = f"{self.story_title}\n"

        for act_title, act_content in self.story.items():
            story_content += f"{act_title}\n"
            story_content += f"{act_content}\n"

        return story_content

    def save(self):
        data = {
            "story_title": self.story_title,
            "story_type": self.story_type,
            "story_background": self.story_background,
            "story_theme": self.story_theme,
            "story_acts": self.acts,
            "story_chapters": self.story,
            "story": self.get_story(),
        }

        with open(f"{self.output_dir}/story.json", "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    novelist = StoryComposer(Config.story_dir, Config.output_dir)
    novelist.generate_story_type()
    novelist.generate_story_theme()
    novelist.generate_story_background()
    novelist.generate_story_character_arcs()
    novelist.generate_story_title()
    novelist.generate_story_acts_draft()
    novelist.refine_story_acts()
    novelist.save_tmp()

    print(novelist.get_acts_outline())

    exit()
