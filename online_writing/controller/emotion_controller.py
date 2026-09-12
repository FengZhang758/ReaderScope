import random
import re
from typing import Literal, Tuple, Union

import numpy as np
from loguru import logger

from online_writing.controller.utils import get_total_scenes_count, plt_and_save_curves


class EmotionController:
    def __init__(self):
        self.dim = "emotion"
        self.var_max_window = self._get_var_max_window()
        self.max_try_times = 3

    def _get_var_max_window(self):
        total_scenes_count = get_total_scenes_count()
        emotion_var_max_window_rate = 0.0759551850975305
        emotion_var_max_window = total_scenes_count * emotion_var_max_window_rate
        return int(emotion_var_max_window)

    def generate_curve(self):
        n = get_total_scenes_count()
        y = np.zeros(n)

        for i in range(n):
            min_val = -1.0
            max_val = 1.0
            try_time = 0
            y[i] = random.uniform(min_val, max_val)

            while try_time < self.max_try_times:
                try_time += 1
                chk_res = self.check(y, i)
                if chk_res == "valid":
                    break
                else:
                    higher_or_lower, value = self.parse_expectation(chk_res)
                    value = float(value)
                    if higher_or_lower == "lower":
                        max_val = value
                    elif higher_or_lower == "higher":
                        min_val = value
                    y[i] = random.uniform(min_val, max_val)
                    logger.debug("Correction value required.")
        logger.debug("Generated a compliant emotion curve.")
        return y

    def generate_batch_curves(self, n=10):
        curves = []
        for i in range(n):
            curves.append(self.generate_curve())
        plt_and_save_curves(self.dim, curves)

    def check(self, curve: Union[list[float], np.ndarray], chk_index: int) -> str:
        if chk_index < self.var_max_window + 1:
            return "valid"
        else:
            chk_start_index = chk_index - (self.var_max_window + 1)
            logger.debug(
                "Checking emotion curve: curve_length={}, check_index={}",
                len(curve),
                chk_index,
            )
            return self.is_var(curve, chk_start_index, chk_index)

    def is_var(
        self, curves: Union[list[float], np.ndarray], start_index: int, chk_index: int
    ) -> str:
        logger.debug(
            "Checking emotion variation window: start_index={}, check_index={}",
            start_index,
            chk_index,
        )
        delta = []
        for i in range(start_index + 1, chk_index + 1):
            delta.append(curves[i] - curves[i - 1])

        var = False
        first_delta = delta[0]
        for i in range(1, len(delta)):
            if delta[i] * first_delta < 0:
                var = True
                break
            elif delta[i] * first_delta > 0:
                continue
            elif delta[i] * first_delta == 0 and first_delta == 0 and delta[i] != 0:
                first_delta = delta[i]

        if var:
            return "valid"
        elif first_delta >= 0:
            return f"expect lower than {curves[chk_index - 1]}"
        else:
            return f"expect higher than {curves[chk_index - 1]}"

    def parse_expectation(self, text: str) -> Tuple[Literal["lower", "higher"], str]:
        pattern = r"expect\s+(higher|lower)\s+than\s+([-+]?\d*\.?\d+)"
        match = re.search(pattern, text)
        if match:
            return match.group(1), match.group(2)
        else:
            raise ValueError(f"Could not parse expectation: {text}")

    def check_and_feedback(self, curve: Union[list[float], np.ndarray], chk_index: int) -> str:
        check_res: str = self.check(curve, chk_index)
        suggestion: str = ""
        if check_res == "valid":
            suggestion = "valid"
        elif "lower" in check_res:
            suggestion = (
                "The emotional intensity of the current scene is too high. "
                "Please revise this scene so that its emotional tone becomes lower than the previous scene. "
                "You may achieve this by using techniques such as: gradually diminishing hope, describing bleak or desolate environments, "
                "slowing down the narrative pace, emphasizing the character’s sense of helplessness, using symbolic imagery "
                "(such as rain, falling leaves, or winter), reducing dialogue and increasing silence, contrasting present hardship "
                "with happier memories, accumulating multiple difficulties, or adopting restrained and calm language. "
                "Make sure the revision still satisfies the structural requirements while lowering the emotional level."
            )

        elif "higher" in check_res:
            suggestion = (
                "The emotional intensity of the current scene is too low. "
                "Please revise this scene so that its emotional tone becomes higher than the previous scene. "
                "You may achieve this by introducing new hope, using bright or warm environmental descriptions, "
                "speeding up the narrative pace, strengthening connections between characters, showing character growth "
                "or breakthroughs, accumulating small successes, making the dialogue more lively, using positive imagery "
                "(such as sunlight, spring, or sunrise), or letting the character take proactive action."
            )

        return suggestion

    def check_and_feedback_for_six_units(
        self, curve: Union[list[float], np.ndarray], chk_index: int
    ) -> str:
        chk_low = chk_index - 5 if chk_index - 5 >= 0 else 0
        unvalid_index = chk_low
        for chk_i in range(chk_low, chk_index + 1):
            chk_res = self.check(curve, chk_i)
            if chk_res != "valid":
                unvalid_index = chk_i
                return (
                    f"Rewrite from the Paragraph {unvalid_index + 1} for the suggestion: {chk_res}"
                )
        return "valid"


if __name__ == "__main__":
    target_emotion_controller = EmotionController()
    target_emotion_controller.generate_batch_curves()
