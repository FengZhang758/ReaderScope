import random
from typing import Literal

import numpy as np
from loguru import logger

from online_writing.controller.utils import get_total_scenes_count, plt_and_save_curves


class ImmersionController:
    def __init__(self):
        self.dim = "immersion"
        self.max_tries = 3
        self.down_max_window = self._get_down_max_window()

    def _get_down_max_window(self):
        total_scenes_count = get_total_scenes_count()
        immersion_down_max_window_rate = 0.08228313747039885
        immersion_down_max_window_rate = total_scenes_count * immersion_down_max_window_rate
        return int(immersion_down_max_window_rate)

    def generate_curve(self) -> np.ndarray:
        n = get_total_scenes_count()
        y = np.zeros(n)

        for i in range(n):
            min_value = 0.0
            max_value = 1.0
            try_times = 0
            y[i] = random.uniform(min_value, max_value)
            while try_times < self.max_tries:
                try_times += 1
                if self.check(y, i) == "valid":
                    break
                else:
                    min_value = y[i - 1]
                    y[i] = random.uniform(min_value, max_value)
                    logger.debug("Adjusting the curve again.")
        logger.debug("Generated a compliant immersion curve.")
        return y

    def check(
        self, curve: np.ndarray, chk_index: int
    ) -> Literal["valid", "to be adding immersion"]:
        if chk_index <= self.down_max_window:
            return "valid"
        else:
            chk_start_index = chk_index - (self.down_max_window)
            return self.is_down_valid(curve, chk_start_index, chk_index)

    def is_down_valid(
        self, curve: np.ndarray, start_index: int, chk_index: int
    ) -> Literal["valid", "to be adding immersion"]:
        delta = []
        for i in range(start_index + 1, chk_index + 1):
            delta.append(curve[i] - curve[i - 1])
        exist_positive = False
        for i in range(len(delta)):
            if delta[i] > 0:
                exist_positive = True
                break

        return "valid" if exist_positive else "to be add immersion"

    def generate_batch_curves(self, n=10) -> None:
        curves = []
        for i in range(n):
            curves.append(self.generate_curve())
        plt_and_save_curves(self.dim, curves)

    def check_and_feedback(self, curve: np.ndarray, chk_index: int) -> str:
        ## TODO
        chk_res = self.check(curve, chk_index)
        suggestion = ""
        if chk_res == "valid":
            suggestion = chk_res
        else:
            suggestion = (
                "The immersion level of the current scene is too low. "
                "Please revise the scene to increase the reader's sense of immersion. "
                "You may achieve this by applying techniques such as: adding richer sensory details "
                "(sight, sound, smell, touch, temperature), providing more concrete and specific "
                "descriptions of the environment, emphasizing the character’s inner experiences and "
                "emotions, using 'show rather than tell' by depicting actions and reactions instead "
                "of directly explaining feelings, maintaining smooth scene continuity, increasing "
                "character interactions such as dialogue and subtle reactions, slowing down important "
                "moments to highlight details, and ensuring consistency in the story world and character "
                "behavior. These techniques can help readers feel more present in the scene and deepen "
                "their engagement with the story."
            )

        return suggestion

    def check_and_feedback_for_six_units(self, curve: np.ndarray, chk_index: int) -> str:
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
    target_immersion_controller = ImmersionController()
    target_immersion_controller.generate_batch_curves()
