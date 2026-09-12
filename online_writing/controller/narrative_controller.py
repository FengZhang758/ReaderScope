from typing import Dict

import numpy as np

from online_writing.controller.emotion_controller import EmotionController
from online_writing.controller.entropy_insight_controller import EntropyInsightController
from online_writing.controller.immersion_controller import ImmersionController


class NarrativeController:
    def __init__(self):
        self.targe_plot_num = 60
        self.target_emotion = EmotionController()
        self.target_entropy = EntropyInsightController("entropy")
        self.target_immersion = ImmersionController()
        self.target_insight = EntropyInsightController("insight")

    def feedback_for_one_scene(
        self, dimension_curs: Dict[str, np.ndarray], cur_scene_index: int
    ) -> str:
        emotion_suggestion = self.target_emotion.check_and_feedback(
            dimension_curs["emotion_avg_cur"], cur_scene_index
        )
        entropy_suggestion = self.target_entropy.check_and_feedback(
            dimension_curs["entropy_avg_cur"], cur_scene_index
        )
        immersion_suggestion = self.target_immersion.check_and_feedback(
            dimension_curs["immersion_avg_cur"], cur_scene_index
        )
        insight_suggestion = self.target_insight.check_and_feedback(
            dimension_curs["insight_avg_cur"], cur_scene_index
        )

        modified: bool = (
            emotion_suggestion == "valid"
            and entropy_suggestion == "valid"
            and immersion_suggestion == "valid"
            and insight_suggestion == "valid"
        )
        if modified:
            return "valid"
        else:
            all_suggestion = ""
            for suggestion in [
                emotion_suggestion,
                entropy_suggestion,
                immersion_suggestion,
                insight_suggestion,
            ]:
                if suggestion != "valid":
                    all_suggestion += suggestion
            return all_suggestion

    def feedback_for_six_unit(
        self, dimension_curs: Dict[str, np.ndarray], cur_unit_index: int
    ) -> str:
        emotion_suggestion = self.target_emotion.check_and_feedback_for_six_units(
            dimension_curs["emotion_avg_cur"], cur_unit_index
        )
        entropy_suggestion = self.target_entropy.check_and_feedback_for_six_units(
            dimension_curs["entropy_avg_cur"], cur_unit_index
        )
        immersion_suggestion = self.target_immersion.check_and_feedback_for_six_units(
            dimension_curs["immersion_avg_cur"], cur_unit_index
        )
        insight_suggestion = self.target_insight.check_and_feedback_for_six_units(
            dimension_curs["insight_avg_cur"], cur_unit_index
        )

        modified: bool = (
            emotion_suggestion == "valid"
            and entropy_suggestion == "valid"
            and immersion_suggestion == "valid"
            and insight_suggestion == "valid"
        )
        if modified:
            return "valid"
        else:
            all_suggestion = ""
            for suggestion in [
                emotion_suggestion,
                entropy_suggestion,
                immersion_suggestion,
                insight_suggestion,
            ]:
                if suggestion != "valid":
                    all_suggestion += suggestion
            return all_suggestion
