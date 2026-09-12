import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from loguru import logger

ConstraintMode = Literal["amplitude", "combined", "delta_priority"]


@dataclass(frozen=True)
class _ConstraintCheck:
    is_valid: bool
    expected_scope: list[float]
    mode: ConstraintMode


class EntropyInsightController:
    window_size = 6
    soft_deviation_ratio = 0.10
    soft_deviation_min = 0.02
    severe_deviation_ratio = 0.35

    def __init__(self, dim):
        self.dim = dim
        self._load_curves_data()

    def _get_json_path(self):
        cur_file_path = Path(__file__)
        controller_dir = cur_file_path.parent
        self.json_file_path = controller_dir / f"target_curves/{self.dim}.json"

    def _load_curves_data(self):
        self._get_json_path()
        with open(self.json_file_path, "r") as f:
            data = json.load(f)

        self.mean_curv = np.array(data["mean_curve"])
        self.amp_high = np.array(data["amp_high"])
        self.amp_low = np.array(data["amp_low"])
        self.mean_slope = np.array(data["mean_slope"])
        self.slope_dev_low = np.array(data["dev_low"])
        self.slope_dev_high = np.array(data["dev_high"])

    def generate_curve(self):
        n = len(self.mean_curv)
        max_attempts = 3

        y = np.zeros(n)

        for i in range(n):
            try_times = 0
            value_min = 0.0
            value_max = 4.0
            while try_times < max_attempts:
                try_times += 1
                y[i] = random.uniform(value_min, value_max)
                check_result = self.check(y, i)
                if check_result[0]:
                    break
                else:
                    value_min = check_result[1][0]
                    value_max = check_result[1][1]
        logger.debug("Generated a compliant {} curve.", self.dim)
        return y

    def generate_batch_curves(self, n=10):
        from online_writing.controller.utils import plt_and_save_curves

        generated_curves = []
        for i in range(n):
            y = self.generate_curve()
            generated_curves.append(y)
        plt_and_save_curves(self.dim, generated_curves)

    @staticmethod
    def get_valid_scope(
        delta_value_scope: list[float], amplitude_scope: list[float]
    ) -> list[float] | None:
        """Return the shared scope, leaving conflict recovery to the controller."""
        slope_min, slope_max = delta_value_scope
        amp_low, amp_high = amplitude_scope
        low = max(slope_min, amp_low)
        high = min(slope_max, amp_high)
        if low <= high:
            return [low, high]
        return None

    def _resolve_expected_scope(self, curves, chk_index: int) -> tuple[list[float], ConstraintMode]:
        """Resolve constraints, explicitly preferring the delta trend on conflict."""
        amp_low = float(self.amp_low[chk_index])
        amp_high = float(self.amp_high[chk_index])
        amplitude_scope = [amp_low, amp_high]

        if chk_index == 0:
            return amplitude_scope, "amplitude"

        if (
            self.mean_slope[chk_index - 1] < 0
            and self.mean_slope[chk_index - 1] + self.slope_dev_high[chk_index - 1] > 0
        ):
            slope_max = -sys.float_info.min
        else:
            slope_max = self.mean_slope[chk_index - 1] + self.slope_dev_high[chk_index - 1]

        if (
            self.mean_slope[chk_index - 1] > 0
            and self.mean_slope[chk_index - 1] + self.slope_dev_low[chk_index - 1] < 0
        ):
            slope_min = sys.float_info.min
        else:
            slope_min = self.mean_slope[chk_index - 1] + self.slope_dev_low[chk_index - 1]

        last_point_value = float(curves[chk_index - 1])
        delta_value_scope = [
            float(last_point_value + slope_min),
            float(last_point_value + slope_max),
        ]
        combined_scope = self.get_valid_scope(delta_value_scope, amplitude_scope)
        if combined_scope is not None:
            return combined_scope, "combined"

        logger.warning(
            "{} constraints conflict at paragraph {}: delta-derived value scope {} does not "
            "overlap amplitude scope {}; applying the delta-priority policy.",
            self.dim,
            chk_index + 1,
            delta_value_scope,
            amplitude_scope,
        )
        return delta_value_scope, "delta_priority"

    def _check_constraints(self, curves, chk_index: int) -> _ConstraintCheck:
        expected_scope, mode = self._resolve_expected_scope(curves, chk_index)
        point_value = curves[chk_index]
        is_valid = expected_scope[0] <= point_value <= expected_scope[1]
        return _ConstraintCheck(is_valid, expected_scope, mode)

    def check(self, curves, chk_index) -> tuple[bool, list[float]]:
        check_result = self._check_constraints(curves, chk_index)
        if check_result.is_valid:
            expected_scope = check_result.expected_scope if chk_index == 0 else []
            return (True, expected_scope)
        return (False, check_result.expected_scope)

    def _get_delta_feedback(self, curves, chk_index: int, expected_value_scope: list[float]) -> str:
        previous_value = float(curves[chk_index - 1])
        current_delta = float(curves[chk_index] - previous_value)
        expected_delta_scope = [
            expected_value_scope[0] - previous_value,
            expected_value_scope[1] - previous_value,
        ]
        direction = "low" if curves[chk_index] < expected_value_scope[0] else "high"

        if self.dim == "entropy":
            dimension_name = "narrative entropy"
            if direction == "low":
                revision_guidance = (
                    "increase uncertainty and suspense relative to the previous scene, for example by "
                    "introducing meaningful questions, incomplete clues, or unexpected developments"
                )
            else:
                revision_guidance = (
                    "reduce uncertainty relative to the previous scene, for example by resolving open "
                    "questions or clarifying motivations and causal relationships"
                )
        else:
            dimension_name = "insight level"
            if direction == "low":
                revision_guidance = (
                    "increase reflection or understanding relative to the previous scene, for example "
                    "through emotional realization, self-reflection, or thematic exploration"
                )
            else:
                revision_guidance = (
                    "reduce reflection relative to the previous scene and focus more on concrete actions, "
                    "dialogue, or immediate plot developments"
                )

        return (
            f"The {dimension_name} delta is too {direction}. "
            f"(current delta:{current_delta},expected delta scope:"
            f"[{expected_delta_scope[0]},{expected_delta_scope[1]}]) "
            f"Please revise the scene to {revision_guidance}."
        )

    def _get_feedback(self, curves, chk_index: int, check_result: _ConstraintCheck) -> str:
        cur_value: float = curves[chk_index]
        expected_scope = check_result.expected_scope
        suggestion = ""
        if check_result.is_valid:
            suggestion = "valid"
        elif check_result.mode == "delta_priority":
            suggestion = self._get_delta_feedback(curves, chk_index, expected_scope)
        elif cur_value < expected_scope[0]:
            if self.dim == "entropy":
                suggestion = (
                    f"The narrative entropy is too low. (current avg {self.dim} value:{curves[chk_index]},expected value scope:[{expected_scope[0]},{expected_scope[1]}])"
                    "Please revise the scene to increase uncertainty "
                    "and suspense. You can achieve this by introducing some meanful questions, "
                    "presenting events with multiple possible interpretations, revealing unexpected "
                    "developments or surprising information, and adding cognitive complexity such as "
                    "incomplete clues or ambiguous motivations. These techniques encourage readers to "
                    "generate more hypotheses about what might happen next."
                )
            elif self.dim == "insight":
                suggestion = (
                    f"The insight level of the scene is too low.(current avg {self.dim} value:{curves[chk_index]},expected value scope:[{expected_scope[0]},{expected_scope[1]}]) "
                    "Please revise the scene to provide "
                    "deeper reflection or understanding. You may achieve this by portraying characters "
                    "engaging in self-reflection, revealing emotional realizations about their own lives, "
                    "highlighting meaningful parallels between the story and real-life experiences, or "
                    "exploring themes related to human nature, morality, or social relationships. "
                    "These elements can help readers gain personal or societal insights from the story."
                )
        elif cur_value > expected_scope[1]:
            if self.dim == "entropy":
                suggestion = (
                    f"The narrative entropy is too high. (current avg {self.dim} value:{curves[chk_index]},expected value scope:[{expected_scope[0]},{expected_scope[1]}])"
                    "Please revise the scene to reduce uncertainty "
                    "and clarify the story. You may do this by resolving previously raised questions, "
                    "revealing explanations behind earlier events, narrowing down possible interpretations, "
                    "and making character motivations or causal relationships clearer. These adjustments "
                    "help readers consolidate their understanding of the story."
                )
            elif self.dim == "insight":
                suggestion = (
                    f"The insight level of the scene is too high.(current avg {self.dim} value:{curves[chk_index]},expected value scope:[{expected_scope[0]},{expected_scope[1]}])"
                    " Please revise the scene to reduce "
                    "philosophical reflection and focus more on concrete narrative events. You may do "
                    "this by limiting explicit moral interpretation, reducing introspective monologues, "
                    "and emphasizing character actions, dialogue, or immediate plot developments instead. "
                    "This keeps the narrative grounded in the story world rather than abstract reflection."
                )
        return suggestion

    def check_and_feedback(self, curves, chk_index) -> str:
        check_result = self._check_constraints(curves, chk_index)
        return self._get_feedback(curves, chk_index, check_result)

    def _get_window_start(self, chk_index: int) -> int:
        return max(chk_index - self.window_size + 1, 0)

    def _get_scope_deviation(self, point_value: float, expected_scope: list[float]) -> float:
        low, high = expected_scope
        if point_value < low:
            return low - point_value
        if point_value > high:
            return point_value - high
        return 0.0

    def _get_deviation_thresholds(self, expected_scope: list[float]) -> tuple[float, float]:
        scope_width = max(expected_scope[1] - expected_scope[0], 0.0)
        soft_threshold = max(scope_width * self.soft_deviation_ratio, self.soft_deviation_min)
        severe_threshold = max(
            scope_width * self.severe_deviation_ratio, self.soft_deviation_min * 2
        )
        return soft_threshold, severe_threshold

    def check_and_feedback_for_six_units(self, curve: np.ndarray, chk_index: int) -> str:
        chk_low = self._get_window_start(chk_index)
        invalid_points: list[tuple[int, float, float, _ConstraintCheck]] = []

        for chk_i in range(chk_low, chk_index + 1):
            check_result = self._check_constraints(curve, chk_i)
            if check_result.is_valid:
                continue

            deviation = self._get_scope_deviation(curve[chk_i], check_result.expected_scope)
            soft_threshold, severe_threshold = self._get_deviation_thresholds(
                check_result.expected_scope
            )
            if deviation <= soft_threshold:
                continue
            invalid_points.append((chk_i, deviation, severe_threshold, check_result))

        for unvalid_index, deviation, severe_threshold, check_result in invalid_points:
            if deviation >= severe_threshold:
                suggestion = self._get_feedback(curve, unvalid_index, check_result)
                return f"Rewrite from the Paragraph {unvalid_index + 1} for the suggestion: {suggestion}"

        if len(invalid_points) >= 2:
            unvalid_index = invalid_points[0][0]
            check_result = invalid_points[0][3]
            suggestion = self._get_feedback(curve, unvalid_index, check_result)
            return (
                f"Rewrite from the Paragraph {unvalid_index + 1} for the suggestion: {suggestion}"
            )

        return "valid"


if __name__ == "__main__":
    target_entropy = EntropyInsightController("entropy")
    target_insight = EntropyInsightController("insight")
    target_entropy.generate_batch_curves()
    target_insight.generate_batch_curves()
