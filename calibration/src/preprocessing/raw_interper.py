import json
import os
from pathlib import Path

import numpy as np
from loguru import logger
from scipy.interpolate import interp1d


class RawDataInterper:
    def __init__(self, preprocessed_data_dir: str = None, target_length: int = -1) -> None:
        self.preprocessed_data_dir = preprocessed_data_dir
        self.target_length = target_length
        self.all_raw_data = self.is_raw_data_valid()
        self.interp_all_data()

    def is_existed(self):
        all_raw_interped_file_path = Path(
            f"{self.preprocessed_data_dir}/all_raw_interped_scores.json"
        )
        return all_raw_interped_file_path.exists()

    def is_raw_data_valid(self) -> dict:
        try:
            all_raw_scores_file_path = os.path.join(
                self.preprocessed_data_dir, "all_raw_scores.json"
            )
            with open(all_raw_scores_file_path, "r") as f:
                all_raw_data = json.load(f)
                return all_raw_data
        except FileNotFoundError as e:
            logger.exception("Raw score file not found: {}", all_raw_scores_file_path)
            raise e
        except json.JSONDecodeError as e:
            logger.exception("Invalid JSON in raw score file: {}", all_raw_scores_file_path)
            raise e
        except Exception as e:
            logger.exception("Failed to load raw data for interpolation.")
            raise e

    def get_len_set_of_stories(self) -> set:
        len_set = set()
        for turn_name, turn_val in self.all_raw_data.items():
            emotion_data = turn_val["emotion_cur"]
            len_set.add(len(emotion_data))
        return len_set

    def resample_to_fixed_length(self, seq, target_len):
        T = len(seq)
        x_old = np.linspace(0, 1, T)
        x_new = np.linspace(0, 1, target_len)
        f = interp1d(x_old, seq, kind="linear", bounds_error=False, fill_value="extrapolate")
        return f(x_new).tolist()

    def interp_all_data(self) -> None:
        stories_len_set = self.get_len_set_of_stories()
        if self.target_length == -1:
            self.target_length = max(stories_len_set)
        for turn_name, turn_val in self.all_raw_data.items():
            for cur_name, cur_list in turn_val.items():
                cur_raw_data = cur_list
                interped_data = self.resample_to_fixed_length(cur_raw_data, self.target_length)
                self.all_raw_data[turn_name][cur_name] = interped_data

        save_file_path = os.path.join(self.preprocessed_data_dir, "all_raw_interped_scores.json")
        with open(save_file_path, "w", encoding="utf-8") as f:
            json.dump(self.all_raw_data, f, ensure_ascii=False, indent=2)

        logger.info("Interpolated all raw data to length {}.", self.target_length)
