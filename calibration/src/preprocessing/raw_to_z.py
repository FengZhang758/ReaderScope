import json
import os
from pathlib import Path

import numpy as np
from loguru import logger


class RawToZ:
    def __init__(self, preprocessed_data_dir: str) -> None:
        self.preprocessed_data_dir = preprocessed_data_dir
        self.raw_files = self.check_two_raw_files()
        self.raw_data_to_z()

    def check_two_raw_files(self) -> list:
        preprocessed_data_path = Path(self.preprocessed_data_dir)

        try:
            raw_files = list(preprocessed_data_path.glob("all_raw_*scores.json"))
            return raw_files
        except Exception as e:
            logger.exception("Failed to locate raw score files for z-score normalization.")
            raise e

    def zscore(self, arr):
        arr = np.array(arr, dtype=float)
        mean = arr.mean()
        std = arr.std()
        if std == 0:
            return np.zeros_like(arr)
        return (arr - mean) / std

    def raw_data_to_z(self):
        for raw_file_name in self.raw_files:
            with open(os.path.join(self.preprocessed_data_dir, raw_file_name), "r") as f:
                raw_data = json.load(f)
            z_scores_dict = dict()

            for turn_name, turn_data in raw_data.items():
                z_scores_dict[turn_name] = {}
                for dim, dim_data in turn_data.items():
                    z_scored_dim_data = self.zscore(dim_data).tolist()
                    z_scores_dict[turn_name][dim] = z_scored_dim_data

            target_file_name = raw_file_name.with_name(raw_file_name.name.replace("raw", "z"))
            target_file_dir = os.path.join(self.preprocessed_data_dir, target_file_name)
            with open(target_file_dir, "w") as f:
                json.dump(z_scores_dict, f, ensure_ascii=False, indent=2, sort_keys=True)
