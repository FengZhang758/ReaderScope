import json
import os
from pathlib import Path


class RawDataExtractor:
    def __init__(self, raw_data_dir: str = None, preprocessed_data_dir: str = None) -> None:
        self.raw_data_dir = raw_data_dir
        self.preprocessed_data_dir = preprocessed_data_dir
        if not self.is_existed():
            self.extract_raw_data_to_json()

    def extract_raw_data_to_json(self):
        FIELDS = ["emotion_cur", "entropy_cur", "immersion_cur", "insight_cur"]
        result = {}

        for folder in os.listdir(self.raw_data_dir):
            folder_path = os.path.join(self.raw_data_dir, folder)

            if not os.path.isdir(folder_path):
                continue
            json_path = os.path.join(folder_path, "dimensions_scores.json")
            if not os.path.isfile(json_path):
                print(f"Warning: no dimensions_scores.json in {folder}")
                continue

            with open(json_path, "r") as f:
                data = json.load(f)
            extracted = {field: data.get(field, None) for field in FIELDS}
            result[folder] = extracted

        raw_file = os.path.join(self.preprocessed_data_dir, "all_raw_scores.json")
        raw_path = Path(raw_file)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        with raw_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True)

    def is_existed(self):
        all_raw_file_path = Path(f"{self.preprocessed_data_dir}/all_raw_scores.json")
        return all_raw_file_path.exists()
