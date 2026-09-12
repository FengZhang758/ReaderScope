from pathlib import Path

from raw_data_extractor import RawDataExtractor
from raw_interper import RawDataInterper
from raw_to_z import RawToZ


class DataPreprocessor:
    def __init__(self, raw_data_dir: str = None, preprocessed_data_dir: str = None) -> None:
        self.raw_data_dir = raw_data_dir
        self.preprocessed_data_dir = preprocessed_data_dir
        self.get_four_type_data_files()

    def get_four_type_data_files(
        self,
    ) -> None:
        # raw_data
        RawDataExtractor(self.raw_data_dir, self.preprocessed_data_dir)
        # raw_interp
        RawDataInterper(self.preprocessed_data_dir, 60)
        # z_data & z_interp_data
        RawToZ(self.preprocessed_data_dir)


if __name__ == "__main__":
    current_path = Path(__file__)
    data_dir = (current_path.parent.parent.parent) / "data"
    raw_data_dir = data_dir / "raw_data"
    preprocessed_data_dir = data_dir / "processed_data"
    DataPreprocessor(str(raw_data_dir), str(preprocessed_data_dir))
