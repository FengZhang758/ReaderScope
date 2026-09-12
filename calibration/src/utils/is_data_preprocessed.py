from pathlib import Path


def is_data_preprocessed(preprocessed_data_dir: str) -> bool:
    path = Path(preprocessed_data_dir)
    file_count = sum(1 for x in path.iterdir() if x.is_file())
    return file_count == 4


if __name__ == "__main__":
    print(
        is_data_preprocessed(
            "/home/zf/projects/ReaderScope/readers_reading_data_analysis/data/processed_data"
        )
    )
