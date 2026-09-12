from loguru import logger


class Story:
    unit_content_list: list[str]
    current_unit_index: int
    target_unit_count: int

    def __init__(self, story_title: str):
        self.story_title = story_title
        self.target_unit_count = 60
        self.unit_content_list = ["" for i in range(self.target_unit_count)]
        self.current_unit_index = 0

    def add_unit_content(self, new_unit_content: str):
        try:
            if self.current_unit_index >= self.target_unit_count:
                raise IndexError(f"Target unit count:{self.target_unit_count}, and it is full now.")
            else:
                if self.current_unit_index == 0 and self.unit_content_list[0] == "":
                    self.current_unit_index = 0
                else:
                    self.current_unit_index += 1
                self.unit_content_list[self.current_unit_index] = new_unit_content
        except Exception as e:
            logger.exception(
                "Failed to add story unit: current_index={}, target_count={}",
                self.current_unit_index,
                self.target_unit_count,
            )
            raise e

    def update_unit_content(self, updated_unit_content: str):
        self.unit_content_list[self.current_unit_index] = updated_unit_content

    def get_current_unit_content(self) -> str:
        return self.unit_content_list[self.current_unit_index]

    def set_index_unit(self, unit_index: int, new_unit_content: str):
        if not (0 <= unit_index < self.target_unit_count):
            raise IndexError(
                f"Unit index {unit_index} out of range [0, {self.target_unit_count - 1}]"
            )

        while len(self.unit_content_list) <= unit_index:
            self.unit_content_list.append("")

        self.unit_content_list[unit_index] = new_unit_content
        self.current_unit_index = max(self.current_unit_index, unit_index)

    def clear_last_six_unit_content(self):
        for i in range(6):
            self.unit_content_list[self.current_unit_index] = ""
            self.current_unit_index -= 1
