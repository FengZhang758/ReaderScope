from pathlib import Path

config_file_path = Path(__file__).resolve()
project_dir = config_file_path.parents[2]


class Config:
    # reading config
    story_name = "story03"
    reader_id_list = [
            3
            # 2, 4, 9, 16, 17, \
            # 22, 26, 48, 50, 54, \
            # 55, 56, 57, 65, 70,\
            # 72, 77, 86, 91, 92   // 20 readers
        ]
    update_scene_max_times = 0
    novelist = {
        "window_of_day": 2,
        "act_num_per_story": 5,
        "sequence_num_per_act": 4,
        "scene_num_per_sequence": 3,
        "update_paragraph_max_try_times": 1,  # the max times to update six paragraphs
    }

    # file/dir config
    prompt_folder: str = f"{project_dir}/online_writing/prompts"
    story_dir = f"{project_dir}/data/{story_name}"
    output_dir = f"{project_dir}/output/{story_name}"
    database_url = f"sqlite:///{output_dir}/db.sqlite"

    # model setting
    llm_model_name = "gpt-4o-mini"
    embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model_device = "cpu"
    temperature = 0
    max_retries = 5
    timeout = 60
    max_tokens = 8000
    max_context_length = int(128000 * 0.8)
    faiss_manager = {"dimension": 768}
    reader_llm = {"temperature": 0.1, "top_p": 0.9, "time_out": 600}