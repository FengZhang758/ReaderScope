import json
import re
from datetime import datetime

from loguru import logger


def parse_json_response(text: str):

    if "```json" in text and "}\n```" not in text:
        text += '"\n}\n```'

    json_pattern_1 = r"```json(.*?)```"
    json_pattern_2 = r"```(.*?)```"

    match = re.search(json_pattern_1, text, re.DOTALL)
    match = match if match else re.search(json_pattern_2, text, re.DOTALL)

    if match:
        json_str = match.group(1).strip()
    else:
        json_str = text.strip()

    try:
        data = json.loads(json_str)
        return data

    except json.JSONDecodeError as e:
        logger.warning(
            "JSON decoding failed: position={}, message={}, response_chars={}",
            e.pos,
            e.msg,
            len(json_str),
        )
        return None


def parse_yaml_response(text: str):

    yaml_pattern_1 = r"```yaml(.*?)```"
    yaml_pattern_2 = r"```(.*?)```"

    match = re.search(yaml_pattern_1, text, re.DOTALL)
    match = match if match else re.search(yaml_pattern_2, text, re.DOTALL)

    if match:
        yaml_str = match.group(1).strip()
    else:
        yaml_str = text.strip()

    return yaml_str


def format_time_from_db(time_str: str):
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            dt = datetime.strptime(time_str, fmt)
            return dt.strftime("%Y-%m-%d %I:%M %p")
        except (ValueError, TypeError):
            continue
    return time_str
