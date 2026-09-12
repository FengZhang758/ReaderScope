import json


# Load z_data here as the cluster of z is more meaningful.
def load_z_data():
    with open("data/processed_data/all_z_scores.json", "r") as f:
        story_reader_data = json.load(f)
    return story_reader_data


def get_var_list(cur: list) -> list:
    list_len = len(cur)
    var_list = []
    for i in range(list_len - 1):
        var_list.append(cur[i + 1] - cur[i])
    return var_list


def get_max_var_win(var_list: list) -> int:
    index_start = 0
    index_end = 0
    win_max = 0
    len_var_list = len(var_list)
    for index_end in range(len_var_list):
        if var_list[index_end] * var_list[index_start] >= 0:
            continue
        else:
            window = index_end - index_start
            if window > win_max:
                win_max = window
            index_start = index_end
    return win_max


def get_max_var_minus(var_list: list) -> int:
    minus_start = -1
    max_win = 0
    for i in range(len(var_list)):
        var = var_list[i]
        if var < 0:
            if minus_start == -1:
                minus_start = i
        if var > 0:
            if minus_start != -1:
                win = i - minus_start
                if win > max_win:
                    max_win = win
                minus_start = -1

    return max_win


def get_emotion_not_var_max_window():
    story_reader_data = load_z_data()

    max_emotion_var_win_rate = 0
    avg_max_win_num = 0
    avg_max_win_rate = 0
    max_win_sum = 0
    max_win_rate_sum = 0
    total_num = len(story_reader_data)
    for turn_name, turn_val in story_reader_data.items():
        emotion_raw_data = turn_val["emotion_cur"]
        emotion_var_data_list = get_var_list(emotion_raw_data)
        win_max = get_max_var_win(emotion_var_data_list)
        win_rate = win_max / len(emotion_raw_data)
        max_win_sum += win_max
        max_win_rate_sum += win_rate
        if win_rate > max_emotion_var_win_rate:
            max_emotion_var_win_rate = win_rate
    avg_max_win_num = max_win_sum / total_num
    avg_max_win_rate = max_win_rate_sum / total_num
    return max_emotion_var_win_rate, avg_max_win_num, avg_max_win_rate


def get_immersion_minus_max_window():
    story_reader_data = load_z_data()
    all_max_minus_win_num = 0
    max_minus_win_avg_num = 0
    max_minus_win_avg_rate = 0
    total_num = len(story_reader_data)
    minus_max_win_sum = 0
    minus_max_win_rate_sum = 0
    for turn_name, turn_data in story_reader_data.items():
        immersion_raw_cur = turn_data["immersion_cur"]
        immersion_var_data = get_var_list(immersion_raw_cur)
        turn_max_minus_win = get_max_var_minus(immersion_var_data)
        max_minus_win_rate = turn_max_minus_win / len(immersion_raw_cur)
        minus_max_win_sum += turn_max_minus_win
        minus_max_win_rate_sum += max_minus_win_rate
        if turn_max_minus_win > all_max_minus_win_num:
            all_max_minus_win_num = turn_max_minus_win
    max_minus_win_avg_num = minus_max_win_sum / total_num
    max_minus_win_avg_rate = minus_max_win_rate_sum / total_num

    return all_max_minus_win_num, max_minus_win_avg_num, max_minus_win_avg_rate


def main():
    max_win_rate, avg_num, avg_rate = get_emotion_not_var_max_window()
    print(
        "Emotion curve analysis: the proportion of windows where the maximum emotion direction remains unchanged across the curve cluster is:"
    )
    print(avg_rate)
    max_win_immersion_minus_win, avg_immersion_minus_num, avg_immersion_minus_rate = (
        get_immersion_minus_max_window()
    )
    print(
        "Immersion curve analysis: the proportion of windows where the maximum immersion keeps decreasing across the curve cluster is:"
    )
    print(avg_immersion_minus_rate)


if __name__ == "__main__":
    main()
