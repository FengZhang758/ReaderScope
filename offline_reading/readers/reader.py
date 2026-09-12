import asyncio
import json
import math
import os

import faiss
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger

from offline_reading.readers.llm import LLM
from offline_reading.readers.memory import MemoryManager
from offline_reading.readers.prompt import prompt_loader
from offline_reading.utils import async_timer, semantic_sim

# Weights for computing entropy
high_Unexpectedness_low_CognitiveDifficulty_weight = 1.0
low_Unexpectedness_low_CognitiveDifficulty_weight = 0.75
high_Unexpectedness_high_CognitiveDifficulty_weight = 0.5
low_Unexpectedness_high_CognitiveDifficulty_weight = 0.01

end_Question_threshold_probability = 0.7


readers_profile_path = "offline_reading/readers/readers_profile.json"


class Reader:
    def __init__(self, reader_id, llm: LLM):
        # profile
        self.reader_id = reader_id
        self.reader_profile = self._load_reader_profile()

        # memory
        self.llm = llm
        self.memory = ""
        self.memory_manager = MemoryManager(llm)

        # the book to read
        self.reading_story_title = ""
        self.reading_chapter_num = 0
        self.reading_chapter_text = ""

        # the four dimension and related info
        self.emotion_cur = []
        self.entropy_cur = []
        self.immersion_cur = []
        self.insight_cur = []
        self.begin_value_score = []
        self.question_guesses = []
        self.faiss_bank = {}

        # some log file and memory record file
        self.base_dir = None
        self.dimensions_response_json_file = None
        self.dimensions_scores_json_file = None
        self.wk_json_file = None
        self.ep_json_file = None
        self.sm_json_file = None
        self.qg_json_file = None

    @property
    def base_dir(self):
        return self._base_dir

    @base_dir.setter
    def base_dir(self, path_value):
        if not path_value:
            self._base_dir = None
        else:
            self._base_dir = path_value
        self._update_file_paths()

    def _update_file_paths(self):
        if self._base_dir:
            self.dimensions_response_json_file = self._base_dir / "dimensions_response.jsonl"
            self.dimensions_scores_json_file = self._base_dir / "dimensions_scores.json"
            self.wk_json_file = self._base_dir / "wk.json"
            self.ep_json_file = self._base_dir / "ep.json"
            self.sm_json_file = self._base_dir / "sm.json"
            self.qg_json_file = self._base_dir / "qg.json"
        else:
            self.dimensions_response_json_file = None
            self.dimensions_scores_json_file = None
            self.wk_json_file = None
            self.ep_json_file = None
            self.sm_json_file = None
            self.qg_json_file = None

    def _load_reader_profile(self):
        with open(readers_profile_path, "r", encoding="utf-8") as f:
            profile = json.load(f)[str(self.reader_id)]["description"]
            return profile

    async def _load_premitive_state(self):
        # Load the saved memory state.
        if self.qg_json_file.exists() and os.stat(self.qg_json_file).st_size != 0:
            # A previous run was interrupted, and the state file is not empty.
            logger.debug("Rereading after some exception.")
            start_paragraph_num = self.load_dimensions_scores_qg() + 1
            self.memory_manager.load_memory(
                wk_path=self.wk_json_file, ep_path=self.ep_json_file, sm_path=self.sm_json_file
            )
        else:
            # Start reading the story for the first time.
            start_paragraph_num = 1
            self.begin_value_score = await self.initial_value_score()
        logger.debug("Reading begins at paragraph {}", start_paragraph_num)

    async def initial_value_score(self):
        value_initial_sys_prompt, value_initial_usr_prompt = prompt_loader.get_prompt(
            "value_initial"
        )
        value_initial_usr_prompt = value_initial_usr_prompt.format(
            reader_profile=self.reader_profile
        )
        initial_value_score_json_list = await self.llm.generate_response(
            system_prompt=value_initial_sys_prompt, user_prompt=value_initial_usr_prompt
        )
        self.save_record(str_content="Initial Value Scores\n")
        self.save_record(initial_value_score_json_list)
        return initial_value_score_json_list

    @async_timer
    async def emotion_feedback(self):
        emotion_feedback_sys_prompt, emotion_feedback_usr_prompt = prompt_loader.get_prompt(
            "emotion_feedback"
        )
        emotion_feedback_usr_prompt = emotion_feedback_usr_prompt.format(
            reader_profile=self.reader_profile,
            chapter_num=self.reading_chapter_num,
            title=self.reading_story_title,
            memory=self.memory,
            current_chapter=self.reading_chapter_text,
        )
        try:
            emotion_json_list = await asyncio.shield(
                self.llm.generate_response(
                    system_prompt=emotion_feedback_sys_prompt,
                    user_prompt=emotion_feedback_usr_prompt,
                )
            )
        except asyncio.CancelledError:
            raise

        self.save_record(emotion_json_list)
        total_emotion_value = 0.0
        for json_res in emotion_json_list:
            total_emotion_value += float(json_res["emotion_value"])

        return total_emotion_value / len(emotion_json_list)

    def _maintain_question_guess_memory(
        self, max_size=120, merge_threshold=0.85, time_decay_lambda=0.08
    ):
        for q in self.question_guesses:
            last_activated = q.get("last_activated")
            delta = self.reading_chapter_num - last_activated
            forgetting_score = math.exp(-time_decay_lambda * delta)
            q["forgetting_score"] = forgetting_score
            if "importance" not in q:
                try:
                    probs = [g["probability"] for g in q["guesses"]]
                    H = -sum([p * math.log(p, 2) for p in probs if p > 0])
                    q["importance"] = H
                except (KeyError, TypeError, ValueError):
                    q["importance"] = 0.5

        questions = [q["question"] for q in self.question_guesses]
        embs = semantic_sim.batch_encode(questions).astype("float32")
        dim = embs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embs)

        N = len(self.question_guesses)
        merged = []
        used = set()

        for i in range(N):
            if i in used:
                continue
            distances, indices = index.search(embs[i : i + 1], 10)
            cluster = []
            for score, idx in zip(distances[0], indices[0]):
                if idx == i or idx >= N:
                    continue
                if score >= merge_threshold:
                    cluster.append(idx)

            if not cluster:
                merged.append(self.question_guesses[i])
                used.add(i)
                continue

            representatives = [self.question_guesses[i]] + [
                self.question_guesses[c] for c in cluster
            ]
            rep = max(representatives, key=lambda x: x.get("importance", 0))
            merged.append(rep)

            used.add(i)
            for c in cluster:
                used.add(c)

        self.question_guesses = merged

        if len(self.question_guesses) > max_size:
            self.question_guesses = sorted(
                self.question_guesses,
                key=lambda q: (q.get("forgetting_score", 1), q.get("importance", 1)),
            )

            self.question_guesses = self.question_guesses[-max_size:]

    def _search_related_questions_Faiss(self, top_k=5):
        if len(self.question_guesses) == 0:
            return []

        questions = [q["question"] for q in self.question_guesses]
        q_embs = semantic_sim.batch_encode(questions).astype("float32")

        p_emb = semantic_sim.encode(self.reading_chapter_text).astype("float32").reshape(1, -1)

        dim = q_embs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(q_embs)

        distances, indices = index.search(p_emb, top_k)

        results = []
        for score, idx in zip(distances[0], indices[0]):
            if 0 <= idx < len(self.question_guesses):
                results.append(
                    {
                        "id": idx,
                        "question": self.question_guesses[idx]["question"],
                        "related_score": float(score),
                    }
                )

        return results

    @staticmethod
    def build_faiss_index_for_question(candidate_answers):
        embs = semantic_sim.batch_encode(candidate_answers)
        dim = embs.shape[1]

        index = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(embs)

        index.add(embs)
        return index, embs

    @staticmethod
    def compute_question_guesses_entropy(a_question_guesses, chapter_num):
        answer_list = a_question_guesses["guesses"]
        H_s = 0.0
        for answer_dict in answer_list:
            p = float(answer_dict["probability"])
            if p > 0:
                H_s += -p * (math.log(p, 2))

        if len(answer_list) > 1:
            H_s = H_s / math.log(len(answer_list), 2)
        else:
            H_s = 1
        a_question_guesses["importance"] = H_s
        a_question_guesses["last_activated"] = chapter_num
        return H_s, a_question_guesses

    @staticmethod
    def extract_question_guesses_list(filtered_question_final_list, question_guesses):
        extracted_question_list = []
        id_list = []
        for chosen_question in filtered_question_final_list:
            extracted_question_list.append(question_guesses[chosen_question["id"]])
            id_list.append(chosen_question["id"])
        final_extracted = []
        for item in extracted_question_list:
            final_extracted.append({"question": item["question"], "guesses": item["guesses"]})

        return id_list, final_extracted

    # @async_timer   # to record time used for entropy feedback
    async def entropy_feedback(self):
        # Entropy is divided into two parts: past, truth revelation;future, suspense generation.
        # past part
        question_to_be_solved_cnt = 0
        if self.reading_chapter_num > 1:
            self._maintain_question_guess_memory()
            related_question_id_score_list = self._search_related_questions_Faiss()
            filtered_id_list, extracted_question_gusses = Reader.extract_question_guesses_list(
                related_question_id_score_list, self.question_guesses
            )

            # prompt
            valid_question_sys_prompt, valid_question_usr_prompt = prompt_loader.get_prompt(
                "valid_question"
            )
            valid_question_usr_prompt = valid_question_usr_prompt.format(
                reader_profile=self.reader_profile,
                chapter_num=self.reading_chapter_num,
                title=self.reading_story_title,
                memory=self.memory,
                current_chapter=self.reading_chapter_text,
                extracted_question_guess=json.dumps(extracted_question_gusses, ensure_ascii=False),
            )
            valid_MultiQuestion_res_json_list = await self.llm.generate_response(
                system_prompt=valid_question_sys_prompt, user_prompt=valid_question_usr_prompt
            )
            self.save_record(valid_MultiQuestion_res_json_list)
            Unexpectedness_sum = 0
            Cognitive_difficulty_sum = 0
            question_id_to_be_pop = []
            self.faiss_bank = {}
            for i in range(len(filtered_id_list)):
                question_id = filtered_id_list[i]
                modified_guesses_json = valid_MultiQuestion_res_json_list[i]["guesses"]
                probs = [float(g["probability"]) for g in modified_guesses_json]
                max_answer_prob_id = int(np.argmax(probs))
                max_prob = probs[max_answer_prob_id]

                if max_prob > end_Question_threshold_probability:
                    target_answer = modified_guesses_json[max_answer_prob_id]["answer"]
                    target_emb = semantic_sim.encode(target_answer).reshape(1, -1).astype("float32")
                    faiss.normalize_L2(target_emb)

                    valid_q_guesses = self.question_guesses[question_id]["guesses"]
                    candidate_answers = [g["answer"] for g in valid_q_guesses]

                    if question_id not in self.faiss_bank:
                        index, embs = Reader.build_faiss_index_for_question(candidate_answers)
                        self.faiss_bank[question_id] = {
                            "answers": candidate_answers,
                            "index": index,
                            "embs": embs,
                        }

                    faiss_entry = self.faiss_bank[question_id]
                    index = faiss_entry["index"]

                    distances, indices = index.search(target_emb, k=1)
                    max_idx = int(indices[0][0])

                    try:
                        max_matched_prob = float(valid_q_guesses[max_idx].get("probability", 0.0))
                    except Exception:
                        max_matched_prob = 0.0
                        logger.warning(
                            "Unable to extract probability; using the fallback value 0.0."
                        )

                    if max_matched_prob <= 0.0:
                        Unexpectedness_sum += -math.log10(1e-9)
                    else:
                        Unexpectedness_sum += -math.log10(max_matched_prob)

                    try:
                        cd = float(
                            modified_guesses_json[max_answer_prob_id].get(
                                "cognitive_difficulty", 0.0
                            )
                        )
                    except Exception:
                        cd = 0.0
                        logger.warning(
                            "Unable to extract cognitive difficulty; using the fallback value 0.0."
                        )
                    Cognitive_difficulty_sum += cd

                    question_to_be_solved_cnt += 1
                    question_id_to_be_pop.append(question_id)
                elif max_prob == 0.0:
                    Unexpectedness_sum += -math.log10(1e-9)
                    Cognitive_difficulty_sum += 0.0
                    question_to_be_solved_cnt += 1
                    question_id_to_be_pop.append(question_id)

                else:
                    _, self.question_guesses[question_id] = Reader.compute_question_guesses_entropy(
                        a_question_guesses=valid_MultiQuestion_res_json_list[i],
                        chapter_num=self.reading_chapter_num,
                    )

            for question_id in sorted(set(question_id_to_be_pop), reverse=True):
                self.question_guesses.pop(question_id)
        if question_to_be_solved_cnt > 0:
            Unexpectedness = Unexpectedness_sum / question_to_be_solved_cnt
            Cognitive_difficulty = Cognitive_difficulty_sum / question_to_be_solved_cnt
        else:
            Unexpectedness = 0
            Cognitive_difficulty = 0

        previous_entropy = (
            high_Unexpectedness_low_CognitiveDifficulty_weight
            * Unexpectedness
            * (1 - Cognitive_difficulty)
            + low_Unexpectedness_low_CognitiveDifficulty_weight
            * (1 - Unexpectedness)
            * (1 - Cognitive_difficulty)
            + high_Unexpectedness_high_CognitiveDifficulty_weight
            * Unexpectedness
            * Cognitive_difficulty
            + low_Unexpectedness_high_CognitiveDifficulty_weight
            * (1 - Unexpectedness)
            * Cognitive_difficulty
        )

        # future part
        ask_question_sys_prompt, ask_question_usr_prompt = prompt_loader.get_prompt("ask_question")
        ask_question_usr_prompt = ask_question_usr_prompt.format(
            reader_profile=self.reader_profile,
            chapter_num=self.reading_chapter_num,
            title=self.reading_story_title,
            memory=self.memory,
        )
        inference_json_list = await self.llm.generate_response(
            system_prompt=ask_question_sys_prompt, user_prompt=ask_question_usr_prompt
        )
        self.save_record(inference_json_list)
        Inference_entropy_sum = 0
        for question_guess_dict in inference_json_list:
            H_s, processed_question_answers = Reader.compute_question_guesses_entropy(
                a_question_guesses=question_guess_dict, chapter_num=self.reading_chapter_num
            )
            Inference_entropy_sum += H_s

        Inference_entropy = Inference_entropy_sum / (len(inference_json_list))

        self.question_guesses.extend(inference_json_list)
        return previous_entropy + Inference_entropy

    @async_timer
    async def immersion_feedback(self):
        immersion_feedback_sys_prompt, immersion_feedback_usr_prompt = prompt_loader.get_prompt(
            "immersion_feedback"
        )
        immersion_feedback_usr_prompt = immersion_feedback_usr_prompt.format(
            reader_profile=self.reader_profile,
            chapter_num=self.reading_chapter_num,
            title=self.reading_story_title,
            memory=self.memory,
            current_chapter=self.reading_chapter_text,
        )
        immersion_json_dict = await self.llm.generate_response(
            system_prompt=immersion_feedback_sys_prompt, user_prompt=immersion_feedback_usr_prompt
        )
        self.save_record(immersion_json_dict)
        scores = 0
        for dimension, item in immersion_json_dict.items():
            for key, score in item.items():
                scores += int(score)
        scores = scores / (18 * 7)
        return scores

    @async_timer
    async def insight_feedback(self):
        insight_scale_sys_prompt, insight_scale_usr_prompt = prompt_loader.get_prompt(
            "insight_scale"
        )
        insight_scale_usr_prompt = insight_scale_usr_prompt.format(
            reader_profile=self.reader_profile,
            chapter_num=self.reading_chapter_num,
            title=self.reading_story_title,
            memory=self.memory,
            current_chapter=self.reading_chapter_text,
        )
        insight_json_dict = await self.llm.generate_response(
            system_prompt=insight_scale_sys_prompt, user_prompt=insight_scale_usr_prompt
        )
        self.save_record(insight_json_dict)
        insight_score = 0
        for dimension, item in insight_json_dict.items():
            for key, score in item.items():
                insight_score += int(score)
        insight_score = insight_score / (14 * 7)

        value_feedback_sys_prompt, value_feedback_usr_prompt = prompt_loader.get_prompt(
            "value_feedback"
        )
        value_feedback_usr_prompt = value_feedback_usr_prompt.format(
            reader_profile=self.reader_profile,
            memory=self.memory,
            current_chapter=self.reading_chapter_text,
        )
        value_json = await self.llm.generate_response(
            system_prompt=value_feedback_sys_prompt, user_prompt=value_feedback_usr_prompt
        )
        self.save_record(value_json)

        var = 0
        for key, value in value_json.items():
            var += abs(int(value) - int(self.begin_value_score[key]))
        value_var = var / (10 * 7)
        return (insight_score + value_var) / 2

    # To save token, ask llm-based reader at once for some deminsion
    async def emotion_immersion_insight_merged(self):
        emotion_score, value_var = await self.emotion_value_merged_feedback()
        immersion_score, insight_score = await self.immersion_insight_merged_feedback()
        return emotion_score, immersion_score, (value_var + insight_score) / 2

    async def emotion_value_merged_feedback(self):
        emotion_value_sys_prompt, emotion_value_usr_prompt = prompt_loader.get_prompt(
            "emotion_value"
        )
        emotion_value_usr_prompt = emotion_value_usr_prompt.format(
            reader_profile=self.reader_profile,
            chapter_num=self.reading_chapter_num,
            title=self.reading_story_title,
            memory=self.memory,
        )
        try:
            emotion_value_json_list = await asyncio.shield(
                self.llm.generate_response(
                    system_prompt=emotion_value_sys_prompt, user_prompt=emotion_value_usr_prompt
                )
            )
        except asyncio.CancelledError:
            raise
        emotion_res_json = emotion_value_json_list["emotion_results"]
        self.save_record(emotion_res_json)
        value_res_json = emotion_value_json_list["value_results"]
        self.save_record(value_res_json)
        total_emotion_value = 0.0
        for json_res in emotion_res_json:
            total_emotion_value += float(json_res["emotion_value"])
        emotion_score = total_emotion_value / len(emotion_res_json)
        var = 0
        for key, value in value_res_json.items():
            var += abs(int(value) - int(self.begin_value_score[key]))
        value_var = var / (10 * 7)
        return emotion_score, value_var

    async def immersion_insight_merged_feedback(self):
        # prompt
        immersion_insight_sys_prompt, immersion_insight_usr_prompt = prompt_loader.get_prompt(
            "immersion_insight"
        )
        immersion_insight_usr_prompt = immersion_insight_usr_prompt.format(
            reader_profile=self.reader_profile,
            chapter_num=self.reading_chapter_num,
            title=self.reading_story_title,
            memory=self.memory,
        )
        # llm
        immersion_insight_json_dict = await self.llm.generate_response(
            system_prompt=immersion_insight_sys_prompt, user_prompt=immersion_insight_usr_prompt
        )
        immersion_json = [
            immersion_insight_json_dict["Attention"],
            immersion_insight_json_dict["Transportation"],
            immersion_insight_json_dict["Emotional Engagement"],
            immersion_insight_json_dict["Mental Imagery"],
        ]
        insight_json = [
            immersion_insight_json_dict["PersonalInsight"],
            immersion_insight_json_dict["NonPersonalInsight"],
        ]
        self.save_record(immersion_json)
        self.save_record(insight_json)
        immersion_scores = 0
        for immersion_item in immersion_json:
            for key, score in immersion_item.items():
                immersion_scores += int(score)
        immersion_scores = immersion_scores / (18 * 7)

        insight_score = 0
        for insight_item in insight_json:
            for key, score in insight_item.items():
                insight_score += int(score)
        insight_score = insight_score / (14 * 7)

        return immersion_scores, insight_score

    def save_dimensions_scores(self):
        all_res_scores = {
            "begin_value_score": self.begin_value_score,
            "emotion_cur": self.emotion_cur,
            "entropy_cur": self.entropy_cur,
            "immersion_cur": self.immersion_cur,
            "insight_cur": self.insight_cur,
        }
        with open(self.dimensions_scores_json_file, "w") as file:
            json.dump(all_res_scores, file, ensure_ascii=False, indent=2)

    def save_question_guesses(self):
        with open(self.qg_json_file, "w") as file:
            json.dump(self.question_guesses, file, ensure_ascii=False, indent=2)

    def save_record(self, json_content=None, str_content=None):
        with open(self.dimensions_response_json_file, "a", encoding="utf-8") as f:
            if json_content:
                json_str = json.dumps(json_content, ensure_ascii=False)
                f.write(json_str + "\n")
            elif str_content:
                f.write(str_content)

    def load_dimensions_scores_qg(self):
        # load the reader's reading memory (mainly questions while reading)
        with open(self.dimensions_scores_json_file, "r", encoding="utf-8") as f:
            loaded_scores = json.load(f)
            self.begin_value_score = loaded_scores["begin_value_score"]
            emotion_cur = loaded_scores["emotion_cur"]
            entropy_cur = loaded_scores["entropy_cur"]
            immersion_cur = loaded_scores["immersion_cur"]
            insight_cur = loaded_scores["insight_cur"]

        with open(self.qg_json_file, "r", encoding="utf-8") as f:
            question_guesses = json.load(f)

        len_emotion = len(emotion_cur)
        len_entropy = len(entropy_cur)
        len_immersion = len(immersion_cur)
        len_insight = len(insight_cur)
        min_chapter_num = min(len_emotion, len_entropy, len_immersion, len_insight)
        max_chapter_num = max(len_emotion, len_entropy, len_immersion, len_insight)

        self.emotion_cur = emotion_cur[:min_chapter_num]
        self.entropy_cur = entropy_cur[:min_chapter_num]
        self.immersion_cur = immersion_cur[:min_chapter_num]
        self.insight_cur = insight_cur[:min_chapter_num]

        if min_chapter_num < max_chapter_num:
            with open(self.dimensions_response_json_file, "r", encoding="utf-8") as f:
                log_content = f.read()

            match_pattern = f"Chapter {max_chapter_num}"
            match_index = log_content.rfind(match_pattern)
            if match_index != -1:
                preserved_content = log_content[:match_index]
                preserved_content = preserved_content.rstrip("\n")

                with open(self.dimensions_response_json_file, "w", encoding="utf-8") as f:
                    f.write(preserved_content)

        if len_entropy > min_chapter_num:
            self.question_guesses = [
                item
                for item in self.question_guesses
                if f"Chapter {max_chapter_num}" not in item.get("question", "")
            ]
        else:
            self.question_guesses = question_guesses

        return min_chapter_num

    def draw_dimensions_cur(self, story_id, model_type):
        self._draw_from_list(story_id, model_type)

    def _draw_from_list(self, story_id, model_type):

        fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
        fig.suptitle(
            f"Reader feedback:reader{self.reader_id}_story{story_id}_{model_type}",
            fontsize=16,
            fontweight="bold",
        )

        ax = axes[0]
        ax.plot(range(1, len(self.emotion_cur) + 1), self.emotion_cur, marker="o", color="blue")
        ax.set_ylabel("Emotion Value")
        ax.set_title("Emotions across chapters")

        ax = axes[1]
        ax.plot(range(1, len(self.entropy_cur) + 1), self.entropy_cur, marker="o")
        ax.set_ylabel("Entropy")
        ax.set_title("Information Entropy per Chapter")

        ax = axes[2]
        ax.plot(
            range(1, len(self.immersion_cur) + 1), self.immersion_cur, marker="o", color="green"
        )
        ax.set_ylabel("Immersion")
        ax.set_title("Immersion per Chapter")

        ax = axes[3]
        ax.plot(range(1, len(self.insight_cur) + 1), self.insight_cur, marker="o", color="purple")
        ax.set_ylabel("Insight")
        ax.set_title("Insight per Chapter")

        ax.set_xlabel("Chapter Number")

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(
            os.path.join(
                self.base_dir, f"story{story_id}-reader{self.reader_id}-{model_type} feedback.png"
            )
        )
        logger.info(
            "Saved reader feedback plot: story_id={}, reader_id={}, model={}",
            story_id,
            self.reader_id,
            model_type,
        )
