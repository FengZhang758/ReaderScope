import json
from copy import deepcopy

import faiss
import numpy as np
from loguru import logger

from offline_reading.readers.llm import LLM
from offline_reading.readers.prompt import prompt_loader
from offline_reading.utils import semantic_sim


# ---------------------------
# Working Memory
# ---------------------------
class MemoryChunk:
    def __init__(self, content, chapter_num, activation=1.0, embedding=None):
        self.content = content
        self.chapter_num = chapter_num
        self.activation = activation
        self.embedding = embedding


class WMChunk(MemoryChunk):
    def __init__(self, content, source, chapter_num, activation=1.0, embedding=None):
        super().__init__(content, chapter_num, activation, embedding)
        self.source = source

    @property
    def source(self):
        return self._source

    @source.setter
    def source(self, source):
        if source not in [
            "previous chapter information",
            "current chapter information",
            "retrieved long term memory",
        ]:
            raise ValueError(
                f"Working memory chunk source value invalid: {source}.\
                You should set one of : previous chapter information, current chapter information, retrieved long term memory."
            )
        self._source = source


class WorkingMemory:
    def __init__(self, capacity=4, decay_rate=0.9, similarity_threshold=0.80):
        self.capacity = capacity
        self.decay_rate = decay_rate
        self.similarity_threshold = similarity_threshold
        self.chunks = []
        self.last_decay_chapter = 0

    def decay(self):
        for c in self.chunks:
            if c.source == "current chapter information":
                c.source = "previous chapter information"
            c.activation *= self.decay_rate

    def add_chunks(self, new_chunks, episodic_memory=None, save_threshold=0.3):
        for c in new_chunks:
            if (
                c.source == "current chapter information"
                and c.chapter_num > self.last_decay_chapter
            ):
                self.decay()
                self.last_decay_chapter = c.chapter_num
            self._encode_chunk(c)

        all_chunks = self.chunks + new_chunks
        merged = self._semantic_merge(all_chunks)
        merged_sorted = sorted(merged, key=lambda x: x.activation, reverse=True)
        self.chunks = merged_sorted[: self.capacity]

        removed = [c for c in merged_sorted[self.capacity :]]
        if episodic_memory is not None:
            for c in removed:
                if c.activation >= save_threshold and c.source != "retrieved long term memory":
                    event = EpisodicEvent(
                        content=c.content,
                        chapter_num=c.chapter_num,
                        embedding=c.embedding,
                        activation=float(c.activation),
                    )
                    episodic_memory.add_event(event)

    def _encode_chunk(self, c):
        if c.embedding is None:
            c.embedding = semantic_sim.encode(c.content)

    def _semantic_merge(self, chunks):
        merged = []
        for c in chunks:
            self._encode_chunk(c)
            merged_flag = False

            for m in merged:
                sim = semantic_sim.similarity_emb(
                    c.embedding.astype(np.float32), m.embedding.astype(np.float32)
                )
                if sim >= self.similarity_threshold:
                    new_activation = max(m.activation, c.activation)
                    delta = sim * 0.25
                    suppression = 1 - new_activation
                    boost = min(delta * suppression, 0.15)
                    m.activation = min(new_activation + boost, 1.0)
                    merged_flag = True
                    break

            if not merged_flag:
                merged.append(c)
        return merged

    def summarize(self):
        return "\n".join(
            [
                f"{i + 1}. {c.content} (act={c.activation:.2f}, src={c.source})"
                for i, c in enumerate(self.chunks)
            ]
        )


# ---------------------------
# Episodic Memory
# ---------------------------
class EpisodicEvent(MemoryChunk):
    def __init__(
        self,
        content,
        chapter_num,
        activation=1.0,
        embedding=None,
    ):
        super().__init__(
            content=content, chapter_num=chapter_num, activation=activation, embedding=embedding
        )


class EpisodicMemory:
    def __init__(self, decay_rate=0.8, forgetting_threshold=0.15):
        self.decay_rate = decay_rate
        self.forgetting_threshold = forgetting_threshold

        self.events = []
        self.last_decay_chapter_num = 0
        self.dim = len(semantic_sim.encode("test"))
        self.index = faiss.IndexFlatIP(self.dim)

    def _normalize(self, x):
        x = x.astype("float32")
        return x / (np.linalg.norm(x) + 1e-12)

    def _rebuild_faiss(self):
        self.index = faiss.IndexFlatIP(self.dim)
        if len(self.events) > 0:
            embs = np.array([self._normalize(e.embedding) for e in self.events])
            self.index.add(embs)

    # ----------- Add Memory -----------
    def add_event(self, event: EpisodicEvent):
        event.embedding = self._normalize(event.embedding)
        self.events.append(event)
        self.index.add(np.array([event.embedding]).astype("float32"))

    # ----------- Retrieval with similarity -----------
    def search(self, query, chapter_num, top_k=3, similarity_threshold=0.75):
        self.decay(chapter_num)

        if len(self.events) == 0:
            return None

        q_emb = semantic_sim.encode(query).astype("float32")

        distances, indices = self.index.search(np.array([q_emb]), top_k)
        candidates = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.events):
                continue

            e = self.events[idx]

            sem_sim = semantic_sim.similarity_emb(q_emb, e.embedding)
            if sem_sim < similarity_threshold:
                continue

            c = WMChunk(
                content=e.content,
                source="retrieved long term memory",
                chapter_num=e.chapter_num,
                activation=e.activation,
                embedding=e.embedding,
            )

            candidates.append((sem_sim, c, idx))

        if not candidates:
            if len(self.events) == 0:
                return None
            e = max(self.events, key=lambda x: x.activation)
            e.activation = min(e.activation + 0.02 * (1 - e.activation), 1.0)
            return WMChunk(
                content=e.content,
                source="retrieved long term memory",
                chapter_num=e.chapter_num,
                activation=e.activation,
                embedding=e.embedding,
            )

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_sim, best_chunk, best_idx = candidates[0]

        self.events[best_idx].activation = min(
            best_chunk.activation + (1 - best_chunk.activation) * best_sim * 0.2, 1.0
        )

        return best_chunk

    # -----------  decay -----------
    def decay(self, chapter_num):
        if chapter_num == self.last_decay_chapter_num:
            return None

        self.last_decay_chapter_num = chapter_num
        for e in self.events:
            e.activation *= self.decay_rate

        if any(e.activation < self.forgetting_threshold for e in self.events):
            self.events = [e for e in self.events if e.activation >= self.forgetting_threshold]
            self._rebuild_faiss()


# ---------------------------
# Semantic Memory
# ---------------------------
class SemanticMemory:
    def __init__(self, llm: LLM):
        self.theme = ""
        self.setting = ""
        self.main_characters = {}
        self.main_story_line = ""
        self.style = ""
        self.llm = llm

    def summarize(self):
        semantic_memory = f"""
        The story theme: {self.theme}
        The setting of the story: {self.setting}
        The main characters of the story: {self.main_characters}
        The main story line of the story: {self.main_story_line}
        The narrative style of the story : {self.style}
        """
        return semantic_memory

    async def update_semantic_memory(self, chapter_text, reader_profile):
        update_semantic_sys_prompt, update_semantic_usr_prompt = prompt_loader.get_prompt(
            "update_semantic_memory"
        )
        update_semantic_usr_prompt = update_semantic_usr_prompt.format(
            reader_profile=reader_profile,
            chapter_text=chapter_text,
            semantic_memory=self.summarize(),
        )
        updated_semantic_memory_res = await self.llm.generate_response(
            system_prompt=update_semantic_sys_prompt,
            user_prompt=update_semantic_usr_prompt,
        )

        self.theme = updated_semantic_memory_res["theme"]
        self.setting = updated_semantic_memory_res["setting"]
        self.main_characters = updated_semantic_memory_res["main_characters"]
        self.main_story_line = updated_semantic_memory_res["main_story_line"]
        self.style = updated_semantic_memory_res["style"]


# ---------------------------
# Memory Manager
# ---------------------------
class MemoryManager:
    def __init__(self, llm: LLM):
        self.wm = WorkingMemory()
        self.episodic = EpisodicMemory()
        self.semantic = SemanticMemory(llm)
        self.llm = llm

    def save_memory_state(self):
        return deepcopy(
            (
                self.wm,
                self.episodic,
                self.semantic.theme,
                self.semantic.setting,
                self.semantic.main_characters,
                self.semantic.main_story_line,
                self.semantic.style,
            )
        )

    def load_memory_state(self, memory_state):
        (
            self.wm,
            self.episodic,
            self.semantic.theme,
            self.semantic.setting,
            self.semantic.main_characters,
            self.semantic.main_story_line,
            self.semantic.style,
        ) = deepcopy(memory_state)

    async def process_chapter(self, reader_profile, chapter_text, chapter_num):
        extracted_events_sys_prompt, extracted_events_usr_prompt = prompt_loader.get_prompt(
            "extract_events"
        )
        extracted_events_usr_prompt = extracted_events_usr_prompt.format(
            reader_profile=reader_profile, max_events=2, chapter=chapter_text
        )
        events = await self.llm.generate_response(
            system_prompt=extracted_events_sys_prompt,
            user_prompt=extracted_events_usr_prompt,
        )

        new_chunks = []
        try:
            for event in events:
                new_chunks.append(
                    WMChunk(
                        content=event["summary"],
                        activation=float(event["activation"]),
                        source="current chapter information",
                        chapter_num=chapter_num,
                        embedding=semantic_sim.encode(event["summary"]),
                    )
                )
        except Exception:
            logger.exception(
                "Failed to convert chapter events into memory chunks: chapter={}, events_type={}",
                chapter_num,
                type(events).__name__,
            )

        if chapter_num != 1:
            episodic_query = ""
            for i, e in enumerate(events):
                episodic_query += f"{i}. {e['summary']}\n"
            episodic_query = f"""
                The events in this chapter are:
                {episodic_query}
                Please search relevant memories.
                """
            ep_chunk = self.episodic.search(query=episodic_query, chapter_num=chapter_num)
            if ep_chunk is not None:
                new_chunks.append(ep_chunk)

        self.wm.add_chunks(new_chunks=new_chunks, episodic_memory=self.episodic)

        wm_content = self.wm.summarize()

        semantic_content = self.semantic.summarize()
        await self.semantic.update_semantic_memory(chapter_text, reader_profile)

        memory_content = f"""
            [Current Chapter]
            {chapter_text}

            [Activing Working Memory]
            {wm_content}

            [Semantic Long Term Memory]
            {semantic_content}
            """
        return memory_content

    def save_memory(self, wk_path, ep_path, sm_path):
        wm_data = {
            "capacity": self.wm.capacity,
            "decay_rate": self.wm.decay_rate,
            "similarity_threshold": self.wm.similarity_threshold,
            "last_decay_chapter": self.wm.last_decay_chapter,
            "chunks": [
                {
                    "content": chunk.content,
                    "source": chunk.source,
                    "activation": float(chunk.activation),
                    "chapter_num": chunk.chapter_num,
                    "embedding": chunk.embedding.tolist() if chunk.embedding is not None else None,
                }
                for chunk in self.wm.chunks
            ],
        }

        with open(wk_path, "w", encoding="utf-8") as f:
            json.dump(wm_data, f, ensure_ascii=False, indent=2)

        episodic_data = {
            "decay_rate": self.episodic.decay_rate,
            "forgetting_threshold": self.episodic.forgetting_threshold,
            "last_decay_chapter_num": self.episodic.last_decay_chapter_num,
            "events": [
                {
                    "content": event.content,
                    "activation": float(event.activation),
                    "chapter_num": getattr(event, "chapter_num", 0),
                    "embedding": event.embedding.tolist()
                    if hasattr(event, "embedding") and event.embedding is not None
                    else None,
                }
                for event in self.episodic.events
            ],
        }

        with open(ep_path, "w", encoding="utf-8") as f:
            json.dump(episodic_data, f, ensure_ascii=False, indent=2)

        semantic_data = {
            "theme": self.semantic.theme,
            "setting": self.semantic.setting,
            "main_characters": self.semantic.main_characters,
            "main_story_line": self.semantic.main_story_line,
            "style": self.semantic.style,
        }

        with open(sm_path, "w", encoding="utf-8") as f:
            json.dump(semantic_data, f, ensure_ascii=False, indent=2)
            logger.debug("Memory saving completed.")

    def load_memory(self, wk_path, ep_path, sm_path):
        try:
            with open(wk_path, "r", encoding="utf-8") as f:
                wm_data = json.load(f)

            self.wm = WorkingMemory(
                capacity=wm_data["capacity"],
                decay_rate=wm_data["decay_rate"],
                similarity_threshold=wm_data["similarity_threshold"],
            )
            self.wm.last_decay_chapter = wm_data["last_decay_chapter"]

            for chunk_data in wm_data["chunks"]:
                embedding = (
                    np.array(chunk_data["embedding"], dtype="float32")
                    if chunk_data["embedding"]
                    else None
                )
                chunk = WMChunk(
                    content=chunk_data["content"],
                    source=chunk_data["source"],
                    chapter_num=chunk_data["chapter_num"],
                    activation=float(chunk_data["activation"]),
                    embedding=embedding,
                )
                self.wm.chunks.append(chunk)

            with open(ep_path, "r", encoding="utf-8") as f:
                episodic_data = json.load(f)

            self.episodic = EpisodicMemory(
                decay_rate=episodic_data["decay_rate"],
                forgetting_threshold=episodic_data["forgetting_threshold"],
            )
            self.episodic.last_decay_chapter_num = episodic_data.get("last_decay_chapter_num", 0)

            for event_data in episodic_data["events"]:
                event = EpisodicEvent(
                    content=event_data["content"],
                    chapter_num=event_data["chapter_num"],
                    activation=float(event_data["activation"]),
                )
                if event_data["embedding"]:
                    event.embedding = np.array(event_data["embedding"], dtype="float32")

                self.episodic.events.append(event)

            if self.episodic.events:
                embeddings = []
                for event in self.episodic.events:
                    if hasattr(event, "embedding") and event.embedding is not None:
                        embeddings.append(self.episodic._normalize(event.embedding))
                if embeddings:
                    self.episodic.index.add(np.array(embeddings).astype("float32"))

            with open(sm_path, "r", encoding="utf-8") as f:
                semantic_data = json.load(f)

            self.semantic.theme = semantic_data["theme"]
            self.semantic.setting = semantic_data["setting"]
            self.semantic.main_characters = semantic_data["main_characters"]
            self.semantic.main_story_line = semantic_data["main_story_line"]
            self.semantic.style = semantic_data["style"]

        except FileNotFoundError:
            logger.debug("Memory file does not exist; initializing empty memory.")
        except Exception:
            logger.exception("Failed to load reader memory.")
