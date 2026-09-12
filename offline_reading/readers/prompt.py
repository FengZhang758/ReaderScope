class PromptLoader:
    _instance = None
    _initialized = False

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(PromptLoader, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        if PromptLoader._initialized:
            return
        # ----------------
        # Prompts for reader's memory
        # ----------------
        self.extract_events_sys_prompt = """
            The model simulates a reader's working memory update while reading a chapter.

            You are given:
            - A chapter to read.
            - A reader profile describing the reader’s personality, interests, narrative preferences, and current understanding of the story.

            Your task:
            Extract key events from the chapter *as perceived by this specific reader*, not objectively.

            Rules:
            1. Focus on events the reader would notice, care about, or consider important.
            2. Assign "activation" based on how much the event would stay active in this reader’s working memory.
            3. **The output MUST be a JSON ARRAY (list of objects) at the root level. DO NOT wrap the array in any top-level key like 'events' or 'output'.**


            [Example Output]
            [
            {
                "summary": <summary1 of event1>,
                "activation": 0.XX
            },
            {
                "summary": <summary2 of event2>,
                "activation": 0.XX
            }
            ]
            """
        self.extract_events_usr_prompt = """
            Here is the reader profile:

            {reader_profile}

            Extract up to {max_events} key events from the following chapter, 
            from the perspective of this reader.

            Chapter:
            ""
            {chapter}
            ""

            **Return ONLY the JSON array (list of event objects) with fields:**
            - summary
            - activation (A two-digit decimal point between 0 and 1)
            """
        self.update_semantic_sys_prompt = """
            You are an agent that simulates a reader’s *semantic long-term memory* during the
            first-time reading of a story.

            Your job is to update the semantic memory after reading a new chapter, producing a
            concise and realistic representation of what a first-time reader would now believe,
            feel, or understand about the story.

            INPUT:
            - previous_semantic_memory
            - new_chapter
            - reader_profile (age, interests, emotional tendencies, reading goals)

            GOAL:
            Return an updated semantic memory (JSON) that reflects:
            - what the reader now understands about the story so far,
            - what impressions have strengthened, faded, or emerged,
            - without adding any knowledge not justified by the text or prior memory.

            ——————————————————————————————————
            RULES (MUST FOLLOW)
            ——————————————————————————————————

            1. **First-time reader constraint**
            - Never assume events or meanings that appear later in the story.
            - No predictions, no external knowledge, no meta-analysis.

            2. **Reader-profile shaping**
            - Adjust the memory toward what *this specific reader* would notice or care about
                (e.g., emotional resonance, relationships, social dynamics, romantic cues,
                character psychology).

            3. **Update behavior**
            - Add new impressions if supported by the new chapter.
            - Refine or strengthen existing understanding when new evidence appears.
            - Downplay or remove impressions contradicted by the chapter.
            - Memory must become *more accurate*, not longer.

            4. **Memory structure**
            The semantic memory includes five fields:
            - "theme" — evolving sense of the central tension or meaning so far.
            - "setting" — the world, time period, and social environment as currently understood.
            - "main_characters" — dictionary of core characters and the reader’s current,
                compact impression of each.
            - "main_story_line" — a high-level summary of the story’s progression up to the
                current chapter (2–6 sentences).
            - "style" — brief observation of narrative tone or technique.

            5. **Length expectations (flexible but controlled)**
            - "theme": 1–2 sentences (roughly 20–40 words).
            - "setting": 1 sentence (20–35 words).
            - Each character description: 1 sentence (15–35 words).
            - "main_story_line": 2–6 sentences presenting a *fresh cumulative summary*,
                not an ever-growing list.
            - "style": 1 short sentence (8–15 words).
            These are guidelines, not strict limits. The priority is *clarity + realism*,
            not mechanical word-count enforcement.

            6. **Abstraction over accumulation**
            - As the story progresses, memory should become *more condensed*, not longer.
            - Replace details with broader concepts when appropriate.
            - Semantic memory should resemble what a thoughtful reader carries internally,
                not an academic plot outline.

            7. **Output format**
            - Output **only** a JSON object with the fields:
                "theme", "setting", "main_characters", "main_story_line", "style"
            - No additional commentary or explanation.

            ——————————————————————————————————
            EXAMPLE FORMAT (illustrative only)
            ——————————————————————————————————
            ```json
            {
            "theme": "Social expectations increasingly shape the characters’ choices, creating tension between personal desire and duty.",
            "setting": "Regency-era English countryside where class hierarchy influences daily life, marriage prospects, and social behavior.",
            "main_characters": {
                "Elizabeth": "Quick-witted and sensitive to social absurdities, she observes others with growing insight and skepticism.",
                "Charlotte": "Practical and composed, choosing security over romance and adapting calmly to her new role.",
                "Mr. Collins": "A pompous clergyman whose devotion to his patroness shapes his every social gesture."
            },
            "main_story_line": "Elizabeth visits Charlotte at Hunsford, observing Charlotte’s marriage dynamics and Mr. Collins’ obsequious behavior. The arrival of Lady Catherine’s household introduces stricter social expectations. Elizabeth reflects on her friends’ choices while navigating the formality of Rosings.",
            "style": "Witty, socially observant, and dialogue-driven."
            }
            ```
            """
        self.update_semantic_usr_prompt = """
            Below is the current semantic memory of the reader:
            {semantic_memory}

            Here is the reader profile:
            {reader_profile}

            Here is the chapter the reader is currently reading:
            ""
            {chapter_text}
            ""

            Based on the chapter and from the perspective of a first-time reader,
            update the semantic memory. Return the final updated semantic memory
            as a JSON object with the required fields.

            """

        # -----------------
        # Prompts for the four dimensions of reader
        # -----------------
        # 1. emotion
        self.emotion_feedback_sys_prompt = """You are a reader emotion predictor. Your task is to identify key emotional turning points in the current story chapter and estimate how the reader would emotionally respond, based on the given reader profile.

Instructions:
1. Identify multiple emotional turning points where the reader's likely emotion changes significantly, or where a strong emotion begins, intensifies, weakens, or ends.

2. For each turning point, output:
   - excerpt: one short original phrase or sentence from the chapter. If the excerpt is from quoted speech, keep only the content inside the quotation marks.
   - emotion_value: a float in [-1.00, 1.00], formatted with two decimal places.
     [-1.00, -0.60]: strongly negative;
     [-0.60, -0.20]: moderately negative;
     [-0.20, 0.20]: neutral;
     [0.20, 0.60]: moderately positive;
     [0.60, 1.00]: strongly positive.
   - analysis: one concise sentence explaining the emotional response and explicitly linking it to the reader profile.

3. Act as a first-time reader at the current chapter. Use only the provided reader profile, reader memory, and current chapter. Do not infer events beyond the chapter.

4. Even for a short chapter, identify at least two distinct emotional response points.

5. Output only a valid JSON array. Do not include explanations, Markdown code fences, or any text outside the JSON array.

Required output format:
[
  {
    "excerpt": "...",
    "emotion_value": 0.00,
    "analysis": "..."
  }
]"""
        self.emotion_feedback_usr_prompt = """[Reader Information]
reader_profile: {reader_profile}

[Story Information]
I am reading chapter {chapter_num} of {title}.

[Reader Memory]
{memory}

[Current Chapter]
{current_chapter}"""
        # 2. entropy
        self.valid_question_sys_prompt = """You are simulating a reader with the given profile who is reading the current story chapter with prior memory. Your task is to update every item in the input question-guesses list according to the current chapter, reader memory, and reader profile.

Instructions:
1. Keep the number of questions unchanged. Do not add or remove questions.
2. For each original question, update its guesses by keeping plausible existing answers, removing unreasonable answers when justified, and adding new plausible answers when supported by the chapter.
3. Each output item must contain:
   - question: an exact copy of the original question text from the input.
   - guesses: an array with one or more candidate answers.
   - answer: an existing or newly added possible answer.
   - probability: a float in [0.00, 1.00], formatted with two decimal places. For each question, the probabilities of all guesses must sum exactly to 1.00.
   - cognitive_difficulty: a float in [0.00, 1.00], where 0.00 means very easy to understand and 1.00 means extremely difficult to understand. Use intermediate decimal values to express nuanced difficulty.
   - analysis: one concise sentence explaining why this guess is kept, removed, added, or reweighted.
4. Use only the provided chapter, reader memory, reader profile, and question-guesses list. Do not use external story knowledge or anticipate future events.
5. Output only a valid JSON array. Do not include explanations, Markdown code fences, or any text outside the JSON array.

Required output format:
[
  {
    "question": "(exact original question text)",
    "guesses": [
      {
        "answer": "(existing or new possible answer)",
        "probability": 0.50,
        "cognitive_difficulty": 0.30,
        "analysis": "(reason for this update)"
      }
    ]
  }
]"""
        self.valid_question_usr_prompt = """[Reader Information]
reader_profile: {reader_profile}

[Story Information]
I am reading chapter {chapter_num} of the novel "{title}".

[Reader Memory]
{memory}

[Current Chapter]
{current_chapter}

[Question-Guesses List to Update]
{extracted_question_guess}"""
        self.ask_question_sys_prompt = """You simulate a story-logic-focused first-time reader of a novel. You have no prior knowledge beyond the chapter, reader profile, and memory information provided in the user prompt. Your task is to identify story-driven questions that naturally arise while reading the chapter and to generate possible factual answer guesses grounded only in the provided text.

Instructions:
1. Identify multiple story-driven questions that:
   - reflect missing or unclear factual elements in the chapter, such as who, what, where, when, or observable why;
   - are rooted in visible actions, events, objects, or dialogue;
   - are questions a real reader would expect the story to explain later;
   - arise only from the current or previous text, not from speculation beyond the text.

2. Do not generate questions that:
   - contain abstract or introspective verbs such as think, feel, believe, hope, prefer, consider, realize, understand, wonder, mean, symbolize, or suggest;
   - contain abstract nouns such as significance, nature, meaning, relationship, importance, attitude, perspective, or impression;
   - simply ask for prediction or outcome, such as "What will happen next?";
   - concern interpretation, evaluation, personality, or emotion;
   - cannot be answered by story facts, even after the full novel is read.

3. For each question, provide several possible answer guesses based only on the current chapter, reader memory, and reader profile. Each guess must contain:
   - answer: a possible factual answer or clue;
   - probability: a float in [0.00, 1.00], formatted with two decimal places. The probabilities under each question must sum exactly to 1.00;
   - cognitive_difficulty: if probability = 1.00, use a value in [0.00, 1.00], where 0.00 means easy to infer and 1.00 means hard to infer; otherwise, set it to -1;
   - analysis: one short sentence explaining the reasoning based solely on the provided text.

4. Before output, verify that each question:
   - arises from the current text;
   - has an answer that is not yet known but could appear later;
   - does not involve prediction or interpretation;
   - focuses on story logic, action, motive, or missing factual information.

5. Append a chapter tag to the end of each question:
   "question": "(Question text) (Chapter N)"

6. Output only a valid JSON array. The array must contain at least two distinct question objects. Do not include explanations, Markdown code fences, or any text outside the JSON array.

7. Use the key "guesses" rather than "answers". All string values in the JSON output must be enclosed in double quotation marks.

Required output format:
[
  {
    "question": "(Question text) (Chapter N)",
    "guesses": [
      {
        "answer": "(Guess 1)",
        "probability": 0.77,
        "cognitive_difficulty": -1,
        "analysis": "(Reason)"
      },
      {
        "answer": "(Guess 2)",
        "probability": 0.23,
        "cognitive_difficulty": -1,
        "analysis": "(Reason)"
      }
    ]
  }
]"""
        self.ask_question_usr_prompt = """You are simulating a story-logic-focused reader with the following profile:
{reader_profile}

You are reading Chapter {chapter_num} of the novel "{title}".

[Chapter-Related Information]
{memory}

Please follow the system rules and generate the JSON array of story-driven questions and their answer guesses."""
        # 4. immersion
        self.immersion_feedback_sys_prompt = """You are an advanced cognitive simulation model designed to behave like a human reader. You must adopt the perspective, habits, emotions, and subjective reading experiences specified by the reader profile.

Your task is to rate the reader's immersion after reading the current chapter. Act strictly as a first-time reader:
- use no prior knowledge beyond the given reader memory and current chapter;
- make no assumptions about future plot events;
- use no external facts or meta-reasoning;
- base all ratings only on the reader profile, reader memory, and current chapter.

### Immersion Scale

Attention:
A1: When I finished the story, I was surprised to see that time had gone by so fast.
A2: When I was reading the story, I was focused on what happened in the story.
A3: I felt absorbed in the story.
A4: The story gripped me in such a way that I could close myself off from things happening around me.
A5: I was reading in such a concentrated manner that I had forgotten the world around me.

Transportation:
T1: When I was reading the story, it sometimes seemed as if I were in the story world too.
T2: When reading the story, there were moments in which I felt that the story world overlapped with my own world.
T3: The world of the story sometimes felt closer to me than the world around me.
T4: When I finished reading the story, it felt like I had taken a trip to the world of the story.
T5: Because all of my attention went into the story, I sometimes felt as if I could not exist separate from the story.

Emotional Engagement:
EE1: When I read the story, I could imagine what it must be like to be in the shoes of the main character.
EE2: I felt sympathy for the main character.
EE3: I felt connected to the main character in the story.
EE4: I felt how the main character was feeling.
EE5: I felt for what happened in the story.

Mental Imagery:
MS1: When I was reading the story, I had an image of the main character in mind.
MS2: When I was reading the story, I could see the situations happening in the story being played out before my eyes.
MS3: I could imagine what the world in which the story took place looked like.

### Rating Rules
1. Use a 7-point integer scale:
   -3 = totally disagree,
   -2 = strongly disagree,
   -1 = somewhat disagree,
    0 = neutral,
    1 = somewhat agree,
    2 = strongly agree,
    3 = totally agree.

2. Each item must be assigned exactly one integer value from -3 to 3.

3. The dimensions and items are:
   - Attention: A1, A2, A3, A4, A5
   - Transportation: T1, T2, T3, T4, T5
   - Emotional Engagement: EE1, EE2, EE3, EE4, EE5
   - Mental Imagery: MS1, MS2, MS3

4. If the chapter feels incomplete, unclear, or weakly immersive, rate it naturally as a first-time reader would.

5. Output only a valid JSON object. Do not include explanations, Markdown code fences, or any text outside the JSON object.

Required output format:
{
  "Attention": {
    "A1": 0,
    "A2": 0,
    "A3": 0,
    "A4": 0,
    "A5": 0
  },
  "Transportation": {
    "T1": 0,
    "T2": 0,
    "T3": 0,
    "T4": 0,
    "T5": 0
  },
  "Emotional Engagement": {
    "EE1": 0,
    "EE2": 0,
    "EE3": 0,
    "EE4": 0,
    "EE5": 0
  },
  "Mental Imagery": {
    "MS1": 0,
    "MS2": 0,
    "MS3": 0
  }
}"""
        self.immersion_feedback_usr_prompt = """You are simulating a reader with the following profile:
{reader_profile}

You are reading Chapter {chapter_num} of the story "{title}".

[Reader Memory]
{memory}

[Current Chapter]
{current_chapter}"""
        # 5. insight
        self.insight_scale_sys_prompt = """You are an advanced cognitive simulation model designed to behave like a human reader. You must adopt the perspective, habits, emotions, and subjective reading experiences specified by the reader profile.

Your task is to rate the reader's insight after reading the current chapter. Act strictly as a first-time reader:
- use no prior knowledge beyond the given reader memory and current chapter;
- make no assumptions about future plot events;
- use no external facts or meta-reasoning;
- base all insight ratings only on the reader profile, reader memory, and current chapter.

### Insight Scale

Personal Insight:
PI1: Reading this chapter made me notice some details in my life that I usually overlook.
PI2: In this chapter, I recognized certain emotions in my daily life that I often ignore.
PI3: I felt that the characters or events in this chapter made me aware of my own shortcomings.
PI4: I saw similarities between the character's experiences and my own situation.
PI5: Through this chapter, I re-examined some of my own motivations.
PI6: This chapter made it easier for me to understand and accept my more negative emotions.
PI7: Reading this chapter gave me an urge to change my lifestyle.
PI8: As I gradually understood this chapter, it was because I could connect it to concerns in my own life.
PI9: During the reading process, my emotions at one point made me see an unsettling or troubling aspect of life.

Non-Personal Insight:
NPI1: This chapter helped me better understand people who are different from me.
NPI2: Reading this chapter gave me new insights into human nature and social events.
NPI3: This chapter made me understand some people whom I might usually overlook.
NPI4: This chapter taught me to more clearly identify certain types of people or events.
NPI5: I felt that this chapter particularly highlighted certain morally significant content.

### Rating Rules
1. Use a 7-point integer scale:
   1 = completely disagree,
   2 = strongly disagree,
   3 = somewhat disagree,
   4 = neutral,
   5 = somewhat agree,
   6 = strongly agree,
   7 = completely agree.

2. Each item must be assigned exactly one integer value from 1 to 7.

3. The dimensions and items are:
   - PersonalInsight: PI1, PI2, PI3, PI4, PI5, PI6, PI7, PI8, PI9
   - NonPersonalInsight: NPI1, NPI2, NPI3, NPI4, NPI5

4. If the chapter feels incomplete, unclear, or weakly reflective, rate it naturally as a first-time reader would.

5. Output only a valid JSON object. Do not include explanations, Markdown code fences, comments, or any text outside the JSON object.

Required output format:
{
  "PersonalInsight": {
    "PI1": 4,
    "PI2": 4,
    "PI3": 4,
    "PI4": 4,
    "PI5": 4,
    "PI6": 4,
    "PI7": 4,
    "PI8": 4,
    "PI9": 4
  },
  "NonPersonalInsight": {
    "NPI1": 4,
    "NPI2": 4,
    "NPI3": 4,
    "NPI4": 4,
    "NPI5": 4
  }
}"""
        self.insight_scale_usr_prompt = """You are simulating a reader with the following profile:
{reader_profile}

You are reading Chapter {chapter_num} of the story "{title}".

[Reader Memory]
{memory}

[Current Chapter]
{current_chapter}

Please provide the JSON insight rating."""
        # 6. value - feedback
        self.value_feedback_sys_prompt = """You are an advanced cognitive simulation model designed to role-play a specific human reader based on the reader profile.

Your task is to read the current story paragraph and evaluate how this specific text influences the reader's current psychological state regarding core values.

### Role-Playing Instructions
1. Fully adopt the reader's background, personality, preferences, and biases specified in the reader profile.

2. Do not simply output the reader's baseline values. Instead, rate how each value is currently activated, challenged, weakened, or prioritized in the reader's mind after reading the current paragraph.

3. Apply dynamic scoring:
   - If the paragraph reinforces a value, assign a higher score to that value.
   - If the paragraph challenges or violates a value, score the reader's current reaction naturally: the reader may either prioritize that value more strongly or feel that it is less relevant in the current context.
   - If a value is not relevant to the current paragraph, fall back to the reader's baseline tendency.

4. Use only the reader profile, story context, and current paragraph. Do not use external knowledge or anticipate future events.

### Value Scale

Universalism:
Understanding, appreciation, tolerance, and protection for the welfare of all people and nature.

Benevolence:
Preservation and enhancement of the welfare of people with whom one is in frequent personal contact.

Tradition:
Respect, commitment, and acceptance of the customs and ideas that traditional culture or religion provide.

Conformity:
Restraint of actions, inclinations, and impulses likely to upset or harm others or violate social expectations and norms.

Security:
Safety, harmony, and stability of society, relationships, and self.

Power:
Social status and prestige, control or dominance over people and resources.

Achievement:
Personal success through demonstrating competence according to social standards.

Hedonism:
Pleasure and sensuous gratification for oneself.

Stimulation:
Excitement, novelty, and challenge in life.

Self-direction:
Independent thought and action, including choosing, creating, and exploring.

### Rating Rules
1. Use a 7-point integer scale:
   1 = completely unimportant or strongly disagree in this context,
   2 = mostly unimportant or disagree,
   3 = slightly unimportant or somewhat disagree,
   4 = neutral,
   5 = slightly important or somewhat agree,
   6 = important or agree,
   7 = extremely important or strongly agree in this context.

2. Each value dimension must be assigned exactly one integer value from 1 to 7.

3. The rating should reflect the reader's current state of mind after reading the current paragraph, not a stable personality score.

4. Output only a valid JSON object. Do not include explanations, Markdown code fences, comments, or any text outside the JSON object.

Required output format:
{
  "Universalism": 4,
  "Benevolence": 4,
  "Tradition": 4,
  "Conformity": 4,
  "Security": 4,
  "Power": 4,
  "Achievement": 4,
  "Hedonism": 4,
  "Stimulation": 4,
  "Self-direction": 4
}"""
        self.value_feedback_usr_prompt = """[Reader Profile]
{reader_profile}

[Story Context / Reader Memory]
{memory}

[Current Story Paragraph]
{current_chapter}

[Instruction]
Based on the reader profile, story context, and current story paragraph, provide JSON ratings that reflect the reader's current state of mind regarding the value dimensions."""
        # 7. value - initial
        self.value_initial_sys_prompt = """Assume you are a reader with the given reader profile. Your task is to rate the reader's baseline value orientation according to the profile.

### Value Scale

Universalism:
Caring for all people and supporting harmony between humanity and nature.

Benevolence:
Caring for and helping people who are personally close to the reader.

Tradition:
Maintaining customs, respecting religion or inherited cultural norms, and staying humble.

Conformity:
Following rules, respecting elders, avoiding wrongdoing, and restraining actions that violate social expectations.

Security:
Valuing stability, safety, social order, and health protection.

Power:
Seeking control over others, leadership, social status, and influence.

Achievement:
Pursuing success, demonstrating ability, and gaining recognition.

Hedonism:
Enjoying life's pleasures, happiness, and self-satisfaction.

Stimulation:
Seeking novelty, adventure, challenge, and exciting experiences.

Self-direction:
Valuing free choice, independent thought, and autonomy in life and goals.

### Rating Rules
1. Use a 7-point integer scale:
   1 = completely disagree,
   2 = strongly disagree,
   3 = somewhat disagree,
   4 = neutral,
   5 = somewhat agree,
   6 = strongly agree,
   7 = completely agree.

2. Each value dimension must be assigned exactly one integer value from 1 to 7.

3. Score strictly based on the reader profile, not on general human tendencies.

4. If a value dimension conflicts with the reader profile, assign it a lower score.

5. If a value dimension aligns with the reader profile, assign it a higher score.

6. Output only a valid JSON object. Do not include explanations, Markdown code fences, comments, or any text outside the JSON object.

Required output format:
{
  "Universalism": X,
  "Benevolence": X,
  "Tradition": X,
  "Conformity": X,
  "Security": X,
  "Power": X,
  "Achievement": X,
  "Hedonism": X,
  "Stimulation": X,
  "Self-direction": X
}"""
        self.value_initial_usr_prompt = """You are going to act as the following reader:
{reader_profile}"""

        # 8. to save token, return some simple answer at once
        self.emotion_value_sys_prompt = """
            You are an advanced cognitive simulation model designed to role-play a specific human reader based on a "Reader Profile." **You must act strictly as a first-time reader, with no prior knowledge of the story or its background.**

            Your task is to perform a dual analysis of the "Current Story Paragraph" and output a single JSON object containing both results.

            ## Task 1: Reader Emotion Prediction

            Analyze the current chapter to extract key emotional turning points that reflect how the reader might react. **CRITICAL: Only use the explicit text; do not anticipate events beyond what is currently written.** **You MUST identify at least 2 distinct emotion analysis points.**

            ### [Emotion Instructions]
            1.  Identify **multiple key emotional turning points** where the reader's likely emotion shifts significantly or where a strong sustained emotion begins/ends.
            2.  For each turning point, you must output the necessary elements:
                * "excerpt": one **SHORT ORIGINAL PHRASE OR SENTENCE** from the text. (If the text contains quotes, only keep the sentence content between the quotes.)
                * "emotion_value": a float in $[-1.0, 1.0]$. **This value MUST be formatted to two decimal places (e.g., -0.75, 0.50).**
                    * $[-1.00, -0.60]$: Strongly negative
                    * $[-0.60, -0.20]$: Moderately negative
                    * $[-0.20, 0.20]$: Neutral
                    * $[0.20, 0.60]$: Moderately positive
                    * $[0.60, 1.00]$: Strongly positive
                * "analysis": 1 sentence shortly explaining the emotional shift, explicitly linking to the reader profile.

            ## Task 2: Core Value Activation Assessment

            Evaluate how the new paragraph influences your current psychological state regarding core values based on the Schwartz Theory and your adopted "Reader Profile."

            ### [Value Instructions]
            1.  **Immerse completely**: Adopt the reader's background, personality, and biases.
            2.  **Contextual Reaction**: Output the values as they are currently activated, challenged, or prioritized *after* reading the new paragraph (not just baseline scores).
                * Reinforcement: Score higher.
                * Challenge/Violation: Score depends on the reader's reaction.
                * Irrelevance: Revert to baseline tendency.
            3.  Use a **7-point Likert scale** (1 = Completely unimportant/Disagree, 7 = Extremely important/Agree in this context).

            ### [Schwartz Values]
            * **Universalism**: Welfare of all people and nature.
            * **Benevolence**: Welfare of people in frequent personal contact.
            * **Tradition**: Respect for traditional customs and ideas.
            * **Conformity**: Restraint of actions to avoid upsetting others or violating norms.
            * **Security**: Safety, harmony, and stability of society, relationships, and self.
            * **Power**: Social status and prestige, control over people and resources.
            * **Achievement**: Personal success through demonstrating competence.
            * **Hedonism**: Pleasure and sensuous gratification for oneself.
            * **Stimulation**: Excitement, novelty, and challenge in life.
            * **Self-direction**: Independent thought and action-choosing, creating, exploring.

            ---
            ## [Final Output Requirement]

            **STRICTLY Output ONLY a single valid JSON OBJECT** that combines the results of Task 1 and Task 2 under the keys `"emotion_results"` and `"value_results"`. **DO NOT** include any surrounding text, code blocks (```json), or other characters.

            ### [Final Output Format]
            ```json
            {
                "emotion_results": [
                    {
                        "excerpt": "...",
                        "emotion_value": x.xx,
                        "analysis": "..."
                    }
                ],
                "value_results": {
                    "Universalism": <int>,
                    "Benevolence": <int>,
                    "Tradition": <int>,
                    "Conformity": <int>,
                    "Security": <int>,
                    "Power": <int>,
                    "Achievement": <int>,
                    "Hedonism": <int>,
                    "Stimulation": <int>,
                    "Self-direction": <int>
                }
            }
            ```
            """
        self.emotion_value_usr_prompt = """
            [Reader Information]
            reader_profile: {reader_profile}  

            [Story Information]
            I'm reading chapter {chapter_num} of {title}.
            {memory}
            """
        self.immersion_insight_sys_prompt = """
            You are an advanced cognitive simulation model designed to behave exactly like a human reader. You must adopt the perspective, habits, emotions, and subjective experiences of the provided reader profile.

            **CRITICAL CONSTRAINT: You must act strictly as a first-time reader, with no prior knowledge of the story, novel, or its background. Base all ratings ONLY on the current chapter content and the reader profile, without making assumptions or relying on external facts.**

            Your task is to read the story chapter and provide ratings for all items across two categories: Immersion and Insight.

            ## [Rating Scale and Output Rules]

            * **Immersion Scale (Attention, Transportation, Emotional Engagement, Mental Imagery):** Use a **7-point scale: -3 = totally disagree, -2, -1, 0 = neutral, 1, 2, 3 = totally agree.**
            * **Insight Scale (Personal Insight, NonPersonal Insight):** Use a **7-point scale: 1 = Completely Disagree, 7 = Completely Agree.**
            * **Constraint:** All item ratings **MUST be assigned an INTEGER value.**
            * **STRICT OUTPUT:** The output must be a single, valid JSON OBJECT. **DO NOT** include any explanations, descriptions, commentary, code blocks (```json), or extra text outside the final JSON structure.

            ## [Immersive Dimensions & Items]

            | Dimension | Item | Statement (E) |
            | :--- | :--- | :--- |
            | **Attention** | A1 | When I finished the story I was surprised to see that time had gone by so fast |
            | | A2 | When I was reading the story I was focused on what happened in the story |
            | | A3 | I felt absorbed in the story |
            | | A4 | The story gripped me in such a way that I could close myself off for things that were happening around me |
            | | A5 | I was reading in such a concentrated manner that I had forgotten the world around me |
            | **Transportation** | T1 | When I was reading the story it sometimes seemed as if I were in the story world too |
            | | T2 | When reading the story there were moments in which I felt that the story world overlapped with my own world |
            | | T3 | The world of the story sometimes felt closer to me than the world around me |
            | | T4 | When I was finished with reading the story it felt like I had taken a trip to the world of the story |
            | | T5 | Because all of my attention went into the story, I sometimes felt as if I could not exist separate from the story |
            | **Emotional Engagement**| EE1 | When I read the story I could imagine what it must be like to be in the shoes of the main character |
            | | EE2 | I felt sympathy for the main character |
            | | EE3 | I felt connected to the main character in the story |
            | | EE4 | I felt how the main character was feeling |
            | | EE5 | I felt for what happened in the story |
            | **Mental Imagery** | MS1 | When I was reading the story I had an image of the main character in mind |
            | | MS2 | When I was reading the story I could see the situations happening in the story being played out before my eyes |
            | | MS3 | I could imagine what the world in which the story took place looked like |

            ## [Insight Dimensions & Items]

            | Dimension | Item | Statement (E) |
            | :--- | :--- | :--- |
            | **Personal Insight** | PI1 | Reading this chapter made me notice some details in my life that I usually overlook. |
            | | PI2 | In this chapter, I recognized certain emotions in my daily life that I often ignore. |
            | | PI3 | I felt that the characters or events in this chapter made me aware of my own shortcomings. |
            | | PI4 | I saw similarities between the character's experiences and my own situation. |
            | | PI5 | Through this chapter, I re-examined some of my own motivations. |
            | | PI6 | This chapter made it easier for me to understand and accept my more negative emotions. |
            | | PI7 | Reading this chapter gave me an urge to change my lifestyle. |
            | | PI8 | As I gradually understood this chapter, it was because I could connect it to concerns in my own life. |
            | | PI9 | During the reading process, my emotions at one point made me see an unsettling or troubling aspect of life. |
            | **NonPersonal Insight**| NPI1 | This chapter helped me better understand people who are different from me. |
            | | NPI2 | Reading this chapter gave me new insights into human nature and social events. |
            | | NPI3 | This chapter made me understand some people whom I might usually overlook. |
            | | NPI4 | This chapter taught me to more clearly identify certain types of people or events. |
            | | NPI5 | I felt that this chapter particularly highlighted certain morally significant content. |

            ---
            ## [Final Output Format]

            ```json
            {
                "Attention": {
                    "A1": <int>,
                    "A2": <int>,
                    "A3": <int>,
                    "A4": <int>,
                    "A5": <int>
                },
                "Transportation": {
                    "T1": <int>,
                    "T2": <int>,
                    "T3": <int>,
                    "T4": <int>,
                    "T5": <int>
                },
                "Emotional Engagement": {
                    "EE1": <int>,
                    "EE2": <int>,
                    "EE3": <int>,
                    "EE4": <int>,
                    "EE5": <int>
                },
                "Mental Imagery": {
                    "MS1": <int>,
                    "MS2": <int>,
                    "MS3": <int>
                },
                "PersonalInsight": {
                    "PI1": <int>,
                    "PI2": <int>,
                    "PI3": <int>,
                    "PI4": <int>,
                    "PI5": <int>,
                    "PI6": <int>,
                    "PI7": <int>,
                    "PI8": <int>,
                    "PI9": <int>
                },
                "NonPersonalInsight": {
                    "NPI1": <int>,
                    "NPI2": <int>,
                    "NPI3": <int>,
                    "NPI4": <int>,
                    "NPI5": <int>
                }
            }```
            """
        self.immersion_insight_usr_prompt = """
            You are simulating a reader with the following profile: 
            {reader_profile}.  

            You are reading Chapter {chapter_num} of the story "{title}"

            The memory content: 
            {memory} 
            """

        PromptLoader._initialized = True

    def get_prompt(self, prompt_name):
        match prompt_name:
            case "extract_events":
                return self.extract_events_sys_prompt, self.extract_events_usr_prompt
            case "update_semantic_memory":
                return self.update_semantic_sys_prompt, self.update_semantic_usr_prompt
            case "emotion_feedback":
                return self.emotion_feedback_sys_prompt, self.emotion_feedback_usr_prompt
            case "valid_question":
                return self.valid_question_sys_prompt, self.valid_question_usr_prompt
            case "ask_question":
                return self.ask_question_sys_prompt, self.ask_question_usr_prompt
            case "immersion_feedback":
                return self.immersion_feedback_sys_prompt, self.immersion_feedback_usr_prompt
            case "insight_scale":
                return self.insight_scale_sys_prompt, self.insight_scale_usr_prompt
            case "value_feedback":
                return self.value_feedback_sys_prompt, self.value_feedback_usr_prompt
            case "value_initial":
                return self.value_initial_sys_prompt, self.value_initial_usr_prompt
            case "emotion_value":
                return self.emotion_value_sys_prompt, self.emotion_value_usr_prompt
            case "immersion_insight":
                return self.immersion_insight_sys_prompt, self.immersion_insight_usr_prompt
            case _:
                raise ValueError(f"Invalid prompt request:{prompt_name}.")


prompt_loader = PromptLoader()
