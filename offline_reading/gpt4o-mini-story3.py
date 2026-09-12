import asyncio

from loguru import logger

from offline_reading.reading.reading_extractor import ReadingExtractor


async def retry_task(coro_factory, coro_instance, max_retries=3):
    task_name = (
        f"{coro_instance.reader_id}_story{coro_instance.story_id}_{coro_instance.model_type}"
    )

    total_attempts = max_retries + 1

    for attempt in range(1, total_attempts + 1):
        coro = coro_factory()
        try:
            logger.debug(
                "Reader task attempt started: task={}, attempt={}/{}",
                task_name,
                attempt,
                total_attempts,
            )
            result = await coro
            logger.info(
                "Reader task completed: task={}, attempt={}/{}",
                task_name,
                attempt,
                total_attempts,
            )
            return result
        except Exception as e:
            if attempt < total_attempts:
                logger.warning(
                    "Reader task attempt failed: task={}, attempt={}/{}: {}",
                    task_name,
                    attempt,
                    total_attempts,
                    e,
                )
            else:
                logger.exception(
                    "Reader task failed after all attempts: task={}, attempts={}",
                    task_name,
                    total_attempts,
                )


async def main():
    llm_model = "gpt-4o-mini"
    reading_extractors = [
        ReadingExtractor(
            model_type=llm_model,
            reader_id=reader_id,
            story_id=3,  # the story to read
        )
        # Select readers to read
        for reader_id in [
            2,
            4,
            9,
            16,
            17,
            22,
            26,
            48,
            50,
            54,
            55,
            56,
            57,
            65,
            70,
            72,
            77,
            86,
            91,
            92,
        ]
    ]

    tasks = [
        retry_task(
            lambda instance=reading_extractors_instance: instance.reading(),
            reading_extractors_instance,
        )
        for reading_extractors_instance in reading_extractors
    ]
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(main())
