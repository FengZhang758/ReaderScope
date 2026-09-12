import asyncio

from online_writing.agent.reader_response_controller_writer import ReaderResponseControllerWriter
from online_writing.config.logging_config import configure_logging


async def main():
    audience_response_controller_writer = ReaderResponseControllerWriter()
    await audience_response_controller_writer.generate_reader_response_controlled_story()


if __name__ == "__main__":
    configure_logging(force=True)
    asyncio.run(main())
