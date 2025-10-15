"""
@author: Alexey Savostin
alexey.savostin@gmail.com
"""

import os
import sys
from pathlib import Path
from dataclasses import dataclass
import logging
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
PROMPTS_DIR = BASE_DIR / "prompts"
SOURCE_DOCS_DIR = BASE_DIR / "source_documents"


@dataclass(slots=True)
class Preference:
    """
    Централизованный класс для хранения всех конфигурационных параметров.
    Загружает значения из переменных окружения с разумными значениями по умолчанию.
    """
    # --- Пути (теперь абсолютные и надежные) ---
    # Путь к директории с исходными MD-файлами
    DOCS_SOURCE_DIR: str = str(SOURCE_DOCS_DIR)
    # Путь к директории для векторной базы данных
    DB_PATH: str = str(DATA_DIR / os.getenv("DB_DIRNAME", "vector_db"))
    # Путь к файлу базы данных с логами диалогов
    CONVERSATION_DB_PATH: str = str(DATA_DIR / os.getenv("DB_LOG_FILENAME", "chat_logs.db"))
    # Путь к файлу с хэшами обработанных документов
    HASH_FILE: str = str(DATA_DIR / os.getenv("HASH_FILENAME", "openai_hashes.json"))
    # Путь к файлу с системным промптом
    PROMPT_FILE: str = str(PROMPTS_DIR / os.getenv("PROMPT_FILENAME", "system_prompt.txt"))
    # Путь к файлу с названиями документов
    TITLES_FILE: str = str(BASE_DIR / os.getenv("TITLES_FILENAME", "document_titles.json"))

    # --- Настройки RAG ---
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "openai_embeddings_v2")
    OPENAI_MODEL_NAME: str = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", 0.1))

    # --- Настройки ретривера и чанкинга ---
    RETRIEVER_K: int = int(os.getenv("RETRIEVER_K", 5))
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 150))

    # --- Настройки памяти ---
    MEMORY_WINDOW_SIZE: int = int(os.getenv("MEMORY_WINDOW_SIZE", 4))

    def __post_init__(self):
        Path(self.DB_PATH).mkdir(parents=True, exist_ok=True)
        Path(self.CONVERSATION_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path(self.HASH_FILE).parent.mkdir(parents=True, exist_ok=True)


def setup_logger(name: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    """
    Настраивает логгер с выводом в файл и консоль.

    :param name: имя логгера (None = корневой логгер)
    :param level: уровень логирования (DEBUG, INFO, и т.д.)
    :return: настроенный логгер
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.hasHandlers():
        logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger




















