"""
@author: Alexey Savostin
alexey.savostin@gmail.com
"""

import psycopg2
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
from config import setup_logger


# Настройка логирования
logger = setup_logger(name=__name__)
# logger.disabled = True


class ChatHistoryLogger:
    def __init__(self, connection_string: str):
        """
        Инициализирует логгер чата, используя строку подключения к PostgreSQL.

        Args:
            connection_string: Строка для подключения к базе данных (из st.secrets).
        """
        self.connection_string = connection_string
        # Мы не создаем таблицу здесь, так как она уже создана через UI Supabase.

    def _get_connection(self):
        """Открывает новое соединение с базой данных."""
        try:
            conn = psycopg2.connect(self.connection_string)
            return conn
        except psycopg2.OperationalError as e:
            logger.error(f"Ошибка подключения к базе данных PostgreSQL: {e}")
            return None

    def log_interaction(self,
                        session_id: str,
                        question: str,
                        answer: str,
                        source_documents: List[Any],
                        config_params: Dict[str, Any]):
        """
        Записывает один обмен (вопрос-ответ) в базу данных.
        """
        conn = self._get_connection()
        if not conn:
            logger.error("Невозможно записать лог: нет соединения с базой данных.")
            return

        # Форматируем источники для сохранения в JSONB
        sources_list_for_db = [doc.metadata for doc in source_documents]
        sources_json = json.dumps(sources_list_for_db, ensure_ascii=False)

        # SQL-запрос для PostgreSQL использует %s в качестве плейсхолдеров
        insert_sql = """
        INSERT INTO chat_history (session_id, created_at, user_question, model_answer, retrieved_sources, 
                                  model_name, retriever_k, llm_temperature, username)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
        """

        try:
            with conn.cursor() as cursor:
                cursor.execute(insert_sql, (
                    session_id,
                    datetime.now(),  # created_at также установится по default now()
                    question,
                    answer,
                    sources_json,
                    config_params.get("model_name"),
                    config_params.get("retriever_k"),
                    config_params.get("llm_temperature"),
                    config_params.get("username")  # Добавили поле username
                ))
            conn.commit()
            logger.debug(f"Запись для сессии {session_id} успешно добавлена в базу данных.")
        except psycopg2.Error as e:
            logger.error(f"Ошибка при вставке записи в базу данных: {e}")
            conn.rollback()
        finally:
            if conn:
                conn.close()

    def update_feedback(self, record_id: int, feedback_score: int):
        """
        Обновляет оценку (feedback_score) для конкретной записи в базе данных.
        """
        conn = self._get_connection()
        if not conn:
            logger.error("Невозможно обновить оценку: нет соединения с базой данных.")
            return

        update_sql = "UPDATE chat_history SET feedback_score = %s WHERE id = %s;"

        try:
            with conn.cursor() as cursor:
                cursor.execute(update_sql, (feedback_score, record_id))
            conn.commit()
            logger.debug(f"Оценка для записи с ID {record_id} обновлена на {feedback_score}.")
        except psycopg2.Error as e:
            logger.error(f"Ошибка при обновлении оценки для записи ID {record_id}: {e}")
            conn.rollback()
        finally:
            if conn:
                conn.close()

    def get_last_record_id(self, session_id: str) -> Optional[int]:
        """
        Получает ID последней записи для данной сессии.
        """
        conn = self._get_connection()
        if not conn:
            return None

        select_sql = "SELECT id FROM chat_history WHERE session_id = %s ORDER BY created_at DESC LIMIT 1;"

        record_id = None
        try:
            with conn.cursor() as cursor:
                cursor.execute(select_sql, (session_id,))
                result = cursor.fetchone()
                if result:
                    record_id = result[0]
        except psycopg2.Error as e:
            logger.error(f"Ошибка при получении ID последней записи для сессии {session_id}: {e}")
        finally:
            if conn:
                conn.close()

        return record_id


if __name__ == "__main__":
    pass
