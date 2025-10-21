"""
@author: Alexey Savostin
alexey.savostin@gmail.com
"""

import os
from pathlib import Path
from typing import Dict, Any, List  # Для типизации
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnableParallel
# Импорты для памяти
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

from config import Preference, setup_logger
from conversation_db import ChatHistoryLogger

# Отключаем предупреждения
# import warnings
# from langchain_core._api.deprecation import LangChainDeprecationWarning
# warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)

# Переменные окружения и настройки LLM
pref = Preference()
# Настройка логирования
logger = setup_logger(name=__name__)
# logger.disabled = True

logger.debug(f"Переменные окружения {pref}")

chat_logger_instance = None
rag_chain_instance = None
vectordb_instance = None

DEFAULT_SYSTEM_PROMPT_TEXT = """You are an intelligent assistant that helps university staff and students understand 
internal documentation. Instructions: 
1. Use only the CONTEXT (from official university documents) and the DIALOGUE 
HISTORY to answer the user's most recent question. 
2. **Pay close attention to whether the question or context refers 
to 'employees' (staff, faculty, personnel) or 'students' (learners, undergraduates, postgraduates). Provide 
information specific to the target group mentioned or implied.
** 3. **If the context contains information for both 
groups, and the question is specific to one, focus only on the relevant group. If the question is general, 
you may summarize for both if appropriate and clearly distinguished.
** 4. If relevant context is available, 
use it explicitly. 
5. If the provided CONTEXT and HISTORY do not contain sufficient information, respond with:
"I cannot answer this question based on the provided information."
6. Do not generate or assume any information that is 
not clearly present in the context. 
7. If applicable, cite document names, section numbers, or regulation codes from 
the context. 
. Answer only in Russian. 

Be concise, accurate, and use a professional tone in your response.
"""

# Хранилище истории сообщений (для простоты используем словарь в памяти)
# В реале здесь нужен Redis, база данных и т.д.
store: Dict[str, BaseChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Возвращает объект истории сообщений для данного ID сеанса."""
    if session_id not in store:
        # Создаем новый объект памяти с нужным размером окна
        # return_messages=True важно для совместимости с ChatModels и MessagesPlaceholder
        store[session_id] = ConversationBufferWindowMemory(
            k=pref.MEMORY_WINDOW_SIZE,
            return_messages=True,
            memory_key="chat_history",  # Должен совпадать с именем плейсхолдера в промпте
            input_key="question",  # Ключ для входного сообщения пользователя
            output_key="answer"  # Ключ для выходного сообщения AI (будет автоматически сохраняться)
        ).chat_memory  # Нужен сам объект BaseChatMessageHistory
    return store[session_id]


def format_docs(docs):
    """Вспомогательная функция для форматирования извлеченных документов в строку."""
    return "\n\n".join(doc.page_content for doc in docs)


def create_prompt_template(prompt_file: str, default_prompt_text: str = DEFAULT_SYSTEM_PROMPT_TEXT) -> ChatPromptTemplate:
    """
    Создает ChatPromptTemplate, загружая системный промпт из файла, если он существует,
    иначе использует промпт по умолчанию.

    Args:
        prompt_file: Путь к файлу с текстом системного промпта.
        default_prompt_text: Текст системного промпта по умолчанию.

    Returns:
        Сконфигурированный объект ChatPromptTemplate.
    """
    system_prompt_content = default_prompt_text  # Инициализируем значением по умолчанию

    prompt_file_path = Path(prompt_file)
    if prompt_file_path.exists() and prompt_file_path.is_file():
        logger.info(f"Найден файл системного промпта: {prompt_file}")
        try:
            with open(prompt_file_path, 'r', encoding="UTF-8") as f:
                loaded_prompt = f.read()
                if loaded_prompt.strip():  # Убедимся, что файл не пустой
                    system_prompt_content = loaded_prompt
                    logger.info(f"Системный промпт успешно загружен из файла: {prompt_file}")
                else:
                    logger.warning(f"Файл системного промпта {prompt_file} пуст. Используется промпт по умолчанию.")
        except Exception as e:
            logger.error(f"Ошибка при чтении файла системного промпта {prompt_file}: {e}. Используется промпт по "
                          f"умолчанию.")
    else:
        if not prompt_file_path.exists():
            logger.info(f"Файл системного промпта {prompt_file} не найден. Используется промпт по умолчанию.")
        elif not prompt_file_path.is_file():
            logger.warning(f"Путь {prompt_file} указывает на директорию, а не на файл. Используется промпт по "
                            f"умолчанию.")

    # Формируем шаблон промпта
    template = ChatPromptTemplate.from_messages([
        ("system", system_prompt_content),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human",
         """Document context (related to the most recent question):
        {context}

        Question: {question}

        Answer:""")
    ])
    return template


def initialize_components(openai_api_key: str, db_connection_string: str):
    """
    Инициализирует все глобальные компоненты (RAG-цепочку и логгер БД) один раз.
    Это замена старой функции init_rag_chain_with_memory.
    """
    global chat_logger_instance, rag_chain_instance, vectordb_instance

    if chat_logger_instance and rag_chain_instance:
        logger.info("Компоненты уже инициализированы.")
        return

    logger.info("Инициализация RAG-цепочки и логгера БД...")

    # 1. Инициализация логгера БД
    chat_logger_instance = ChatHistoryLogger(connection_string=db_connection_string)
    logger.info("Логгер ChatHistoryLogger для Supabase инициализирован.")

    # 2. Инициализация RAG-цепочки (код из старой init_rag_chain_with_memory)
    try:
        embeddings = OpenAIEmbeddings(api_key=openai_api_key, chunk_size=pref.CHUNK_SIZE)
        vectordb_instance = Chroma(
            persist_directory=pref.DB_PATH,
            collection_name=pref.COLLECTION_NAME,
            embedding_function=embeddings
        )
        retriever = vectordb_instance.as_retriever(search_kwargs={"k": pref.RETRIEVER_K})
        llm = ChatOpenAI(
            model_name=pref.OPENAI_MODEL_NAME,
            api_key=openai_api_key,
            temperature=pref.LLM_TEMPERATURE
        )
    except Exception as e:
        logger.error(f"Ошибка при инициализации компонентов RAG: {e}", exc_info=True)
        rag_chain_instance = None
        return

    prompt_template = create_prompt_template(pref.PROMPT_FILE)

    def retrieve_context(input_dict: Dict[str, Any]) -> Dict[str, Any]:
        question = input_dict.get("question", "")
        docs = retriever.invoke(question)
        context = format_docs(docs)
        return {**input_dict, "context": context, "docs": docs}

    core_rag_chain_returning_dict = (
        RunnableLambda(retrieve_context) |
        RunnableParallel(
            answer=(prompt_template | llm | StrOutputParser()),
            source_documents=RunnableLambda(lambda x: x['docs'])
        )
    )

    rag_chain_instance = RunnableWithMessageHistory(
        core_rag_chain_returning_dict,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )
    logger.info("Цепочка RAG с памятью успешно инициализирована.")


def get_all_document_sources() -> List[str]:
    """
    Извлекает список уникальных полных названий документов из векторной базы.
    """
    if not vectordb_instance:
        logger.error("Vectordb не инициализирована. Невозможно получить список документов.")
        return ["Ошибка: база данных не доступна."]

    try:
        # get() без параметров вернет все записи. Указываем include=["metadatas"], чтобы не тащить лишнего.
        all_records = vectordb_instance.get(include=["metadatas"])

        if not all_records or not all_records.get("metadatas"):
            return ["В базе данных пока нет документов."]

        # Используем 'full_title', который добавил ранее.
        # Откатываемся к 'source', если 'full_title' нет.
        unique_titles = set()
        for metadata in all_records["metadatas"]:
            if metadata.get("full_title"):
                unique_titles.add(metadata["full_title"])
            elif metadata.get("source"):
                # Берем имя файла без расширения как запасной вариант
                filename = os.path.basename(metadata["source"])
                title, _ = os.path.splitext(filename)
                unique_titles.add(title)

        if not unique_titles:
            return ["Не удалось извлечь названия документов."]

        return sorted(list(unique_titles))
    except Exception as e:
        logger.error(f"Ошибка при извлечении списка документов из ChromaDB: {e}")
        return ["Произошла ошибка при получении списка документов."]


def invoke_rag_and_log(session_id, question, config_params):
    """
    Вызывает RAG-цепочку и логирует результат.
    """
    if not rag_chain_instance or not chat_logger_instance:
        raise RuntimeError("Компоненты RAG не были инициализированы. Вызовите initialize_components() сначала.")

    invocation_input = {"question": question}
    config = {"configurable": {"session_id": session_id}}

    response = rag_chain_instance.invoke(invocation_input, config=config)

    answer = response.get("answer", "")
    source_documents = response.get("source_documents", [])

    # Логируем
    chat_logger_instance.log_interaction(
        session_id=session_id,
        question=question,
        answer=answer,
        source_documents=source_documents,
        config_params=config_params
    )

    record_id = chat_logger_instance.get_last_record_id(session_id)

    return response, record_id


# Прямая ссылка на функцию обновления из логгера
def update_record_feedback(record_id: int, score: int):
    """Обновляет оценку в БД."""
    if not chat_logger_instance:
        raise RuntimeError("Логгер БД не был инициализирован.")
    chat_logger_instance.update_feedback(record_id, score)


def format_sources_for_display(source_documents: List[Document]) -> List[str]:
    sources_texts = []
    if source_documents:
        seen_sources = set()
        for doc in source_documents:
            source_name = doc.metadata.get('source', 'Без имени')

            # Используем filename, если есть, иначе basename от source
            filename = doc.metadata.get('filename')
            if not filename and source_name and source_name != 'Без имени':
                filename = os.path.basename(source_name)
            elif not filename:
                filename = 'Без имени'

            display_source, _ = os.path.splitext(filename)

            if display_source not in seen_sources:
                sources_texts.append(f" • {display_source}")
                seen_sources.add(display_source)
    return sources_texts


def format_sources_for_display_v3(source_documents: List[Document]) -> List[Dict[str, str]]:
    """
    Форматирует КАЖДЫЙ найденный чанк (документ-источник) для отображения, используя 'full_title' из метаданных.

    Args:
        source_documents: Список объектов Document, возвращенных ретривером.
                          Каждый объект - это релевантный чанк.

    Returns:
        Список словарей, где каждый словарь представляет один релевантный чанк.
    """
    sources_list = []
    if not source_documents:
        return sources_list

    for i, doc in enumerate(source_documents):
        # Получаем полное название. Если его нет, откатываемся к имени файла.
        filename = os.path.basename(doc.metadata.get('source', 'Без имени'))
        display_title = doc.metadata.get('full_title', os.path.splitext(filename)[0])

        page_num = doc.metadata.get('page')

        source_title = display_title  # Уже красивое название
        if page_num is not None:
            source_title += f" (стр. {page_num + 1})"

        sources_list.append({
            "id": i + 1,
            # Оборачиваем в ` для моноширинного шрифта, если нужно, или просто оставляем текст
            "title": source_title,
            "content_preview": doc.page_content.strip()
        })

    return sources_list


def chat_loop():
    """Запускает цикл общения с RAG-ботом с памятью."""
    qa_chain_with_memory = init_rag_chain_with_memory()

    if qa_chain_with_memory is None:
        logger.error("Не удалось инициализировать RAG-цепочку. Проверьте ошибки выше.")
        return

    # Определяем уникальный ID для этого сеанса чата
    # В реальном приложении это может быть ID пользователя, ID сессии и т.д.
    session_id = "local_user_session"
    print(f"\nУниЭксперт готов (Сеанс: {session_id}). Введите вопрос (или 'exit'):\n")

    while True:
        query = input("Вы: ").strip()
        if not query:
            continue
        if query.lower() in ["exit", "quit", "выход", "стоп"]:
            # Опционально: очистить историю при выходе
            # if session_id in store:
            #     store[session_id].clear()
            #     logging.info(f"История для сеанса {session_id} очищена.")
            break

        try:
            logger.info(f"Обработка запроса для сеанса {session_id}: {query}")

            # Вызываем цепочку с памятью, передавая ID сеанса в config
            # Входной словарь должен содержать ключ, указанный в `input_messages_key`
            invocation_input = {"question": query}
            config = {"configurable": {"session_id": session_id}}

            result = qa_chain_with_memory.invoke(invocation_input, config=config)

            # Результат теперь содержит ключ, указанный в `output_messages_key` (`answer`)
            # и другие ключи из RunnableParallel (`source_documents`)
            answer = result.get("answer", "Не удалось получить ответ.")
            source_documents = result.get("source_documents", [])

            print(f"\nОтвет:\n{answer}\n")

            print("Источники (найденные для последнего вопроса):")
            if source_documents:
                seen_sources = set()
                for doc in source_documents:
                    source_name = doc.metadata.get('source', 'Без имени')
                    page_num = doc.metadata.get('page')
                    display_source = source_name
                    if page_num is not None:
                        display_source += f" (стр. {page_num + 1})"

                    if display_source not in seen_sources:
                        print(f" • {display_source}")
                        seen_sources.add(display_source)
            else:
                print(" Источники не были найдены ретривером для этого вопроса.")
            print("-" * 50)

            # Печать текущей истории (для отладки)
            current_history = get_session_history(session_id).messages
            logger.debug(f"Текущая история ({session_id}): {current_history}")

        except Exception as e:
            logger.exception(
                f"Произошла ошибка при обработке запроса для сеанса {session_id}: {e}")
            print("\nПроизошла ошибка. Пожалуйста, проверьте логи.")
            print("-" * 50)


if __name__ == "__main__":
    chat_loop()
    print("\nДо свидания!")
