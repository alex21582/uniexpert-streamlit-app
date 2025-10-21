"""
@author: Alexey Savostin
alexey.savostin@gmail.com
"""

import streamlit as st
import re
import uuid  # Для генерации ID сессии
from rag_agent_logic import (
    initialize_components,  # функция инициализации
    format_sources_for_display_v3,
    invoke_rag_and_log,
    update_record_feedback,
    get_all_document_sources,
    pref
)
from config import setup_logger

logger = setup_logger(name=__name__)
# logger.disabled = True

# Поиск в запросе вывода списка документов
list_docs_pattern = re.compile(
    r"^(покажи|дай|выведи|отобрази|представь|какие|по\s*каким|весь|полный)?\s*(.*?)\s*("
    r"список|перечень|состав|перечисли|что\s+входит)?\s*(нормативн(ых|ые|ой)\s+)?(документ(ы|ов)?|положен("
    r"ия|ий)?|правил(а|)|приказ(ы|ов)?|актов?)\s*(в\s*(системе|базе|реестре|вуза|университета))?\s*\??$",
    re.IGNORECASE | re.UNICODE
)

st.set_page_config(page_title="Униэксперт", page_icon="static/page_icon.png",
                   initial_sidebar_state="collapsed", layout="wide")  # Настройка страницы

# --- Инициализация всех компонентов ---
if "components_initialized" not in st.session_state:
    st.session_state.components_initialized = False  # Инициализируем флаг

# Проверяем, нужно ли инициализировать
if not st.session_state.components_initialized:
    with st.spinner("Загрузка AI-агента... Пожалуйста, подождите."):
        logger.info("Streamlit: Первая инициализация компонентов...")

        openai_key = st.secrets.get("openai", {}).get("api_key")
        db_conn_str = st.secrets.get("supabase_db", {}).get("connection_string")

        if not openai_key or not db_conn_str:
            st.error("Ошибка конфигурации: Ключ OpenAI или строка подключения к БД не найдены в секретах.")
            logger.error("Один или несколько секретов отсутствуют.")
            st.stop()

        try:
            initialize_components(
                openai_api_key=openai_key,
                db_connection_string=db_conn_str
            )
            st.session_state.components_initialized = True
            logger.info("Streamlit: Компоненты успешно инициализированы.")
        except Exception as e:
            st.error("Произошла критическая ошибка при инициализации RAG-агента.")
            logger.error(f"Ошибка при вызове initialize_components: {e}", exc_info=True)
            st.stop()


# --- Основной интерфейс ---
st.title("Униэксперт - ИИ-агент по документации ВУЗа")
st.caption("Задайте вопрос по внутренним нормативным документам, инструкциям и положениям.")

# Управление сессией Streamlit для истории чата
if "messages" not in st.session_state:
    st.session_state.messages = []  # Список для хранения сообщений {role: "user/assistant", content: "..."}
if "session_id" not in st.session_state:
    # Генерируем уникальный session_id для Streamlit сессии.
    # Этот ID будет использоваться RunnableWithMessageHistory для разделения историй.
    st.session_state.session_id = str(uuid.uuid4())
    st.info(f"Начата новая сессия чата")  # Показываем часть ID
    logger.info(f"Streamlit: Новая сессия чата: {st.session_state.session_id}...")

# --- Управление состоянием для обратной связи ---
# Сохраняем ID последней записи, для которой можно оставить фидбек
if "last_response_record_id" not in st.session_state:
    st.session_state.last_response_record_id = None
# Флаг, показывающий, был ли уже дан фидбек для последнего ответа
if "feedback_given_for_last_response" not in st.session_state:
    st.session_state.feedback_given_for_last_response = False

# --- Отображение сообщений и кнопок фидбека ---
# Проходимся по сообщениям в обратном порядке, чтобы найти последнее сообщение ассистента
# и прикрепить к нему кнопки.
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            # Основной экспандер для всех источников
            with st.expander("Источники ответа:", expanded=False):
                for source_info in message["sources"]:
                    show_content = st.checkbox(
                        label=f"Источник {source_info['id']}: {source_info['title']}",
                        key=f"source_chk_{i}_{source_info['id']}"   # Уникальный ключ для каждого чекбокса
                    )
                    # Если пользователь поставил галочку - показываем текст
                    if show_content:
                        st.info(f"{source_info['content_preview']}")

        # Проверяем, является ли это ПОСЛЕДНИМ сообщением от ассистента
        # и не был ли уже дан фидбек
        if (message["role"] == "assistant" and
                i == len(st.session_state.messages) - 1 and
                not st.session_state.feedback_given_for_last_response):

            # --- Блок кнопок обратной связи ---
            st.write("---")  # Разделитель
            st.caption("Пожалуйста, оцените ответ:")

            col1, col2, col3 = st.columns([1, 1, 10])  # Создаем колонки для кнопок

            with col1:
                if st.button("👍", key=f"like_{i}"):
                    # Если нажата кнопка "нравится"
                    if st.session_state.last_response_record_id:
                        update_record_feedback(st.session_state.last_response_record_id, 1)
                        st.success("Спасибо за ваш отзыв!")
                        st.session_state.feedback_given_for_last_response = True
                        st.rerun()  # Перезапускаем скрипт, чтобы кнопки исчезли

            with col2:
                if st.button("👎", key=f"dislike_{i}"):
                    # Если нажата кнопка "не нравится"
                    if st.session_state.last_response_record_id:
                        update_record_feedback(st.session_state.last_response_record_id, -1)
                        st.error("Спасибо, мы учтем ваш отзыв!")
                        st.session_state.feedback_given_for_last_response = True
                        st.rerun()  # Перезапускаем скрипт


# Поле ввода пользователя
if prompt := st.chat_input("Ваш вопрос: "):
    # Сбрасываем флаг фидбека при новом вопросе
    st.session_state.feedback_given_for_last_response = False
    st.session_state.last_response_record_id = None

    # Добавляем сообщение пользователя в историю Streamlit и отображаем
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if st.session_state.components_initialized:
        if list_docs_pattern.match(prompt.strip()):
            # .match() проверяет совпадение с НАЧАЛА строки
            with st.chat_message("assistant"):
                with st.spinner("Составляю список документов..."):
                    st.markdown("Вот список нормативных документов, по которым я могу осуществлять поиск:")

                    # Вызываем нашу новую функцию
                    doc_list = get_all_document_sources()

                    # Форматируем в виде нумерованного списка
                    formatted_list = "\n".join(f"{i + 1}. {doc_name}" for i, doc_name in enumerate(doc_list))
                    st.markdown(formatted_list)

                    # Сохраняем этот "специальный" ответ в историю, без источников и фидбека
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": "Вот список нормативных документов, по которым я могу осуществлять поиск:\n" + formatted_list
                    })
        else:
            with st.chat_message("assistant"):
                with st.spinner("Думаю..."):
                    try:
                        current_config_params = {
                            "model_name": pref.OPENAI_MODEL_NAME,
                            "retriever_k": pref.RETRIEVER_K,
                            "llm_temperature": pref.LLM_TEMPERATURE,
                            "username": "anonymous"
                        }
                        response, record_id = invoke_rag_and_log(
                            session_id=st.session_state.session_id,
                            question=prompt,
                            config_params=current_config_params
                        )
                        # Сохраняем ID последней записи в состояние сессии
                        st.session_state.last_response_record_id = record_id

                        answer = response.get("answer", "...")
                        source_documents = response.get("source_documents", [])

                        st.markdown(answer)

                        # Форматируем и отображаем источники
                        sources_list = format_sources_for_display_v3(source_documents)

                        if sources_list:
                            with st.expander("Источники ответа:", expanded=True):
                                for source in sources_list:
                                    st.markdown(f"**Источник/Фрагмент {source['id']}:** {source['title']}")
                                    # Отображаем ПОЛНОСТЬЮ содержимое релевантного чанка
                                    st.info(f"{source['content_preview']}")

                        # Сохраняем ответ ассистента в историю Streamlit
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources_list  # Сохраняем новый формат
                        })

                        st.rerun()

                    except Exception as e:
                        st.error(f"Произошла ошибка при обработке вашего запроса( Обратитесь к разработчике")
                        logger.error(f"Streamlit: Произошла ошибка при обработке запроса: {e}")
                        # Сохраняем сообщение об ошибке в историю
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"Извините, произошла ошибка. Пожалуйста, попробуйте позже."
                        })
    else:
        st.error("Что-то пошло не так( Обратитесь к разработчику.")
        logger.error("Streamlit: Попытка задать вопрос, но компоненты не инициализированы.")

if st.sidebar.button("Очистить историю чата"):
    st.session_state.messages = []
    logger.info("Очистка истории чата")
    st.rerun()  # Перезагрузить страницу, чтобы отразить очистку

st.sidebar.markdown("---")
st.sidebar.markdown("©2025 СКУ им. М. Козыбаева")
st.sidebar.markdown(
    '<p style="font-size:12px;">📧 <a href="mailto:uniexpert.sku@gmail.com">uniexpert.sku@gmail.com</a></p>',
    unsafe_allow_html=True
)

if __name__ == "__main__":
    pass
