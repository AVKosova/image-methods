import math
import os
import sys
import json
from pathlib import Path
from getpass import getpass
from pyshacl import validate
import pandas as pd
from rdflib import Graph
from search_bm25 import Pipeline, Index
from agent_core import run_agent, openai_llm
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
import asyncio
from openai import AsyncOpenAI
from openalex_client import call_openalex, openalex_session

from datetime import datetime
from memory_store import MemoryStore, render_records

# Среда
corpus = pd.read_csv("kg/corpus.csv", dtype=str).fillna("")
rows = corpus.set_index("id")

FIELDS = {"название": 2.0, "формулировка": 1.0}
index = Index( corpus[list(FIELDS)].to_dict("records"), Pipeline(stop=True, stem=True), fields=FIELDS, ids=corpus["id"].tolist())

g = Graph().parse("kg/ontology.ttl", format="turtle")
shapes = Graph().parse("kg/shapes.ttl", format="turtle")
conforms, _, report = validate(data_graph=g, shacl_graph=shapes, inference="none")

if not conforms:
    raise RuntimeError("Онтология не прошла проверку SHACL:\n" + report)


# Инструменты
def search_words(query: str, k: int = 5):
    """Ищет записи по названиям и формулировкам.

    Args:
        query: Поисковый запрос на русском языке.
        k: Число результатов от 1 до 10, по умолчанию 5.
    """
    if not 1 <= k <= 10:
        raise ValueError("k должно быть от 1 до 10.")

    return [{"id": doc_id, "название": rows.loc[doc_id, "название"], "bm25f": score} for doc_id, score in index.bm25f(query, k=k, k1=1.5, b=0.75)]


def graph_deps(doc_id: str):
    """Возвращает прямые и косвенные зависимости записи из онтологии.

    Args:
        doc_id: ID существующей записи, например T04 или M05.
    """
    if doc_id not in rows.index:
        return {"ошибка": f"Записи {doc_id} нет в корпусе."}

    query = (
        "PREFIX ex: <http://example.org/image_methods.owl#> "
        f"SELECT DISTINCT ?dep WHERE {{ ex:{doc_id} ex:зависит_от+ ?dep . }}"
    )
    ids = sorted(str(r.dep).split("#")[-1] for r in g.query(query))
    return {"документ": doc_id, "опирается_на": [{"id": i, "название": rows.loc[i, "название"]} for i in ids]}


def get_statement(doc_id: str):
    """Возвращает полный текст записи, её тип, зависимости и источник.

    Args:
        doc_id: ID записи, найденный при поиске или просмотре зависимостей.
    """
    if doc_id not in rows.index:
        return {"ошибка": f"Записи {doc_id} нет в корпусе."}

    r = rows.loc[doc_id]
    return {"id": doc_id, "тип": r["тип"], "название": r["название"], "формулировка": r["формулировка"], "зависит_от": [d for d in r["зависит_от"].split(";") if d], "источник": r["источник"]}


def compare_arrays(a: list[float], b: list[float]):
    """Вычисляет MSE и нормированную корреляцию(NCC) без вычитания среднего.

    Args:
        a: Первый непустой массив чисел.
        b: Второй непустой массив чисел той же длины, что и первый.
    """
    if not a or len(a) != len(b):
        raise ValueError("Нужны два непустых массива одинаковой длины.")

    a = [float(x) for x in a]
    b = [float(x) for x in b]

    if not all(math.isfinite(x) for x in a + b):
        raise ValueError("Массивы должны содержать конечные числа.")

    mse = sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return {"MSE": mse, "NCC": None, "пояснение": "Корреляция не определена: один из массивов имеет нулевую норму."}
    ncc = sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)
    return {"MSE": mse, "NCC": round(ncc, 12), "вычитание_среднего": False}


FUNCTIONS = [search_words, graph_deps, get_statement, compare_arrays]

TOOLS = [convert_to_openai_tool(StructuredTool.from_function(func=fn, parse_docstring=True)) for fn in FUNCTIONS]
#схемы инструментов
IMPL = {fn.__name__: fn for fn in FUNCTIONS}

# Инструкция и вопрос
SYSTEM = """Ты учебный помощник по математическим методам обработки изображений. Отвечай уважительно, коротко и по-русски.
Доступные тебе инструменты: compare_arrays, get_statement, graph_deps, search_words. Для ответа на вопрос обязательно используй инструменты.
Для поиска подходящих данных используй search_words, затем прочитай нужные записи через get_statement. Совпадение слов с вопросом не означает что этот документ полностью отвечает на вопрос.
Для вопросов о зависимостях используй graph_deps и прочитай нужные основания.
Для расчёта MSE и корреляции обязательно используй compare_arrays, а НЕ считай самостоятельно.
Если найденных знаний недостаточно или ты не можешь выполнить действие запрашиваемое пользователем, то прямо говори об  этом.
Не придумывай записи, источники и отсутствующие в корпусе сведения.
не выдавай формулировки из корпуса за цитаты учебника. отвечай четко на вопрос, если пользователь не запрашивал рекомендации и дополнительные разделы, не надо их добавлять.
В конце ответа укажи ID использованных записей и их источники.
Не дополняй ответ знаниями из собственной памяти, даже если считаешь их правильными. Используй только сведения, полученные от инструментов.
"""

QUESTION = pd.read_csv("kg/queries.csv", dtype=str).fillna("")["запрос"].tolist()

class RealClock:
    def now(self):
        return datetime.now().isoformat(timespec="seconds")


def episode_text(question, answer):
    return f"Вопрос: {question}\nОтвет: {answer}"

def run_chat(memory_path=None):
    history = []
    # открываем архив
    archive_path = (
        memory_path.with_name("memory_archive.jsonl")
        if memory_path is not None else None
    )
    archive = MemoryStore(archive_path, clock=RealClock())
    session_id = datetime.now().isoformat(timespec="microseconds")
    turn_number = 0

    if memory_path is not None and memory_path.exists():
        with memory_path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                turn = json.loads(line)
                history.extend([
                    {"role": "user", "content": turn["question"]},
                    {"role": "assistant", "content": turn["answer"]},
                ])
                history = history[-8:]#последние 4 вопроса

    while True:
        question = input("\nВопрос: ").strip()
        if not question:
            break

        turn_number += 1
        recent_texts = {
            episode_text(user["content"], assistant["content"])
            for user, assistant in zip(history[::2], history[1::2])
        }

        older = MemoryStore()
        older.records = [
            record for record in archive.records
            if record["текст"] not in recent_texts
        ]

        found = older.search(question, k=2, mode="слова", types=("эпизод",))
        memory_block = render_records(found)

        question_for_agent = question
        if memory_block:
            print("Найдено в архиве:", ", ".join(record["id"] for record in found))
            question_for_agent = f"{memory_block}\n\nТекущий вопрос: {question}"
        messages = run_agent(
            question_for_agent, openai_llm, SYSTEM, TOOLS, IMPL,
            max_steps=8,
            history=history,
        )
        # берем только ответ агента, игнорим инструменты
        last = messages[-1]
        answer = (last.get("content") or "").strip()

        if last["role"] == "assistant" and not last.get("tool_calls") and answer:
            history.extend([
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ])
            history = history[-8:]
            archive.save("эпизод", episode_text(question, answer), {"сессия": session_id, "ход": turn_number, "кто": "приложение"})
            if memory_path is not None:
                memory_path.parent.mkdir(parents=True, exist_ok=True)
                with memory_path.open("a", encoding="utf-8") as file:
                    turn = {"question": question, "answer": answer}
                    file.write(json.dumps(turn, ensure_ascii=False) + "\n")



def test_tools():
    found = search_words("теорема о свёртке", k=5)
    assert any(row["id"] == "T04" for row in found), "Поиск не нашёл T04"

    statement = get_statement("T04")
    assert statement.get("формулировка") and statement.get("источник"), (
        "У T04 нет формулировки или источника"
    )

    dependencies = graph_deps("M05")
    ids = {row["id"] for row in dependencies["опирается_на"]}
    assert {"T04", "P01", "P02", "T03"} <= ids, (
        "Не найдены прямые или косвенные зависимости M05"
    )

    metrics = compare_arrays([1, 2], [2, 4])
    assert metrics["MSE"] == 2.5 and metrics["NCC"] == 1.0, (
        "Неверный результат расчёта MSE или NCC"
    )

    print("Все инструменты прошли проверку.")

async def run_literature(query: str):

    async with openalex_session() as session:
        found = await call_openalex(
            session, "search_works", query=query, limit=5,
        )
        print(f"OpenAlex: получено {found['returned']} из {found['total']} работ.")

        candidates = [
            work for work in found["works"]
            if work["doi"] and work["title"]
        ]
        if not candidates:
            print("В выдаче нет работ с названием и DOI для проверки.")
            return

        titles = "\n".join(
            f"{i}. {work['title']} ({work['year']})"
            for i, work in enumerate(candidates, start=1)
        )
        print(titles)

        async with AsyncOpenAI(
            api_key=os.environ["LLM_API_KEY"],
            base_url=os.environ["LLM_BASE_URL"],
        ) as client:
            response = await client.chat.completions.create(
                model=os.environ["LLM_MODEL"],
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Выбери по названию одну публикацию, наиболее близкую "
                            "к теме. Верни только её номер. Если подходящей нет, "
                            "верни 0."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Тема: {query}\nПубликации:\n{titles}",
                    },
                ],
            )

        choice = (response.choices[0].message.content or "").strip()

        if choice == "0":
            print("Модель не нашла подходящей публикации в этой выдаче.")
            return

        numbers = {str(i): work for i, work in enumerate(candidates, start=1)}
        candidate = numbers.get(choice)
        if candidate is None:
            print(f"Модель не вернула номер из списка: {choice!r}")
            return

        checked = await call_openalex(
            session, "check_reference",
            doi=candidate["doi"],
            title=candidate["title"],
        )
        print(f"Выбрана работа №{choice}. Проверка: {checked['status']}.")

        if checked["status"] == "verified":
            print(f"{checked['catalog_title']} ({checked['year']})")
            print(checked["doi"])

if __name__ == "__main__":
    if "--test-tools" in sys.argv:
        test_tools()
        raise SystemExit(0)
    os.environ["LLM_BASE_URL"] = "https://api.groq.com/openai/v1"
    os.environ["LLM_MODEL"] = "openai/gpt-oss-120b"

    api_key = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY")

    if not api_key or api_key == "ollama":
        api_key = getpass("API-ключ Groq: ").strip()

    if not api_key:
        raise ValueError("API-ключ не введён.")

    os.environ["LLM_API_KEY"] = api_key
    if "--literature" in sys.argv:
        query = input("Ключевые слова для OpenAlex: ").strip()
        if query:
            asyncio.run(run_literature(query))
        raise SystemExit(0)
    if "--chat" in sys.argv:
        project_root = Path(__file__).resolve().parents[1]
        run_chat(project_root / "runs" / "chat_memory.jsonl")
        raise SystemExit(0)

    for number, question in enumerate(QUESTION, start=1):
        print(f"\n========== q{number:02d} ==========")
        print("Вопрос:", question)

        try:
            run_agent(question, openai_llm, SYSTEM, TOOLS, IMPL, max_steps=8)
        except Exception as error:
            print(f"Ошибка при обработке вопроса номер {number:02d}: " f"{type(error).__name__}: {error}")
