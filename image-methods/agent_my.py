import math
import os
from getpass import getpass
from pyshacl import validate
import pandas as pd
from rdflib import Graph
from search_bm25 import Pipeline, Index
from agent_core import run_agent, openai_llm
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool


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


if __name__ == "__main__":
    os.environ["LLM_BASE_URL"] = "https://api.groq.com/openai/v1"
    os.environ["LLM_MODEL"] = "openai/gpt-oss-120b"

    api_key = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY")

    if not api_key or api_key == "ollama":
        api_key = getpass("API-ключ Groq: ").strip()

    if not api_key:
        raise ValueError("API-ключ не введён.")

    os.environ["LLM_API_KEY"] = api_key

    for number, question in enumerate(QUESTION, start=1):
        print(f"\n========== q{number:02d} ==========")
        print("Вопрос:", question)

        try:
            run_agent(question, openai_llm, SYSTEM, TOOLS, IMPL, max_steps=8)
        except Exception as error:
            print(f"Ошибка при обработке вопроса номер {number:02d}: " f"{type(error).__name__}: {error}")