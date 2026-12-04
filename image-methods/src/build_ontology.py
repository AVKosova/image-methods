import os
import contextlib, datetime, io, pathlib, warnings
from pathlib import Path
import pandas as pd
import rdflib
from owlready2 import*

os.environ["JAVA_TOOL_OPTIONS"] = (
    os.environ.get("JAVA_TOOL_OPTIONS", "")
    + " -Dfile.encoding=UTF-8"
    + " -Dstdout.encoding=UTF-8"
    + " -Dstderr.encoding=UTF-8"
).strip()

corpus = pd.read_csv("kg/corpus.csv", dtype=str).fillna("")

world = World()
onto = world.get_ontology("http://example.org/image_methods.owl")

with onto:
    # 1. классы: из столбца «тип» корпуса
    class ЭлементЗнания(Thing):pass
    class Понятие(ЭлементЗнания):pass
    class Утверждение(ЭлементЗнания):pass
    class Теорема(Утверждение):pass
    class Метод(ЭлементЗнания):pass
    class Пример(ЭлементЗнания):pass
    #объявили не пересекающимися
    AllDisjoint([Понятие, Утверждение, Метод, Пример])

    # 2. свойства: стрелки карты знаний
    class зависит_от(ObjectProperty, TransitiveProperty):
        domain = [ЭлементЗнания]#класс исходного
        range = [ЭлементЗнания]# класс конечного

    class описание(DataProperty):
        domain = [ЭлементЗнания]
        range = [str]

    class источник(DataProperty):
        domain = [ЭлементЗнания]
        range = [str]
    #описание и источник  имеют хотя бы 1 значение
    ЭлементЗнания.is_a.append(описание.some(str))
    ЭлементЗнания.is_a.append(источник.some(str))

    # 4. индивиды: все записи корпуса( тип -> класс онтологи)
    types = {"Понятие": Понятие, "Утверждение": Утверждение, "Теорема": Теорема, "Метод": Метод, "Пример": Пример}

    records = {}
    for _, row in corpus.iterrows():
        item = types[row["тип"]](row["id"])
        item.label = [locstr(row["название"], lang="ru")]
        item.описание = [row["формулировка"]]
        item.источник = [row["источник"]]
        records[row["id"]] = item
    #зависимости
    for _, row in corpus.iterrows():
        records[row["id"]].зависит_от = [records[d] for d in row["зависит_от"].split(";")if d] 

# 5. сохранение до запуска машины вывода
onto.save(file="kg/ontology.owl", format="rdfxml")
g = rdflib.Graph()
g.parse("kg/ontology.owl", format="xml")
g.bind("", "http://example.org/image_methods.owl#")
g.serialize(destination="kg/ontology.ttl", format="turtle")

print("Классов:", len(list(onto.classes())))
print("Экземпляров:", len(records))
print("троек:", len(g))


def run_reasoner(world, onto, explain=False):
    """Запускает Pellet. Возвращает (непротиворечива, объяснение)."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
            with onto:
                sync_reasoner_pellet(
                    world,
                    infer_property_values=True,
                    debug=2 if explain else 0,
                )
        return True, ""

    except OwlReadyInconsistentOntologyError as e:
        text = str(e)
        if "Explanation" in text:
            return False, text[text.find("Explanation"):]
        return False, text


# 6. выведенный факт
M05 = records["M05"]
written = sorted(x.name for x in M05.зависит_от)

ok, msg = run_reasoner(world, onto)
print("непротиворечива:", ok)

if not ok:
    raise RuntimeError(msg)

inferred = sorted(x.name for x in M05.зависит_от)
print("M05 зависит_от, записано:", written)
print("M05 зависит_от, после вывода:", inferred)
print("выведено:", sorted(set(inferred) - set(written)))


# 7. намеренное противоречие на свежей копии- непересекающиеся элементы делаем пересекающимися
world2 = World()

with open("kg/ontology.owl", "rb") as file:
    onto2 = world2.get_ontology(onto.base_iri).load(fileobj=file)

test_item = onto2["P02"]
test_item.is_a.append(onto2.Теорема)

ok, msg = run_reasoner(world2, onto2, explain=True)
print("после ошибки, непротиворечива:", ok)
print(msg.strip()[:500])

if ok:
    raise RuntimeError("Ожидаемое противоречие не обнаружено")

test_item.is_a.remove(onto2.Теорема)

ok, msg = run_reasoner(world2, onto2)
print("после исправления, непротиворечива:", ok)

if not ok:
    raise RuntimeError(msg)