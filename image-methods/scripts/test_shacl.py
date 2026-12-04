from pathlib import Path

from rdflib import Graph, Namespace
from pyshacl import validate


ROOT = Path(__file__).resolve().parents[1]

data = Graph().parse(ROOT / "kg" / "ontology.ttl", format="turtle")
shapes = Graph().parse(ROOT / "kg" / "shapes.ttl", format="turtle")

ONTO = Namespace("http://example.org/image_methods.owl#")
record = ONTO["P01"]


def check():
    conforms, _, report = validate(
        data_graph=data,
        shacl_graph=shapes,
        inference="none",
    )
    print(report)
    return conforms


print("Исходные данные:")
if not check():
    raise RuntimeError("Исходные данные не прошли проверку.")


for name in ("описание", "источник"):
    prop = ONTO[name]
    values = list(data.objects(record, prop))

    if not values:
        raise RuntimeError(f"У P01 не найдено свойство «{name}».")

    data.remove((record, prop, None))

    print(f"\nПроверка P01 без свойства «{name}»:")
    if check():
        raise RuntimeError(f"Ограничение для «{name}» не обнаружило ошибку.")

    for value in values:
        data.add((record, prop, value))


print("\nПосле восстановления значений:")
if not check():
    raise RuntimeError("После восстановления проверка не прошла.")