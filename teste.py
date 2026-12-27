"""uv run teste.py"""
from editar import cortes, legendas

bat = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
assert cortes([{"batidas": 2}, {"batidas": 1}], bat) == [1.0, 1.5]
assert cortes([{"inicio": 1, "fim": 1.7}, {"batidas": 1}], bat) == [0.7, 1.0]  # volta para a batida após corte por tempo
assert cortes([{"fim": 1, "velocidade": 0.5}], []) == [2.0]
for ruim in ({"batidas": 9}, {"batidas": 0}, {"fim": 1, "batidas": 1}, {"inicio": 2, "fim": 1}, {}):
    try:
        cortes([ruim], bat)
    except SystemExit:
        continue
    raise AssertionError(ruim)
p = lambda w, a, b: {"word": w, "start": a, "end": b}
assert legendas([p("Oi.", 0, 1), p("Tudo", 1.1, 1.2), {"word": "2008"}, p("bem", 1.3, 2), p("hoje", 2.6, 3)], 20) == [
    (0, 1, "Oi."), (1.1, 2, "Tudo 2008 bem"), (2.6, 3, "hoje")]  # fim de frase, palavra sem tempo, pausa
assert [x[2] for x in legendas([p("aaaa", 0, 1), p("bbbb", 1, 2)], 8)] == ["aaaa", "bbbb"]
assert legendas([], 20) == []
print("ok")
