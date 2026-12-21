#!/usr/bin/env python3
"""Write the question/answer pairs of samples/llm/sft (supervised fine-tuning).

Each line is a pairs record `{"a": question, "b": answer}`: CavStudio trains
a `causal_lm` on pairs by predicting only the answer. The questions have one
right answer each (sums, differences, capitals, opposites, the day or month
that follows), so what a fine-tuned model learned can be checked in the
Playground. Deterministic: the same seed writes the same files.

    python3 samples/llm/tools/make_sft.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ES_NUM = [
    "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez",
    "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho",
    "diecinueve", "veinte",
]
EN_NUM = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty",
]

# (country in Spanish, capital in Spanish, country in English, capital in English)
CAPITALS = [
    ("España", "Madrid", "Spain", "Madrid"),
    ("Francia", "París", "France", "Paris"),
    ("Italia", "Roma", "Italy", "Rome"),
    ("Alemania", "Berlín", "Germany", "Berlin"),
    ("Portugal", "Lisboa", "Portugal", "Lisbon"),
    ("México", "Ciudad de México", "Mexico", "Mexico City"),
    ("Argentina", "Buenos Aires", "Argentina", "Buenos Aires"),
    ("Chile", "Santiago", "Chile", "Santiago"),
    ("Perú", "Lima", "Peru", "Lima"),
    ("Colombia", "Bogotá", "Colombia", "Bogotá"),
    ("Cuba", "La Habana", "Cuba", "Havana"),
    ("Venezuela", "Caracas", "Venezuela", "Caracas"),
    ("Ecuador", "Quito", "Ecuador", "Quito"),
    ("Uruguay", "Montevideo", "Uruguay", "Montevideo"),
    ("Paraguay", "Asunción", "Paraguay", "Asunción"),
    ("Japón", "Tokio", "Japan", "Tokyo"),
    ("China", "Pekín", "China", "Beijing"),
    ("Egipto", "El Cairo", "Egypt", "Cairo"),
    ("Canadá", "Ottawa", "Canada", "Ottawa"),
    ("el Reino Unido", "Londres", "the United Kingdom", "London"),
    ("Rusia", "Moscú", "Russia", "Moscow"),
    ("Brasil", "Brasilia", "Brazil", "Brasília"),
    ("Australia", "Canberra", "Australia", "Canberra"),
    ("India", "Nueva Delhi", "India", "New Delhi"),
    ("Grecia", "Atenas", "Greece", "Athens"),
    ("Irlanda", "Dublín", "Ireland", "Dublin"),
    ("Noruega", "Oslo", "Norway", "Oslo"),
    ("Suecia", "Estocolmo", "Sweden", "Stockholm"),
    ("Polonia", "Varsovia", "Poland", "Warsaw"),
    ("Bélgica", "Bruselas", "Belgium", "Brussels"),
    ("Austria", "Viena", "Austria", "Vienna"),
    ("Marruecos", "Rabat", "Morocco", "Rabat"),
    ("Kenia", "Nairobi", "Kenya", "Nairobi"),
    ("Corea del Sur", "Seúl", "South Korea", "Seoul"),
    ("Turquía", "Ankara", "Turkey", "Ankara"),
    ("la República Dominicana", "Santo Domingo", "the Dominican Republic", "Santo Domingo"),
    ("Costa Rica", "San José", "Costa Rica", "San José"),
    ("Honduras", "Tegucigalpa", "Honduras", "Tegucigalpa"),
    ("El Salvador", "San Salvador", "El Salvador", "San Salvador"),
    ("Nicaragua", "Managua", "Nicaragua", "Managua"),
    ("Finlandia", "Helsinki", "Finland", "Helsinki"),
    ("Dinamarca", "Copenhague", "Denmark", "Copenhagen"),
    ("Hungría", "Budapest", "Hungary", "Budapest"),
]

ES_OPPOSITES = [
    ("grande", "pequeño"), ("alto", "bajo"), ("frío", "caliente"), ("día", "noche"),
    ("rápido", "lento"), ("feliz", "triste"), ("abrir", "cerrar"), ("subir", "bajar"),
    ("lleno", "vacío"), ("nuevo", "viejo"), ("claro", "oscuro"), ("fuerte", "débil"),
    ("cerca", "lejos"), ("dentro", "fuera"), ("mucho", "poco"), ("primero", "último"),
    ("ganar", "perder"), ("comprar", "vender"), ("entrar", "salir"), ("encender", "apagar"),
]
EN_OPPOSITES = [
    ("big", "small"), ("tall", "short"), ("cold", "hot"), ("day", "night"), ("fast", "slow"),
    ("happy", "sad"), ("open", "close"), ("up", "down"), ("full", "empty"), ("new", "old"),
    ("light", "dark"), ("strong", "weak"), ("near", "far"), ("inside", "outside"),
    ("many", "few"), ("first", "last"), ("win", "lose"), ("buy", "sell"), ("enter", "exit"),
    ("on", "off"),
]
ES_DAYS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
EN_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ES_MONTHS = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
    "octubre", "noviembre", "diciembre",
]
EN_MONTHS = [
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
]


def es_pairs(r: random.Random) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for a in range(21):
        for b in range(21):
            if a + b <= 20 and r.random() < 0.5:
                out.append({"a": f"¿Cuánto es {ES_NUM[a]} más {ES_NUM[b]}?",
                            "b": f"{ES_NUM[a].capitalize()} más {ES_NUM[b]} es {ES_NUM[a + b]}."})
            out.append({"a": f"¿Cuánto es {a} + {b}?", "b": f"{a} + {b} = {a + b}."})
            if a >= b:
                out.append({"a": f"¿Cuánto es {a} - {b}?", "b": f"{a} - {b} = {a - b}."})
    for country, capital, *_ in CAPITALS:
        out.append({"a": f"¿Cuál es la capital de {country}?",
                    "b": f"La capital de {country} es {capital}."})
        out.append({"a": f"Dime la capital de {country}.", "b": f"{capital}."})
        out.append({"a": f"¿{capital} es la capital de qué país?",
                    "b": f"{capital} es la capital de {country}."})
    for x, y in ES_OPPOSITES:
        for p, q in ((x, y), (y, x)):
            out.append({"a": f"¿Cuál es lo contrario de «{p}»?",
                        "b": f"Lo contrario de «{p}» es «{q}»."})
    for i, d in enumerate(ES_DAYS):
        out.append({"a": f"¿Qué día va después del {d}?",
                    "b": f"Después del {d} va el {ES_DAYS[(i + 1) % 7]}."})
    for i, m in enumerate(ES_MONTHS):
        out.append({"a": f"¿Qué mes va después de {m}?",
                    "b": f"Después de {m} va {ES_MONTHS[(i + 1) % 12]}."})
    return out


def en_pairs(r: random.Random) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for a in range(21):
        for b in range(21):
            if a + b <= 20 and r.random() < 0.5:
                out.append({"a": f"What is {EN_NUM[a]} plus {EN_NUM[b]}?",
                            "b": f"{EN_NUM[a].capitalize()} plus {EN_NUM[b]} is {EN_NUM[a + b]}."})
            out.append({"a": f"What is {a} + {b}?", "b": f"{a} + {b} = {a + b}."})
            if a >= b:
                out.append({"a": f"What is {a} - {b}?", "b": f"{a} - {b} = {a - b}."})
    for *_, country, capital in CAPITALS:
        out.append({"a": f"What is the capital of {country}?",
                    "b": f"The capital of {country} is {capital}."})
        out.append({"a": f"Name the capital of {country}.", "b": f"{capital}."})
        out.append({"a": f"{capital} is the capital of which country?",
                    "b": f"{capital} is the capital of {country}."})
    for x, y in EN_OPPOSITES:
        for p, q in ((x, y), (y, x)):
            out.append({"a": f"What is the opposite of \"{p}\"?",
                        "b": f"The opposite of \"{p}\" is \"{q}\"."})
    for i, d in enumerate(EN_DAYS):
        out.append({"a": f"What day comes after {d}?",
                    "b": f"After {d} comes {EN_DAYS[(i + 1) % 7]}."})
    for i, m in enumerate(EN_MONTHS):
        out.append({"a": f"What month comes after {m}?",
                    "b": f"After {m} comes {EN_MONTHS[(i + 1) % 12]}."})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "sft")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for lang, make in (("es", es_pairs), ("en", en_pairs)):
        r = random.Random(f"{args.seed}/{lang}")
        pairs = make(r)
        r.shuffle(pairs)
        target = args.out / f"{lang}.jsonl"
        with target.open("w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"{target}: {len(pairs):,} pairs")


if __name__ == "__main__":
    main()
