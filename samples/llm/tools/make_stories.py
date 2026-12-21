#!/usr/bin/env python3
"""Write the synthetic short stories of samples/llm/stories.

Simple stories with a small vocabulary and a regular shape (someone, a
problem, a friend, a solution, a lesson), in the spirit of TinyStories
(Eldan & Li, 2023): a model of a few million parameters learns to write
grammatical, coherent text from them in minutes, which a few megabytes of
literature cannot give it. Deterministic: the same seed writes the same file.

    python3 samples/llm/tools/make_stories.py               # 4,000 per language
    python3 samples/llm/tools/make_stories.py --count 50000 --seed 7 --out /tmp/stories
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

# ───────────────────────────── Spanish ─────────────────────────────


@dataclass(frozen=True)
class Animal:
    noun: str
    fem: bool


ES_ANIMALS = [
    Animal("conejo", False), Animal("tortuga", True), Animal("zorro", False),
    Animal("ardilla", True), Animal("oso", False), Animal("gata", True),
    Animal("perro", False), Animal("rana", True), Animal("búho", False),
    Animal("abeja", True), Animal("ratón", False), Animal("cabra", True),
    Animal("pato", False), Animal("jirafa", True), Animal("león", False),
    Animal("ballena", True), Animal("caballo", False), Animal("mariposa", True),
    Animal("lobo", False), Animal("oveja", True),
]
ES_NAMES = {
    False: ["Tomás", "Leo", "Mateo", "Bruno", "Hugo", "Pablo", "Nico", "Teo", "Lucas", "Dani"],
    True: ["Lila", "Sofía", "Luna", "Clara", "Nora", "Alba", "Mía", "Vera", "Irene", "Paula"],
}
ES_TRAITS = [
    ("curioso", "curiosa"), ("valiente", "valiente"), ("tímido", "tímida"),
    ("alegre", "alegre"), ("pequeño", "pequeña"), ("travieso", "traviesa"),
    ("amable", "amable"), ("listo", "lista"), ("tranquilo", "tranquila"),
    ("soñador", "soñadora"),
]
ES_PLACES = [
    "en un bosque muy verde", "junto a un río tranquilo", "en una granja pequeña",
    "en lo alto de una colina", "cerca del mar", "en un jardín lleno de flores",
    "en una cueva calentita", "en un pueblo junto al lago", "en un prado enorme",
    "al borde de un camino de piedras",
]
ES_LIKES = [
    "correr por el prado", "mirar las estrellas", "recoger piedras de colores",
    "cantar por las mañanas", "escuchar cuentos", "construir casitas de ramas",
    "nadar en el río", "jugar al escondite", "dibujar en la arena",
    "contar las nubes",
]
ES_FEELINGS = {
    "miedo": [("asustado", "asustada"), ("nervioso", "nerviosa")],
    "pena": [("triste", "triste"), ("preocupado", "preocupada")],
    "duda": [("confundido", "confundida"), ("pensativo", "pensativa")],
    "cansancio": [("cansado", "cansada"), ("desanimado", "desanimada")],
}
# (with indefinite article, with definite article)
ES_THINGS = [
    ("una llave dorada", "la llave dorada"), ("un mapa viejo", "el mapa viejo"),
    ("una caja de madera", "la caja de madera"), ("un globo rojo", "el globo rojo"),
    ("una semilla brillante", "la semilla brillante"), ("un sombrero azul", "el sombrero azul"),
    ("una pluma de colores", "la pluma de colores"), ("una cometa de papel", "la cometa de papel"),
    ("un anillo pequeño", "el anillo pequeño"), ("una campanita de plata", "la campanita de plata"),
]
ES_FOUND_AT = [
    "debajo de una hoja grande", "entre las raíces de un árbol", "junto a una piedra",
    "en la orilla del río", "detrás de unos arbustos", "en un hueco del tronco",
]
ES_FRUITS = ["manzanas", "fresas", "nueces", "peras", "moras", "cerezas"]


def es_story(r: random.Random) -> str:
    hero = r.choice(ES_ANIMALS)
    friend = r.choice([a for a in ES_ANIMALS if a != hero])
    name = r.choice(ES_NAMES[hero.fem])
    fname = r.choice([n for n in ES_NAMES[friend.fem] if n != name])
    f = 1 if hero.fem else 0
    un = "una" if hero.fem else "un"
    llamado = "llamada" if hero.fem else "llamado"
    trait = r.choice(ES_TRAITS)[f]
    place = r.choice(ES_PLACES)
    like = r.choice(ES_LIKES)
    fun = "una" if friend.fem else "un"
    amigo = "amiga" if friend.fem else "amigo"

    def feel(kind: str) -> str:
        return r.choice(ES_FEELINGS[kind])[f]

    s = [
        r.choice([
            f"Había una vez {un} {hero.noun} {llamado} {name} que vivía {place}.",
            f"Hace mucho tiempo, {place}, vivía {un} {hero.noun} {llamado} {name}.",
            f"{name} era {un} {hero.noun} que vivía {place}.",
        ]),
        r.choice([
            f"{name} era muy {trait} y le gustaba {like}.",
            f"Todos sabían que {name} era {trait}, y lo que más le gustaba era {like}.",
            f"Le encantaba {like}, porque era {un} {hero.noun} muy {trait}.",
        ]),
    ]
    kind = r.randrange(6)
    meet = r.choice([
        f"Entonces apareció su {amigo} {fname}, {fun} {friend.noun},",
        f"En ese momento llegó {fname}, {fun} {friend.noun} que vivía cerca,",
        f"Por suerte, pasaba por allí {fname}, {fun} {friend.noun},",
    ])
    if kind == 0:
        thing, the_thing = r.choice(ES_THINGS)
        s += [
            f"Un día, {name} encontró {thing} {r.choice(ES_FOUND_AT)}.",
            f"{name} se sintió {feel('duda')}, porque no sabía de quién era.",
            f"{meet} y le dijo: «Vamos a averiguar de quién es».",
            r.choice([
                f"Preguntaron a todos los vecinos hasta que encontraron a su dueño, que les dio las gracias con una sonrisa enorme.",
                f"Buscaron a su dueño toda la tarde y, al final, una vieja tortuga dijo que {the_thing} era suya y les regaló unas galletas.",
            ]),
            r.choice([
                f"{name} aprendió que devolver lo que no es tuyo hace felices a todos.",
                "Desde aquel día, los dos amigos siempre ayudaban a quien perdía algo.",
            ]),
        ]
    elif kind == 1:
        thing, the_thing = r.choice(ES_THINGS)
        lo = "la" if the_thing.startswith("la ") else "lo"
        s += [
            f"Una mañana, el viento sopló muy fuerte y se llevó {the_thing} de {name}.",
            f"{name} se sintió {feel('pena')}, porque era su tesoro favorito.",
            f"{meet} y le dijo: «No te preocupes, te ayudaré a buscar{lo}».",
            f"Buscaron por todas partes y al final {lo} encontraron {r.choice(ES_FOUND_AT)}.",
            r.choice([
                f"{name} aprendió que buscar en compañía es mucho más fácil.",
                f"Desde aquel día, {name} guardaba sus cosas con más cuidado.",
            ]),
        ]
    elif kind == 2:
        s += [
            f"Una tarde, empezó a llover muy fuerte y {name} no podía volver a casa.",
            f"{name} se sintió {feel('miedo')} al oír los truenos.",
            f"{meet} y le dijo: «Ven conmigo, conozco un lugar seco».",
            "Los dos se refugiaron bajo un árbol grande y contaron historias hasta que salió el sol.",
            r.choice([
                f"{name} aprendió que, con un amigo cerca, las tormentas dan menos miedo.",
                "Cuando dejó de llover, vieron un arcoíris enorme sobre el bosque.",
            ]),
        ]
    elif kind == 3:
        s += [
            f"Un día, {name} quiso subir a la montaña más alta, pero el camino era muy largo.",
            f"A mitad de camino, {name} se sintió {feel('cansancio')} y pensó en volver.",
            f"{meet} y le dijo: «Si vamos paso a paso, llegaremos».",
            "Subieron despacio, descansando a ratos, y al atardecer llegaron a la cima.",
            r.choice([
                f"{name} aprendió que las metas grandes se alcanzan poco a poco.",
                "Desde allí arriba se veía todo el valle, y los dos se quedaron mirando el cielo.",
            ]),
        ]
    elif kind == 4:
        lost = r.choice(ES_ANIMALS)
        lun = "una" if lost.fem else "un"
        lpeq = "pequeña" if lost.fem else "pequeño"
        lperd = "perdida" if lost.fem else "perdido"
        s += [
            f"Una noche, {name} oyó un ruido extraño detrás de los árboles.",
            f"{name} se sintió {feel('miedo')} y no se atrevía a mirar.",
            f"{meet} y le dijo: «Vamos a ver qué es, pero con cuidado».",
            f"Detrás de los árboles encontraron a {lun} {lost.noun} muy {lpeq} que se había {lperd}, y {'la' if lost.fem else 'lo'} acompañaron hasta su casa.",
            r.choice([
                f"{name} aprendió que a veces lo que da miedo solo necesita ayuda.",
                "Esa noche, los tres se hicieron amigos para siempre.",
            ]),
        ]
    else:
        fruit = r.choice(ES_FRUITS)
        s += [
            f"Un día, {name} recogió muchas {fruit} y quería comérselas todas.",
            f"{meet} con cara de hambre, y le preguntó: «¿Me das una?».",
            f"{name} se quedó {feel('duda')} un momento, pero luego compartió sus {fruit}.",
            "Comieron juntos a la sombra y se rieron mucho.",
            r.choice([
                f"{name} aprendió que compartir hace la comida más rica.",
                f"Al día siguiente, {fname} le trajo a {name} un regalo para darle las gracias.",
            ]),
        ]
    return " ".join(s)


# ───────────────────────────── English ─────────────────────────────

EN_ANIMALS = [
    "rabbit", "turtle", "fox", "squirrel", "bear", "cat", "dog", "frog", "owl", "bee",
    "mouse", "goat", "duck", "giraffe", "lion", "whale", "horse", "butterfly", "wolf", "sheep",
]
EN_NAMES = {
    False: ["Tom", "Leo", "Max", "Ben", "Sam", "Jack", "Finn", "Theo", "Luke", "Dan"],
    True: ["Lily", "Sophie", "Luna", "Clara", "Nora", "Ella", "Mia", "Rose", "Anna", "Zoe"],
}
EN_TRAITS = [
    "curious", "brave", "shy", "cheerful", "small", "playful", "kind", "clever", "calm", "dreamy",
]
EN_PLACES = [
    "in a very green forest", "by a quiet river", "on a little farm", "on top of a hill",
    "near the sea", "in a garden full of flowers", "in a warm cave", "in a village by the lake",
    "in a big meadow", "at the edge of a stony path",
]
EN_LIKES = [
    "running in the meadow", "looking at the stars", "collecting colorful stones",
    "singing in the morning", "listening to stories", "building little houses of sticks",
    "swimming in the river", "playing hide and seek", "drawing in the sand", "counting clouds",
]
EN_FEELINGS = {
    "fear": ["scared", "nervous"],
    "sad": ["sad", "worried"],
    "doubt": ["confused", "thoughtful"],
    "tired": ["tired", "discouraged"],
}
EN_THINGS = [
    "golden key", "old map", "wooden box", "red balloon", "shiny seed", "blue hat",
    "colorful feather", "paper kite", "little ring", "silver bell",
]
EN_FOUND_AT = [
    "under a big leaf", "between the roots of a tree", "next to a stone",
    "on the river bank", "behind some bushes", "in a hollow of the trunk",
]
EN_FRUITS = ["apples", "strawberries", "nuts", "pears", "berries", "cherries"]


def en_story(r: random.Random) -> str:
    hero = r.choice(EN_ANIMALS)
    friend = r.choice([a for a in EN_ANIMALS if a != hero])
    fem = r.random() < 0.5
    name = r.choice(EN_NAMES[fem])
    ffem = r.random() < 0.5
    fname = r.choice([n for n in EN_NAMES[ffem] if n != name])
    he, his = ("she", "her") if fem else ("he", "his")
    He = he.capitalize()
    a = "an" if hero[0] in "aeiou" else "a"
    fa = "an" if friend[0] in "aeiou" else "a"
    trait = r.choice(EN_TRAITS)
    place = r.choice(EN_PLACES)
    like = r.choice(EN_LIKES)

    def feel(kind: str) -> str:
        return r.choice(EN_FEELINGS[kind])

    s = [
        r.choice([
            f"Once upon a time, there was {a} {hero} named {name} who lived {place}.",
            f"A long time ago, {place}, lived {a} {hero} called {name}.",
            f"{name} was {a} {hero} who lived {place}.",
        ]),
        r.choice([
            f"{name} was very {trait} and loved {like}.",
            f"Everyone knew that {name} was {trait}, and what {he} liked most was {like}.",
            f"{He} loved {like}, because {he} was a very {trait} {hero}.",
        ]),
    ]
    meet = r.choice([
        f"Then {his} friend {fname} the {friend} came along",
        f"Just then {fname}, {fa} {friend} who lived nearby, arrived",
        f"Luckily, {fname} the {friend} was passing by",
    ])
    kind = r.randrange(6)
    if kind == 0:
        thing = r.choice(EN_THINGS)
        s += [
            f"One day, {name} found a {thing} {r.choice(EN_FOUND_AT)}.",
            f"{name} felt {feel('doubt')}, because {he} did not know whose it was.",
            f"{meet} and said, \"Let's find out who it belongs to.\"",
            r.choice([
                "They asked all the neighbors until they found its owner, who thanked them with a huge smile.",
                f"They searched for the owner all afternoon, and in the end an old turtle said the {thing} was hers and gave them some cookies.",
            ]),
            r.choice([
                f"{name} learned that giving back what is not yours makes everyone happy.",
                "From that day on, the two friends always helped anyone who lost something.",
            ]),
        ]
    elif kind == 1:
        thing = r.choice(EN_THINGS)
        s += [
            f"One morning, the wind blew very hard and carried away {name}'s {thing}.",
            f"{name} felt {feel('sad')}, because it was {his} favorite treasure.",
            f"{meet} and said, \"Don't worry, I will help you look for it.\"",
            f"They looked everywhere, and at last they found it {r.choice(EN_FOUND_AT)}.",
            r.choice([
                f"{name} learned that searching together is much easier.",
                f"From that day on, {name} kept {his} things more carefully.",
            ]),
        ]
    elif kind == 2:
        s += [
            f"One afternoon, it started to rain very hard and {name} could not go home.",
            f"{name} felt {feel('fear')} when {he} heard the thunder.",
            f"{meet} and said, \"Come with me, I know a dry place.\"",
            "The two of them sheltered under a big tree and told stories until the sun came out.",
            r.choice([
                f"{name} learned that with a friend nearby, storms are less scary.",
                "When the rain stopped, they saw a huge rainbow over the forest.",
            ]),
        ]
    elif kind == 3:
        s += [
            f"One day, {name} wanted to climb the highest mountain, but the path was very long.",
            f"Halfway up, {name} felt {feel('tired')} and thought about going back.",
            f"{meet} and said, \"If we go step by step, we will get there.\"",
            "They climbed slowly, resting now and then, and at sunset they reached the top.",
            r.choice([
                f"{name} learned that big goals are reached little by little.",
                "From up there they could see the whole valley, and they stayed to watch the sky.",
            ]),
        ]
    elif kind == 4:
        lost = r.choice(EN_ANIMALS)
        s += [
            f"One night, {name} heard a strange noise behind the trees.",
            f"{name} felt {feel('fear')} and did not dare to look.",
            f"{meet} and said, \"Let's see what it is, but carefully.\"",
            f"Behind the trees they found a very small {lost} who was lost, and they walked it home.",
            r.choice([
                f"{name} learned that sometimes what is scary only needs help.",
                "That night, the three of them became friends forever.",
            ]),
        ]
    else:
        fruit = r.choice(EN_FRUITS)
        s += [
            f"One day, {name} picked a lot of {fruit} and wanted to eat them all.",
            f"{meet}, looking hungry, and asked, \"Can I have one?\"",
            f"{name} felt {feel('doubt')} for a moment, but then shared {his} {fruit}.",
            "They ate together in the shade and laughed a lot.",
            r.choice([
                f"{name} learned that sharing makes food taste better.",
                f"The next day, {fname} brought {name} a present to say thank you.",
            ]),
        ]
    return " ".join(s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--count", type=int, default=4000, help="stories per language")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "stories")
    args = ap.parse_args()
    for lang, make, name in (("es", es_story, "cuentos.txt"), ("en", en_story, "stories.txt")):
        r = random.Random(f"{args.seed}/{lang}")
        stories = [make(r) for _ in range(args.count)]
        target = args.out / lang / name
        target.parent.mkdir(parents=True, exist_ok=True)
        # One story per paragraph: create the dataset with split "paragraphs".
        target.write_text("\n\n".join(stories) + "\n", encoding="utf-8")
        print(f"{target}: {len(stories):,} stories, {target.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
