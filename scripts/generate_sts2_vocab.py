"""Build sts2/vocab.json, the name lists the observation encoder numbers, from
the game's own text tables.

The headless host reports cards, relics, potions, powers, monsters, orbs,
enchantments and afflictions by their English display name, and event options
by their text key. Those names come from the localization tables the host
build extracts from the game (run/sts2-host/sts2-cli/localization_eng/), so the
same tables give us every name the game can send, without playing to find them.

Ids are positions in each list (see sts2/vocab.py), and a trained policy has
learned what each position means. So an existing vocab.json is only ever
appended to: names already listed keep their place, and names new in this game
build go on the end, sorted. A name the game dropped stays, unused.

It also builds sts2/words.json: which words the text of each card, relic, potion
and power uses, so the network can tell what a card does and not only its name
(sts2/attention.py). Same rule: words already listed keep their place.

Usage:
    python3 scripts/generate_sts2_vocab.py [localization_eng dir] [output]
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_TABLES = REPO / "run" / "sts2-host" / "sts2-cli" / "localization_eng"
DEFAULT_OUTPUT = REPO / "sts2" / "vocab.json"

# vocabulary -> (table file, which keys hold a name)
SOURCES = {
    "card": ("cards.json", ".title"),
    "relic": ("relics.json", ".title"),
    "potion": ("potions.json", ".title"),
    "power": ("powers.json", ".title"),
    "monster": ("monsters.json", ".name"),
    "orb": ("orbs.json", ".title"),
    "enchantment": ("enchantments.json", ".title"),
    "affliction": ("afflictions.json", ".title"),
}


TEXTS = ("card", "relic", "potion", "power")
MIN_TEXTS = 4  # a word has to be in this many texts to be listed
STOPWORDS = set("a an and any are as at be been by for from has have if in into is it its of on or that the "
                "their them then there these they this to was were when whenever will with you your".split())


def plain_text(text):
    """A description without its markup. A number's placeholder becomes its name
    ({PoisonPower:diff()}: Poison), and one that picks between texts all of them."""
    text = re.sub(r"\[/?\w+\]", "", text)
    inner = re.compile(r"\{([^{}]*)\}")

    def resolve(match):
        name, _, rest = match.group(1).partition(":")
        name = re.sub(r"Power$", "", name.split(".")[0])
        kind, _, choices = rest.partition(":")
        if name in ("InCombat", "IfUpgraded"):
            return " " + (choices or rest).replace("|", " ") + " "
        if kind in ("plural", "cond", "choose") or "|" in rest:
            return f" {name} {choices.replace('|', ' ')} "
        return " energy " if "energyIcons" in rest else f" {name} "

    while inner.search(text):
        text = inner.sub(resolve, text)
    return text


def words_of(text):
    return {word for word in re.findall(r"[a-z]+", plain_text(text).casefold()) if len(word) > 1} - STOPWORDS


def build_words(tables, vocab, existing):
    """{"words": every listed word, and for each of TEXTS one list of word numbers per name in vocab}."""
    found = {}
    for label in TEXTS:
        table = json.loads((tables / SOURCES[label][0]).read_text(encoding="utf-8"))
        found[label] = {}
        for key, title in table.items():
            if key.endswith(".title") and key.count(".") == 1:
                text = table.get(key[: -len("title")] + "description", "")
                found[label].setdefault(title.strip().casefold(), set()).update(words_of(text))
    everything = {word for texts in found.values() for words in texts.values() for word in words}

    def singular(word):
        return word[:-1] if word.endswith("s") and word[:-1] in everything else word

    found = {label: {name: {singular(word) for word in words} for name, words in texts.items()}
             for label, texts in found.items()}
    counts = Counter(word for texts in found.values() for words in texts.values() for word in words)
    words = merge(existing.get("words", []), {word for word, count in counts.items() if count >= MIN_TEXTS})
    position = {word: i for i, word in enumerate(words)}
    return {"words": words, **{
        label: [sorted(position[word] for word in found[label].get(name.casefold(), ()) if word in position)
                for name in vocab[label]] for label in TEXTS}}


def names_from_table(path, suffix):
    """The values of keys like 'STRIKE_IRONCLAD.title': one entry's display name.

    Only top-level entries count: 'AEONGLASS.name' is a monster, but
    'AEONGLASS.moves.EBB.title' is one of its moves.
    """
    table = json.loads(path.read_text(encoding="utf-8"))
    return {value.strip() for key, value in table.items()
            if key.endswith(suffix) and key.count(".") == 1 and value.strip()}


def event_option_keys(path):
    """Event options are sent with their text_key, e.g. 'NEOW.pages.INITIAL.options.KALEIDOSCOPE'.

    The table has '<that key>.title' for each one; the encoder looks the key up.
    """
    table = json.loads(path.read_text(encoding="utf-8"))
    return {key[: -len(".title")] for key in table
            if key.endswith(".title") and ".options." in key}


def merge(existing, found):
    """existing in its order, then whatever is new in found, sorted."""
    known = {name.casefold() for name in existing}
    return list(existing) + sorted(name for name in found if name.casefold() not in known)


def main():
    tables = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TABLES
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT
    if not tables.is_dir():
        sys.exit(f"No text tables at {tables}. Build the host first (sts2-build).")

    vocab = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    for name, (file, suffix) in SOURCES.items():
        vocab[name] = merge(vocab.get(name, []), names_from_table(tables / file, suffix))
    vocab["event_option"] = merge(vocab.get("event_option", []), event_option_keys(tables / "events.json"))

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(vocab, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {output}: " + ", ".join(f"{k} {len(v)}" for k, v in vocab.items()))

    words_file = output.with_name("words.json")
    existing = json.loads(words_file.read_text(encoding="utf-8")) if words_file.exists() else {}
    words = build_words(tables, vocab, existing)
    lines = [f" {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}" for key, value in words.items()]
    words_file.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
    print(f"Wrote {words_file}: {len(words['words'])} words")


if __name__ == "__main__":
    main()
