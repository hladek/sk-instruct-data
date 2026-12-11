"""Convert three pinned SKMTEB training splits to instruction/input/output JSONL."""

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from huggingface_hub import hf_hub_download


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    filename: str
    rows: int
    task: str


SOURCES = (
    Source(
        "NaiveNeuron/slovaksum", "85d6b32f2762313714618171b9d1a65eb7408835",
        "slovaksum-train.csv", 165_298, "summarization",
    ),
    Source(
        "NaiveNeuron/SMESum", "c5a6521a4ddce3450fb04ba218623681a9189c6d",
        "data/train.jsonl", 64_001, "summarization",
    ),
    Source(
        "NaiveNeuron/DemagogSK", "a252b79ecf3901834de3c5bcd0b11c6de3e60244",
        "data/train.jsonl", 12_297, "fact-checking",
    ),
)
VERDICTS = ("Pravda", "Nepravda", "Zavádzajúce", "Neoveriteľné")
VERDICT_OPTIONS = ", ".join(f"„{verdict}“" for verdict in VERDICTS)
DEFAULT_PROMPTS = {
    "summarization": (
        "Stručne zhrň hlavné informácie z článku.",
        "Napíš krátke zhrnutie článku v slovenčine.",
        "Vystihni najdôležitejšie body článku v stručnom súhrne.",
    ),
    "fact-checking": (
        f"Posúď pravdivosť výroku. Odpovedz jedným hodnotením z možností {VERDICT_OPTIONS}.",
        f"Zaraď výrok podľa jeho pravdivosti. Vyber jednu z možností {VERDICT_OPTIONS}.",
        f"Uveď, aké hodnotenie patrí výroku. Napíš iba jednu z možností {VERDICT_OPTIONS}.",
    ),
}


def load_prompts(path):
    prompts = DEFAULT_PROMPTS.copy()
    if path is None:
        return prompts

    overrides = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(overrides, dict):
        raise ValueError("Instruction overrides must be a JSON object")
    for task, prompt in overrides.items():
        if task not in prompts:
            raise ValueError(f"Unknown task: {task}")
        variants = [prompt] if isinstance(prompt, str) else prompt
        if not isinstance(variants, list) or not variants or not all(
            isinstance(text, str) and text.strip() for text in variants
        ):
            raise ValueError(f"Expected a prompt or a nonempty list of prompts for {task}")
        prompts[task] = variants
    return prompts


def required_text(row, field):
    value = row[field]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonblank text in {field!r}")
    return value


def convert(source, row):
    if source.task == "fact-checking":
        verdict = required_text(row, "verdict")
        if verdict not in VERDICTS:
            raise ValueError(f"Unknown verdict: {verdict!r}")
        return required_text(row, "statement"), verdict

    if source.filename.endswith(".csv"):
        return required_text(row, "text"), required_text(row, "sum")

    document = required_text(row, "document")
    title = required_text(row, "title")
    introduction = row["introduction"]
    if not isinstance(introduction, str):
        raise ValueError("Expected text in 'introduction'")
    summary = f"{title}\n{introduction}" if introduction.strip() else title
    return document, summary


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as reader:
        if path.suffix == ".csv":
            yield from csv.DictReader(reader, strict=True)
        else:
            yield from map(json.loads, reader)


def generate(output, prompts, source_dir, seed=None):
    rng = random.Random(seed)
    with NamedTemporaryFile(
        dir=output.parent, delete=False, mode="w", encoding="utf-8", newline="\n"
    ) as writer:
        temp = Path(writer.name)

    try:
        with temp.open("w", encoding="utf-8", newline="\n") as writer:
            for source in SOURCES:
                name = f"{source.repo}/{source.filename}"
                path = source_dir / name if source_dir is not None else Path(hf_hub_download(
                    source.repo, source.filename, repo_type="dataset", revision=source.revision,
                    token=False,
                ))
                count = 0
                try:
                    for row in read_rows(path):
                        data, target = convert(source, row)
                        record = {
                            "instruction": rng.choice(prompts[source.task]),
                            "input": data,
                            "output": target,
                        }
                        writer.write(json.dumps(record, ensure_ascii=False) + "\n")
                        count += 1
                except (csv.Error, KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{name}, row {count + 1}: {error}") from error
                if count != source.rows:
                    raise ValueError(f"{name}: expected {source.rows} rows, found {count}")
                print(f"{source.repo}: {count}")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)

    print(f"Wrote {sum(source.rows for source in SOURCES)} records to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instructions", type=Path, help="JSON file with Slovak prompt overrides")
    parser.add_argument("--output", type=Path, default=Path("skmteb-train.jsonl"))
    parser.add_argument("--source-dir", type=Path, help="Directory holding local dataset files")
    parser.add_argument("--seed", type=int, help="Seed for reproducible random prompt selection")
    args = parser.parse_args()

    # SlovakSum contains article fields longer than csv's default limit.
    csv.field_size_limit(2**30)
    generate(args.output, load_prompts(args.instructions), args.source_dir, args.seed)


if __name__ == "__main__":
    main()
