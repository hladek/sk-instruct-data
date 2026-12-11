"""Convert the nine pinned skLEP training splits to instruction/input/output JSONL."""

import argparse
import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

from huggingface_hub import hf_hub_download

REVISION = "10549a8c63542e6a0db4fcf5fcdc29b3e1b8c4e9"
COUNTS = {
    "hate-speech": 10531, "sentiment-analysis": 3560, "ner-wikigoldsk": 4687,
    "ner-uner": 8483, "pos": 8483, "question-answering": 71999, "rte": 2490,
    "nli": 392702, "sts": 5604,
}
LABELS = {
    "hate-speech": {"0": "nie", "1": "áno"},
    "sentiment-analysis": {"0": "negatívny", "1": "pozitívny"},
    "rte": {"0": "áno", "1": "nie"},
    "nli": {"0": "vyplýva", "1": "neutrálny vzťah", "2": "protirečenie"},
}


def instructions(path):
    defaults = Path(__file__).with_name("instructions.sk.json")
    prompts = json.loads(defaults.read_text(encoding="utf-8"))
    if path:
        overrides = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError("Instruction overrides must be a JSON object")
        prompts.update(overrides)
    if prompts.keys() != COUNTS.keys():
        raise ValueError(f"Unknown or missing tasks: {prompts.keys() ^ COUNTS.keys()}")
    for task, prompt in prompts.items():
        variants = [prompt] if isinstance(prompt, str) else prompt
        if not isinstance(variants, list) or not variants or not all(
            isinstance(text, str) and text.strip() for text in variants
        ):
            raise ValueError(f"Expected a prompt or a nonempty list of prompts for {task}")
        prompts[task] = variants
    return prompts


def dump(value):
    return json.dumps(value, ensure_ascii=False)


def convert(task, row):
    if task in ("hate-speech", "sentiment-analysis"):
        return row["text"], LABELS[task][str(row["label"])]
    if task in ("nli", "rte"):
        first, second = ("premise", "hypothesis") if task == "nli" else ("text1", "text2")
        return ("Premisa: " + row[first] + "\nHypotéza: " + row[second],
                LABELS[task][str(row["label"])])
    if task == "sts":
        score = row["similarity_score"]
        if not 0 <= float(score) <= 5:
            raise ValueError("Score outside source scale")
        return "Veta 1: " + row["sentence1"] + "\nVeta 2: " + row["sentence2"], str(score)
    if task == "question-answering":
        answers = row["answers"]["text"]
        if not isinstance(answers, list):
            raise ValueError("Expected an answer list")
        answer = next(a for a in answers if a.strip()) if answers else "V texte sa odpoveď nenachádza."
        return "Kontext: " + row["context"] + "\nOtázka: " + row["question"], answer
    tokens = row["tokens"]
    tags = row["pos_tags" if task == "pos" else "ner_tags_text"]
    if not isinstance(tokens, list) or not isinstance(tags, list) or len(tokens) != len(tags):
        raise ValueError("Expected one gold tag per token")
    return dump(tokens), dump(tags)


def generate(output, prompts, source_dir, seed=None):
    rng = random.Random(seed)
    with NamedTemporaryFile(dir=output.parent, delete=False, mode="w", encoding="utf-8") as writer:
        temp = Path(writer.name)
    try:
        with temp.open("w", encoding="utf-8") as writer:
            for task, expected in COUNTS.items():
                suffix = "jsonl" if task.startswith("ner-") or task == "pos" else "json"
                filename = f"{task}/train.{suffix}"
                source = source_dir / filename if source_dir else Path(hf_hub_download(
                    "slovak-nlp/sklep", filename, repo_type="dataset", revision=REVISION))
                count = 0
                with source.open(encoding="utf-8") as reader:
                    for count, line in enumerate(reader, 1):
                        try:
                            data, target = convert(task, json.loads(line))
                            if not all(isinstance(s, str) and s.strip() for s in (data, target)):
                                raise ValueError("Expected nonblank input and output")
                            record = {"instruction": rng.choice(prompts[task]), "input": data, "output": target}
                            writer.write(dump(record) + "\n")
                        except (KeyError, ValueError, TypeError, AttributeError, StopIteration) as exc:
                            raise ValueError(f"{filename}, row {count}: {exc}") from exc
                if count != expected:
                    raise ValueError(f"{filename}: expected {expected} rows, found {count}")
                print(f"{task}: {count}")
        with temp.open(encoding="utf-8") as reader:
            for count, line in enumerate(reader, 1):
                record = json.loads(line)
                if record.keys() != {"instruction", "input", "output"} or not all(
                    isinstance(value, str) for value in record.values()
                ):
                    raise ValueError(f"Invalid output record at line {count}")
        if count != sum(COUNTS.values()):
            raise ValueError(f"Unexpected output count: {count}")
        temp.replace(output)
        print(f"Wrote {count} records to {output}")
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instructions", type=Path, help="JSON object mapping tasks to a prompt or a list of prompts")
    parser.add_argument("--output", type=Path, default=Path("sklep-train.jsonl"))
    parser.add_argument("--source-dir", type=Path, help="Local copy of the pinned dataset repository")
    parser.add_argument("--seed", type=int, help="Seed for reproducible random prompt selection")
    args = parser.parse_args()
    generate(args.output, instructions(args.instructions), args.source_dir, args.seed)
