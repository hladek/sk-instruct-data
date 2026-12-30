# Slovak instruction-tuning datasets

This repository prepares training data for instruction-tuning language models in Slovak. Each converter pairs a Slovak instruction with the source input and its reference answer, then writes one UTF-8 JSONL record per training example.

| Dataset | Converter | Examples | Tasks |
| --- | --- | ---: | --- |
| skLEP | [convert_sklep.py](convert_sklep.py) | 508,539 | Sentiment analysis, hate speech detection, named entity recognition, part-of-speech tagging, question answering, textual entailment, natural language inference, and semantic textual similarity |
| SKMTEB | [convert_skmteb.py](convert_skmteb.py) | 241,596 | Article summarization and fact-checking |

## Installation

With Git, Python, and `uv` installed, clone the repository and install its dependencies into a virtual environment.

```bash
git clone https://github.com/hladek/sk-instruct-data.git
cd sk-instruct-data
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Run the converters

From the repository root, run either command or both.

```bash
uv run --python .venv/bin/python convert_sklep.py --seed 42
uv run --python .venv/bin/python convert_skmteb.py --seed 42
```

The converters download pinned training files from Hugging Face and check the expected row counts before saving the final output. By default, they write `sklep-train.jsonl` and `skmteb-train.jsonl`, respectively, in the current directory. Use `--output PATH` to choose another file. Use the same `--seed` to reproduce prompt choices, or omit it for a fresh draw.

### Use local training files

For skLEP, point `--source-dir` at a local copy of the [pinned dataset revision](https://huggingface.co/datasets/slovak-nlp/sklep/tree/10549a8c63542e6a0db4fcf5fcdc29b3e1b8c4e9). Keep the training files in their task folders, as in `sentiment-analysis/train.json` and `pos/train.jsonl`.

```bash
uv run --python .venv/bin/python convert_sklep.py --source-dir /path/to/sklep --seed 42
uv run --python .venv/bin/python convert_skmteb.py --source-dir /path/to/skmteb --seed 42
```

For SKMTEB, place the pinned training files under `--source-dir` using the paths below.

| Relative path | Rows | Reference answer |
| --- | ---: | --- |
| `NaiveNeuron/slovaksum/slovaksum-train.csv` | 165,298 | The article's reference summary |
| `NaiveNeuron/SMESum/data/train.jsonl` | 64,001 | The headline and introduction, or the headline alone when the introduction is blank |
| `NaiveNeuron/DemagogSK/data/train.jsonl` | 12,297 | The statement's original verdict (`Pravda`, `Nepravda`, `Zavádzajúce`, or `Neoveriteľné`) |

## Record format

Each line has three string fields. A sentiment example might look like this:

```json
{"instruction":"Urči sentiment recenzie. Odpovedz slovom „pozitívny“ alebo „negatívny“.","input":"Obsluha bola výborná.","output":"pozitívny"}
```

For the NER and POS tasks, the input string contains a JSON array of tokens and the output string contains the corresponding array of tags. Other tasks use text inputs and produce a class label, an extractive answer, or a similarity score.

## Customize the prompts

Both converters choose one of three default Slovak prompts per record for each task. Pass `--instructions PATH` with a JSON object to override selected tasks. Each value can be a nonblank string or a nonempty array of nonblank strings. Omit a key to keep that task's defaults. Use the same answer labels and formats as the corresponding default prompts.

### skLEP

The task names and default prompts are in [instructions.sk.json](instructions.sk.json). Save overrides such as these in `sklep-prompts.json`.

```json
{
  "hate-speech": "Obsahuje príspevok nenávistný prejav? Odpovedz „áno“ alebo „nie“.",
  "rte": [
    "Vyplýva hypotéza z premisy? Odpovedz „áno“ alebo „nie“.",
    "Ak možno hypotézu odvodiť z premisy, napíš „áno“. Inak napíš „nie“."
  ]
}
```

```bash
uv run --python .venv/bin/python convert_sklep.py --instructions sklep-prompts.json --seed 42 --output custom-train.jsonl
```

### SKMTEB

Use the keys `summarization` and `fact-checking`. The `summarization` override applies to both SlovakSum and SMESum. For example, save this override in `skmteb-prompts.json`.

```json
{
  "summarization": "Zhrň najdôležitejšie informácie z článku."
}
```

```bash
uv run --python .venv/bin/python convert_skmteb.py --instructions skmteb-prompts.json --seed 42 --output custom-skmteb-train.jsonl
```

## Acknowledgement

This work/research was carried out in the framework of CLARIN-SK infrastructure, the national node of the CLARIN-ERIC,
and was supported by the Ministry of Education, Research, Development and Youth of the Slovak Republic.
