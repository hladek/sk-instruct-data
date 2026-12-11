# Slovak instruction-tuning datasets

Generate Slovak instruction-tuning data from skLEP or SKMTEB training splits. Both converters write one UTF-8 JSONL record per source row.

## Generate the skLEP instruction dataset

[convert_sklep.py](convert_sklep.py) generates 508,539 examples from all nine tasks in a pinned [skLEP dataset revision](https://huggingface.co/datasets/slovak-nlp/sklep/tree/10549a8c63542e6a0db4fcf5fcdc29b3e1b8c4e9).

From the repository root, create a virtual environment and run the converter with uv.

```bash
uv venv .venv
uv pip install --python .venv/bin/python huggingface_hub
uv run --python .venv/bin/python convert_sklep.py --seed 42
```

The converter downloads the training files from Hugging Face, checks the per-task counts, and writes `sklep-train.jsonl` after validating every output record. To use a local copy of the pinned dataset, pass `--source-dir /path/to/sklep` pointing to the directory containing the task folders.

## Record format

Each line has three string fields. A sentiment example might look like this:

```json
{"instruction":"Urči sentiment recenzie. Odpovedz slovom „pozitívny“ alebo „negatívny“.","input":"Obsluha bola výborná.","output":"pozitívny"}
```

For the NER and POS tasks, the input string contains a JSON array of tokens and the output string contains the corresponding array of tags. Other tasks use text inputs and produce a class label, an extractive answer, or a similarity score.

## Customize the skLEP prompts

The converter chooses uniformly from three Slovak prompts per task and samples once per record. Use a seed to repeat the same choices, or omit it for a fresh draw. The task names and default prompts are in [instructions.sk.json](instructions.sk.json).

To replace the prompts for selected tasks, save a JSON object such as the following as `prompts.json`. Each value can be a single instruction or a nonempty list of alternatives. Use the same answer labels and formats as the corresponding default prompts.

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
uv run --python .venv/bin/python convert_sklep.py --instructions prompts.json --seed 42 --output custom-train.jsonl
```

## Generate the SKMTEB instruction dataset

[convert_skmteb.py](convert_skmteb.py) generates 241,596 examples in the same `instruction`, `input`, and `output` format. From the repository root, run:

```bash
uv venv --allow-existing .venv
uv pip install --python .venv/bin/python huggingface_hub
uv run --python .venv/bin/python convert_skmteb.py --seed 42
```

| Training source | Rows | Task |
| --- | ---: | --- |
| NaiveNeuron/slovaksum | 165,298 | Summarize the article. The target is its reference summary. |
| NaiveNeuron/SMESum | 64,001 | Summarize the article. The target is its headline and introduction, or its headline alone when the introduction is blank. |
| NaiveNeuron/DemagogSK | 12,297 | Classify a statement using its original verdict (`Pravda`, `Nepravda`, `Zavádzajúce`, or `Neoveriteľné`). |

The converter downloads the pinned training files and checks each source's row count before replacing `skmteb-train.jsonl`. Use `--output PATH` to choose another destination. For a local copy, pass `--source-dir DIR` and place the training files under `DIR` at `NaiveNeuron/slovaksum/slovaksum-train.csv`, `NaiveNeuron/SMESum/data/train.jsonl`, and `NaiveNeuron/DemagogSK/data/train.jsonl`.

The converter chooses one of three default Slovak prompts per record for each task. Use `--seed` to reproduce the prompt choices. To override the defaults, pass `--instructions PATH` with a JSON object using the keys `summarization` and `fact-checking`. Each override can be a nonblank string or a nonempty array of nonblank strings. Omit a key to keep that task's defaults.
