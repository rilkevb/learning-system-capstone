# Learning System Capstone

An AI-supported learning system.  A local, schema-based system that models what I understand as a graph of concepts and uses classic ML to score mastery per concept and pick what to review.

Springboard UCSD Machine Learning Engineering Bootcamp, capstone project.

## Repo contents

| Path | What it holds |
|---|---|
| `data/vault/` | Data exported from my own Obsidian learning vault (CSVs) |
| `data/samples/` | Samples of the two public datasets (full sets linked below) |
| `collect/export_vault.py` | Parses the vault into CSVs (read-only: never changes the vault) |
| `collect/download_public.py` | Downloads the public datasets and writes the samples |
| `notebooks/` | First exploration of each dataset |

## Datasets

1. **Duolingo spaced repetition data** (public).  ~13M learning traces released with Settles & Meeder (2016), *A Trainable Spaced Repetition Model for Language Learning*.
   - https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/N8XJME
   - https://github.com/duolingo/halflife-regression
2. **Anki review logs** (public).  Review histories from 10,000 Anki users.
   - https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k
3. **My learning vault** (own data, collected with code).  Notes (concept nodes), links (edges), flashcard reviews and quiz answers.

## How they fit together

The public datasets train the recall model.  My vault supplies the concept graph and my own reviews, so the model can score mastery per concept and pick what to review next.

## Reproduce

```bash
python collect/download_public.py          # public datasets -> data/raw/ (ignored) + data/samples/
python collect/export_vault.py /path/to/vault  # vault -> data/vault/*.csv
```
