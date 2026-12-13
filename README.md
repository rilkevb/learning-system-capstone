# Learning System Capstone

An AI-supported learning system.  A local, schema-based system that models what I understand as a graph of concepts and uses classic ML to score mastery per concept and pick what to review.

Springboard UCSD Machine Learning Engineering Bootcamp, capstone project.

## Datasets

All three are public spaced-repetition datasets.  None are copied into this repo; each is linked where it is published.

### 1. Duolingo spaced repetition data

~13 million learning traces from Duolingo users: who practiced which word, when, time since last practice, and how often they recalled it correctly.  Released with Settles & Meeder (2016) for half-life regression.  Used to train and test recall prediction.

- Data (Harvard Dataverse, 361 MB gzipped CSV): https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/N8XJME
- Code and format notes: https://github.com/duolingo/halflife-regression

### 2. Anki review logs (`anki-revlogs-10k`)

Review histories from 10,000 Anki users: card, timestamp, rating, and time between reviews.  Closest match to flashcard reviews in my own system, and big enough (well over 1M reviews) to scale the model.

- Data (Hugging Face): https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k

### 3. MaiMemo student memory logs

Memory behaviour logs from MaiMemo, a vocabulary-learning app: learner, word, review history (intervals and recall results) and the recall outcome of the next review.  Released with Ye et al. (2022), *A Stochastic Shortest Path Algorithm for Optimizing Spaced Repetition Scheduling*.  A third, independent source to check that the recall model generalizes beyond one app.

- Data (Hugging Face): https://huggingface.co/datasets/Maimemo/student-memory-logs
- Replication data (Harvard Dataverse): https://doi.org/10.7910/DVN/VAGUL0

## How they fit together

All three record the same thing: an item, a learner's review history, and whether they recalled it.  Together they train and test the recall model that scores mastery per concept and picks what to review next.

## Repo contents

- `README.md` – project summary and dataset links
- `notebooks/` – exploration of each dataset (to come)
