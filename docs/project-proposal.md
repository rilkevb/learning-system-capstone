# Capstone Step 3: Project Proposal

**Project:** AI-supported learning system
**GitHub repo:** https://github.com/rilkevb/learning-system-capstone
**Google Doc (for mentor comments):** [add link]

## Problem

Notes alone don't show what I understand or what to study next.  I keep notes, quizzes and flashcards in one vault, but I still guess which concepts are weak.  Flashcard apps schedule single cards, not concepts.  A concept I half know can hide behind the few cards I happen to remember.  And concepts aren't islands.  Knowing a concept without its prerequisites, or without how it links to the next one, means I can't use it.

Goal: not just what I'll remember today.  Use the concept map's links to evaluate how well a student moves through the domain.  Which concepts hold up the ones built on them.  Where a weak link blocks the path.  What to study next to keep moving.

## Why it matters

Forgetting is the default.  Spaced, well-timed review beats rereading.  Bad timing costs time: too early wastes a review, too late means relearning.  Most students in a long course hits this.  Apps like Anki and Duolingo time single cards well but they don't tie that to a map of concepts built from the student's own notes.  A concept map shows how ideas connect, so it can show where a student gets stuck, not just what they forgot.

## Data

Three public spaced repetition datasets, linked in the repo (not copied).

- **Duolingo** (Settles & Meeder 2016): ~13M learning traces.
- **Anki `anki-revlogs-10k`**: review logs from 10,000 users.
- **MaiMemo** (Ye et al. 2022): vocabulary review logs.

All three are clean, tabular logs published with papers and documented formats.  Same shape: item, review history, recalled or not.  My vault adds the concept map: the links between concept notes, and which cards belong to which concept.  The public datasets don't have this.  My notes stay local.

## Approach

1. **Baselines.**  Leitner boxes and half-life regression (HLR).
2. **Recall model.**  Logistic regression and gradient-boosted trees.  Features: time since last review, number of reviews, past accuracy, item difficulty.  Target: recalled yes/no.
3. **Evaluate.**  Log loss, AUC, MAE.  Split by learner, so the model is tested on people it hasn't seen.  Compare to FSRS, the open-source state of the art.
4. **Mastery per concept.**  Average predicted recall of each concept's cards.
5. **Move through the domain.**  Use the concept map's links (prerequisite, part of, related).
   - **Readiness:** a concept's own mastery plus its prerequisites'.
   - **Bottlenecks:** weak concepts that many others depend on.
   - **Paths:** score a route, e.g. Logistic regression → Evaluation metrics → Hyperparameter tuning, by its weakest link.
6. **Review picks.**  Bottlenecks first, prerequisites before what depends on them.
7. **Check it.**  Do the map scores predict how I do on mixed quizzes that cross concepts better than per-concept recall alone?
8. **Output.**  Notebooks plus a small local script that scores my vault and colours my learning maps.

Classic ML on tabular data, so it fits the course.

## Compute estimate (to confirm with mentor)

- **Duolingo:** 361 MB gzipped CSV.  Fits in pandas on a 16 GB laptop if I load only the columns I need.  Otherwise sample.
- **Anki:** large.  Start with a random sample of users (e.g. 500), then scale.
- **MaiMemo:** check size after download.  Sample if needed.
- **Training:** logistic regression and LightGBM on CPU, minutes per run.  No GPU.  Colab as backup.
- **Disk:** raw files plus Parquet copies, local only.  [add GB after download]

## Ethics

- **Privacy.**  My notes and review history stay on my machine.  Nothing personal goes in the repo.  Public datasets are used as published, under their licenses.
- **Bias.**  Training data is mostly language vocabulary.  ML concepts may be forgotten differently.  Test on my own data before trusting scores, and report where it fails.
- **Over-trust.**  A mastery score is an estimate, not a grade.  Show why (last review, recall rate) and let me override it.
- **Motivation.**  Low scores can discourage.  Show growth, not just gaps.
- **Other learners.**  Any shared version is opt-in and local-first.
