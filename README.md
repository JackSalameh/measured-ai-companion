# Measured AI: companion files

Workbench programs and data for the *Measured AI* book series by Jack Salameh:

- Volume I, *Beginner's Journey Into AI*
- Volume II, *Intermediate Mastery*
- Volume III, *Professional Strategies*

## Download

Download everything as one zip file:
<https://github.com/JackSalameh/measured-ai-companion/archive/refs/heads/main.zip>

Unzip it in a folder you back up and keep the folder structure as it is: several programs
read the shared data in `workbench/data`, and some chapters reuse a program from an earlier
chapter. If you use Git, `git clone https://github.com/JackSalameh/measured-ai-companion`
instead, and `git pull` later to receive corrections.

## Folder structure

```text
measured-ai-companion/
  requirements.txt     the library versions Volumes II and III were tested with
  book1/
    ch01/workbench/    one folder per chapter: the programs, their test file,
    ch02/workbench/    any input files, and expected/ (the exact output each
    ...                program must print, with its SHA-256 checksum)
    ch16/workbench/
  book2/
    check_setup.py     Volume II software check (versions and one program per project)
    ch01/workbench/    ... ch17/workbench/, same layout as book1
  book3/
    check_setup.py     Volume III software check
    series_paths.py    lets Volume III programs find files of Volumes I and II
    ch01/workbench/    ... ch18/workbench/, same layout as book1
  workbench/
    data/              the series datasets shared by several chapters:
                       generators, DATA_CARD.md, and out/ (tickets, ledger,
                       signal features, with checksums)
```

## Run a program

You need Python 3.10 or later. Open a terminal in a chapter's `workbench` folder and type,
for example:

```text
cd book1/ch05/workbench
python wb1_5_a_gradient.py         (Windows)
python3 wb1_5_a_gradient.py        (macOS, Linux)
```

Compare what the program prints with the file of the same name in `expected/`. The book's
Workbench Setup Guide explains what to check if they differ.

- **No network and no API key are needed.** The chapters on language models (9, 10, 13 and
  14) replay recorded model answers from the files in their folder. Each chapter explains
  how to switch to a live model of your choice.
- **Extra tools, only where a chapter says so:** `pytest` to run the tests
  (`python -m pip install pytest`); Git for chapter 13; the package `mistral-common`
  for the optional tokenizer example `ex9_tokens.py` in chapter 9.

## Check everything at once

With `pytest` installed, run this in the top folder:

```text
python -m pytest book1 workbench
```

Or run the capstone's portfolio runner, which runs every chapter's checks and prints a table:

```text
cd book1/ch16/workbench
python wb1_16_a_portfolio_runner.py
```

## Volume III

Install or update the libraries in the top folder (Volume III adds scikit-learn), then run its
software check:

```text
python -m pip install -r requirements.txt        (python3 on macOS and Linux)
python book3/check_setup.py
```

Every line must say *match*. Volume III reuses programs and data of Volumes I and II, so keep
the three folders together. To run every check of all three volumes and print one table, run
the portfolio runner of chapter 18 (about half an hour):

```text
cd book3/ch18/workbench
python wb3_18_a_portfolio_runner.py
```

Chapters 7 and 8 have checks that use the CWRU bearing data of Volume II (see below); without
it they are skipped. The language-model chapters replay recorded runs, so no network, server or
key is needed. Some iterative fits print their last digit differently under other numerical
library builds; the outputs were produced with one thread (`OPENBLAS_NUM_THREADS=1`).

## Contents of Volume III

| Folder | Chapter |
|---|---|
| `book3/ch01/workbench` | 1. Learning theory and scaling |
| `book3/ch02/workbench` | 2. Architectures beyond the plain transformer |
| `book3/ch03/workbench` | 3. Training pipelines |
| `book3/ch04/workbench` | 4. Adaptation and fine-tuning |
| `book3/ch05/workbench` | 5. Reasoning models and test-time compute |
| `book3/ch06/workbench` | 6. Foundation models beyond text |
| `book3/ch07/workbench` | 7. Industrial signal AI at scale |
| `book3/ch08/workbench` | 8. Interpretability and hallucination |
| `book3/ch09/workbench` | 9. Inference economics and serving |
| `book3/ch10/workbench` | 10. Graph engineering: architecture of agentic systems |
| `book3/ch11/workbench` | 11. LLMOps, observability and release |
| `book3/ch12/workbench` | 12. Advanced evaluation and assurance |
| `book3/ch13/workbench` | 13. Security and adversarial robustness |
| `book3/ch14/workbench` | 14. Governance, risk and compliance |
| `book3/ch15/workbench` | 15. Law, intellectual property and global regimes |
| `book3/ch16/workbench` | 16. Evidence, records and accountability for AI work |
| `book3/ch17/workbench` | 17. Economics, adoption and operating models |
| `book3/ch18/workbench` | 18. Professional capstone and the road ahead |

## Volume II

Install the libraries once, in the top folder:

```text
python -m pip install -r requirements.txt        (python3 on macOS and Linux)
python book2/check_setup.py
```

The software check prints the library versions and runs one program from each of the three
portfolio projects; every line must say *match*. To run every Volume II check and print one
table, run the portfolio runner of chapter 17:

```text
cd book2/ch17/workbench
python wb2_17_b_portfolio_runner.py
```

Chapters 3 to 5 use the public Case Western Reserve University bearing data, which is not stored
here: `book2/ch03/workbench/get_cwru.py` downloads it, and the environment variable
`MEASUREDAI_CWRU` tells the programs where it is. Without it, those checks are skipped. The
language-model chapters (8 to 16) replay recorded runs of a small local model from the files in
their folders, so no network, server or key is needed.

## Contents of Volume II

| Folder | Chapter |
|---|---|
| `book2/ch01/workbench` | 1. Machine-learning pipelines |
| `book2/ch02/workbench` | 2. Signals for AI |
| `book2/ch03/workbench` | 3. Condition monitoring with machine learning |
| `book2/ch04/workbench` | 4. Deep learning in practice |
| `book2/ch05/workbench` | 5. Uncertainty and evaluation of models |
| `book2/ch06/workbench` | 6. Analytics for ledgers |
| `book2/ch07/workbench` | 7. Transformers in depth |
| `book2/ch08/workbench` | 8. Local models and inference basics |
| `book2/ch09/workbench` | 9. Context engineering and structured output |
| `book2/ch10/workbench` | 10. Retrieval-augmented generation |
| `book2/ch11/workbench` | 11. Document and multimodal AI |
| `book2/ch12/workbench` | 12. Agents: tools, harnesses and loops |
| `book2/ch13/workbench` | 13. AI-assisted software engineering |
| `book2/ch14/workbench` | 14. Evaluating language-model systems |
| `book2/ch15/workbench` | 15. Building, shipping and observing |
| `book2/ch16/workbench` | 16. Security, privacy and reliability |
| `book2/ch17/workbench` | 17. Capstones and decisions |

## Contents of Volume I

| Folder | Chapter |
|---|---|
| `book1/ch01/workbench` | 1. What AI is, and what it is not |
| `book1/ch02/workbench` | 2. Lineage: how the ideas evolved |
| `book1/ch03/workbench` | 3. Data and representation |
| `book1/ch04/workbench` | 4. Numbers, probability and uncertainty |
| `book1/ch05/workbench` | 5. How machines learn |
| `book1/ch06/workbench` | 6. Neural networks |
| `book1/ch07/workbench` | 7. Seeing, hearing and sensing |
| `book1/ch08/workbench` | 8. How language models work |
| `book1/ch09/workbench` | 9. The provider landscape and choosing a tool |
| `book1/ch10/workbench` | 10. Prompting as a skill |
| `book1/ch11/workbench` | 11. Verifying AI output |
| `book1/ch12/workbench` | 12. Research and learning with AI |
| `book1/ch13/workbench` | 13. AI for code and tooling |
| `book1/ch14/workbench` | 14. AI for documents and data |
| `book1/ch15/workbench` | 15. Using AI responsibly |
| `book1/ch16/workbench` | 16. Capstone and roadmap |
| `workbench/data` | Series datasets used from chapter 3 onward |

All data are synthetic or fictional; the data card in `workbench/data/DATA_CARD.md`
describes each dataset.

## Licence

The programs are released under the MIT licence (see `LICENSE`). The book text is not part
of this repository and remains © 2026 Jack Salameh, all rights reserved.
