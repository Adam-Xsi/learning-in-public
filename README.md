# learning-in-public

A public study log for a 12-week path toward superintelligence (SI), from January 4 to March 28, 2027. Each week adds runnable Python code and a short note on what was understood, so the learning can be checked rather than only read. The route goes from mathematics to classical machine learning, neural networks, transformers, reinforcement learning, scaling laws, alignment and SI theory, and ends with a final project built on [process-simulator](https://github.com/Adam-Xsi/process-simulator).

## Roadmap

| Week | Dates (2027) | Topic | Folder | Status |
| --- | --- | --- | --- | --- |
| 1 | Jan 4 - 10 | Linear algebra for ML | [week-01-linear-algebra](week-01-linear-algebra/) | next |
| 2 | Jan 11 - 17 | Calculus and probability | [week-02-calculus-probability](week-02-calculus-probability/) | planned |
| 3 | Jan 18 - 24 | Classical machine learning | [week-03-classical-ml](week-03-classical-ml/) | planned |
| 4 | Jan 25 - 31 | Neural networks from the inside | [week-04-neural-networks](week-04-neural-networks/) | planned |
| 5 | Feb 1 - 7 | Deep learning in practice | [week-05-deep-learning](week-05-deep-learning/) | planned |
| 6 | Feb 8 - 14 | Transformers | [week-06-transformers](week-06-transformers/) | planned |
| 7 | Feb 15 - 21 | Building a small GPT | [week-07-small-gpt](week-07-small-gpt/) | planned |
| 8 | Feb 22 - 28 | Reinforcement learning and agents | [week-08-rl-agents](week-08-rl-agents/) | planned |
| 9 | Mar 1 - 7 | Scaling laws, reasoning and the frontier | [week-09-scaling-laws](week-09-scaling-laws/) | planned |
| 10 | Mar 8 - 14 | AI alignment and safety | [week-10-alignment](week-10-alignment/) | planned |
| 11 | Mar 15 - 21 | Superintelligence (SI) theory | [week-11-si-theory](week-11-si-theory/) | planned |
| 12 | Mar 22 - 28 | Final project | [week-12-final-project](week-12-final-project/) | planned |

## Weekly format

Each week folder follows [templates/week-template.md](templates/week-template.md):

1. Goal - what the week should make clear.
2. Resources - the courses, books and papers used.
3. Code - the Python practice and how to run it.
4. What I learned - a short summary in my own words.
5. Open questions - what is still unclear and carries over to later weeks.

## Related repositories

| Repository | Purpose | Status |
| --- | --- | --- |
| [process-simulator](https://github.com/Adam-Xsi/process-simulator) | Model of semiconductor etching and deposition; source of data for several weeks and the base of the week 12 final project | live |
| [GS-Agents](https://github.com/Adam-Xsi/GS-Agents) | An agent built around an existing language model that plans steps and uses tools | first version |
| [physics-playground](https://github.com/Adam-Xsi/physics-playground) | Physics simulations with numerical methods, checked against analytical solutions | first version |
| [si-forecast-lab](https://github.com/Adam-Xsi/si-forecast-lab) | Charts of AI progress forecasts and the law of accelerating returns, with sources | first version |
| [attention-lab](https://github.com/Adam-Xsi/attention-lab) | A small GPT trained from scratch, with a [browser demo](https://adam-xsi.github.io/attention-lab/) of every attention head | first version |

The small GPT for weeks 6-7 is built in [attention-lab](https://github.com/Adam-Xsi/attention-lab). Notes for those weeks stay in this repository.

## Structure

```
learning-in-public/
  README.md
  LICENSE
  requirements.txt
  templates/
    week-template.md
  week-01-linear-algebra/
    README.md
    linalg.py
    week01.py
    test_week01.py
    week01_figure.png
  week-02-calculus-probability/
  ...
  week-12-final-project/
```

## How to run

The pinned dependencies in `requirements.txt` need Python 3.12 or newer.

```bash
git clone https://github.com/Adam-Xsi/learning-in-public.git
cd learning-in-public
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python week-01-linear-algebra/week01.py
python -m pytest
```

## License

[MIT](LICENSE) (c) 2026 Adam-Xsi
