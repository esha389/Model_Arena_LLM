
# LLM Arena: compare, evaluate and cost-check language models

A Streamlit app that helps you answer one question: **which LLM should I use for my task, and what will it really cost?**

Ask the same question to 2 or 3 models (Google Gemini and Groq), vote on the best answer in a **blind test**, and see tokens, cost and speed for every run. Every call is traced in **LangSmith**, and your votes are saved there as human feedback.

> Screenshot: add `docs/arena.png` here
>
> `![Model Arena](docs/arena.png)`

---

## Why I built this

Choosing a model by reading benchmark charts is not enough. A cheap model that fails often can cost more than an expensive one that gets it right. This project shows how to compare models on **quality, cost and speed together**, using your own questions.

It covers:

- How tokens turn into cost
- Human evaluation with a blind test (no brand bias)
- Tracing and feedback with LangSmith
- Comparing providers side by side with the same settings

---

## Features

| Tab                       | What it does                                                                                                                                                                                               |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Ask**             | Ask one model a question. Set provider, model, temperature, max tokens, top-p, top-k and system prompt from the sidebar. See input, output and total tokens, cost and latency, plus a worked cost example. |
| **Model Arena**     | Run the same question on 2 or 3 models. Answers appear in shuffled order, with names hidden in blind mode. Vote for the best one, or pick tie.                                                             |
| **Leaderboard**     | Win rate, average cost, cost per win, average time and average tokens for each model, with a chart.                                                                                                        |
| **Cost calculator** | Enter tokens per request and requests per day to estimate the cost per request, per day and per month (USD and INR).                                                                                       |
| **Run history**     | A table of your Ask runs in the current session with running totals.                                                                                                                                       |

**LangSmith integration**

- Every run is traced, with the model settings saved as metadata.
- Each Arena vote is sent to LangSmith as feedback under the name `arena_human_vote` (1 = winner, 0 = not chosen, 0.5 = tie).

---

## How it works

```
Question
   │
   ▼
Prompt template (system prompt + question)
   │
   ▼
Model: Google Gemini  or  Groq  (chosen per slot)
   │
   ├──► Answer text
   ├──► Token usage ──► Cost = tokens ÷ 1,000,000 × price per 1M tokens
   └──► Trace + metadata ──► LangSmith
                               ▲
Your vote (blind) ─────────────┘  saved as human feedback
```

**Cost formula**

```
input cost  = input tokens  ÷ 1,000,000 × input price per 1M tokens
output cost = output tokens ÷ 1,000,000 × output price per 1M tokens
total cost  = input cost + output cost
```

Prices are typed in by you, because they change often. Always copy the current prices from the provider's pricing page.

---

## Tech stack

- Python
- Streamlit (UI)
- LangChain (`langchain`, `langchain-google-genai`, `langchain-groq`)
- LangSmith (tracing and feedback)
- pandas (leaderboard)

---

## Setup

**1. Clone the repo**

```bash
git clone https://github.com/esha389/<your-repo-name>.git
cd <your-repo-name>
```

**2. Install packages**

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```
streamlit
pandas
python-dotenv
langchain
langchain-core
langchain-google-genai
langchain-groq
langsmith
```

**3. Add your keys**

Create a file called `.env` in the project folder (copy `.env.example`):

```
GOOGLE_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=langchain-poc
```

- Get a Gemini key from Google AI Studio.
- Get a Groq key from the Groq console.
- Get a LangSmith key from smith.langchain.com.

>  Never commit your `.env` file. Make sure `.gitignore` contains the line `.env`.

**4. Run the app**

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## How to use the Arena

1. Open the **Model Arena** tab.
2. For each slot, choose a provider (Google or Groq) and type the **exact model name**. Leave Model 3 empty for a 2-way test.
3. Type the **real price per 1M tokens** for each model.
4. Type your question and keep **Blind mode** on.
5. Click **Run Arena**, read the answers, and vote for the best one. Pick the answer that is correct, not the one that sounds the most confident.
6. After you vote, the model names, tokens, cost and time are revealed, and the leaderboard updates.

Model names change often. If you see a 404 error, check the provider's current model list. If you see a 429 error, you have hit a rate limit or quota, so wait a bit or choose another model.

**Tips for a fair test**

- Use the same settings for all models (the sidebar settings are shared).
- Use temperature 0 for questions with one correct answer.
- Try at least 10 different questions before trusting the leaderboard.
- Include trap questions: tricky reasoning, strict format instructions, and made-up facts to check for hallucination.

---

## Results

> Fill this table with your own measured numbers. Remove the example row.

| Model                               | Questions | Win rate | Avg cost / request | Avg time  |
| ----------------------------------- | --------- | -------- | ------------------ | --------- |
| _example: provider · model name_ | _N_     | _X%_   | _$0.0000_        | _0.0 s_ |

**What I learned**

- _Write 2 to 3 real findings from your own tests._

---

## Limitations

- Votes are stored in the Streamlit session, so they are cleared when you refresh the page. (They are also saved in LangSmith as feedback.)
- Human voting is subjective, and a small number of questions gives noisy results.
- Prices are entered manually and are not fetched automatically.
- Groq does not support top-k, so that setting only affects Google models.
- Models run one after another, so total waiting time grows with the number of models.

---

## Roadmap

- [ ] Golden test set with correct answers and **automatic scoring** (exact match, format check)
- [ ] **LLM-as-judge** scoring with a rubric
- [ ] Model **routing**: use a cheap model first and send hard cases to a stronger one
- [ ] Caching to avoid paying twice for the same question
- [ ] Save votes to a file or database
- [ ] More providers

---

## Project structure

```
.
├── app.py              # the Streamlit app
├── requirements.txt
├── .env.example
├── .gitignore
└── docs/
    └── arena.png       # screenshot
```

---

## Notes

This is a learning and portfolio project. Use only your own test questions and synthetic data. Do not paste real customer or company data into any model.

## License

MIT (add a `LICENSE` file if you want to share it publicly).
