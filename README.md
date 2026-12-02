# Conversational recommender simulation

This repository accompanies the paper "[How Much Should a Conversational Recommender System Converse?](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6481459)". It creates interactions between a conversational recommender and persona-based LLM buyers using the OpenAI API. The repo contains data for 40 persona categories, as well as the implemented catalogs and evaluation results for 10 of these categories. It supports two main modes of interaction: 1) an adaptive agent that decides when to recommend based on the interaction and 2) a controlled branching policy used in the paper, which evaluates how recommendations and downstream outcomes change as the buyer provides more information. 

The paper additionally contains scripts for generating the figures in the paper. 

## Setup
```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

### Quick start: generate the paper figures

From the repository root, run the following command to generate the simulation figures from the saved runs:

```bash
uv run python figures/generate_figures.py
```

This requires neither an API key nor a local catalog index. PDFs, PNGs, and numerical summaries are written to `figures/images/paper_figures/`.

To generate the six model panels in Figures 2–4, run `uv run python figures/generate_theory_figures.py`. This computes the curves directly from the model and writes the PDFs to the same folder.

Figure 8 uses all 44 saved runs. Repetitions are averaged within each persona, and each category receives equal weight within its group. Only the abandonment case study applies a 3% departure probability per question. See [`figures/README.md`](figures/README.md) for figure inputs and font setup.

### Setup for live evaluations

```bash
cp .env.example .env
# Set OPENAI_API_KEY in .env
```
Build the local indices before the first run, e.g.
```bash
uv run python scripts/build_index.py laptop
uv run python scripts/build_index.py air_purifier
```
Catalog edits or changes to `src/sandbox/product_text.py` require rebuilding the
affected index. 

## Run evaluations
Here are examples of the different commands you can run for different evaluations. 
```bash
# Adaptive policy, agent decides how many questions to ask
uv run python scripts/run_eval.py laptop --policy adaptive --n-personas 10

# Recommending immediately
uv run python scripts/run_eval.py laptop --policy rec --n-personas 10

# Ask exactly four configured questions, then recommend, 10 personas
uv run python scripts/run_eval.py laptop \
  --policy single_atr --numquestions 4 --n-personas 10

# One visible conversation plus hidden recommendation branches at depths 0...7
uv run python scripts/run_eval.py laptop \
  --policy branching_atr --numquestions 7 --n-personas 30 --assortment-size 3

# The same branching evaluation with live abandonment decisions before questions abandonment 
uv run python scripts/run_eval.py laptop \
  --policy branching_atr --numquestions 7 --n-personas 30 \
  --assortment-size 3 --endogenous-abandonment

# Run only persona-file positions 51 through 100 (inclusive)
uv run python scripts/run_eval.py laptop \
  --policy branching_atr --numquestions 7 --persona-range 51-100
```
The endogenous abandonment is very prompt-sensitive and not used in the paper, and is therefore off by default. The default concurrency is four, but setting --parallel higher can increase this. 

Both buyer and recommender models default to `gpt-6-luna`, and default to standard processing. Using  `OPENAI_SERVICE_TIER=flex` uses discounted flex-pricing, although it may sometimes be unavailable. Usage accounting records the tier returned by the API. Retryable API failures receive up to seven retries after the initial attempt.

## Recreating paper experiment runs

The results used in the paper live in `results/final/<category>/<run>/`:
ten repetitions each for laptops and air purifiers, and three each for bags,
gloves, briefcases, can openers, knives, headphones, humidifiers, and razors
(44 runs total). Every run contains 100
personas and branching checkpoints at depths 0–7, without endogenous abandonment.
`results/manifest.json` records the released run paths and SHA-256 hashes of
the retained transcripts and summaries. Each run is stored once.

To replicate the results, after completing Setup and building indices for all ten categories, rerun the
same experiment design from the repository root:
```bash
for category in laptop air_purifier bag glove briefcase opener knife headphones humidifier razor; do
  uv run python scripts/build_index.py "$category"
done

for category in laptop air_purifier bag glove briefcase opener knife headphones humidifier razor; do
  repetitions=3
  case "$category" in laptop|air_purifier) repetitions=10 ;; esac
  for repetition in $(seq 1 "$repetitions"); do
    OPENAI_SERVICE_TIER=default uv run python scripts/run_eval.py "$category" \
      --policy branching_atr --numquestions 7 --persona-range 1-100 \
      --buyer-model gpt-6-luna --recommender-model gpt-6-luna \
      --parallel 20 --dense-device cpu --max-turns 16 --retrieval-k 15 --assortment-size 3 \
      --fail-on-infrastructure-error --fail-on-protocol-error \
      --out-dir "results/reruns/${category}/repeat${repetition}"
  done
done
```
**Note that laptop and air purifier have 10 repetitions because they are used in the case study, to ensure results reflect less noise.**

Once the reruns complete, the new figures (preserving the existing paper results) can generated using this command. 
```bash
uv run python figures/generate_figures.py \
  --results-dir results/reruns \
  --output-dir figures/images/reruns
```
Use a fresh output directory for each rerun. These commands make paid API calls;
model outputs can vary across repetitions. The saved summaries record the source
and input hashes for the original experiments.

The original experiments were run on an institutional cluster, although follow-ons with added categories were run locally on a MacOS laptop. 

## Fixed question order

Each of the 10 categories set up for the simulation use a fixed question order for the seven-question evaluation. These were informally arranged through smaller tests of each category to ensure that questions that provided larger boosts to purchase rate and revenue (i.e. provided more valuable information) were asked earlier in the interaction. Each question is intended to focus on one single aspect of the product (e.g. laptop questions concerned use case, budget, screen size, battery, etc.) to avoid "stacking" a single question with tons of information. 

## Demo
```bash
uv run streamlit run scripts/demo.py --server.port=8501
```
The demo can run a simulation live, replay a saved conversation with timed
streaming, or compare saved run summaries.

- Live simulation offers laptops and air purifiers, so build both indices
  first (see Setup).
- Replay and Compare list every saved run under `results/`, including the
  committed paper runs in `results/final/` and any new runs from
  `scripts/run_eval.py`.

## Recommendation behavior

At turn zero, every persona in a category receives the same three products, listed under `default_slate` in `configs/<category>.yaml`. After elicitation, the recommender selects the three best fits for the shopper's expressed preferences.
It keeps earlier recommendations when new answers do not distinguish the options.

The adaptive policy (`src/sandbox/agents/adaptive.py`) runs a fixed sequence of
stateless structured calls each turn, rebuilt from the visible dialogue:

- `candidate_preview`: before any question, the default slate; afterwards, the
  same plan call and retrieval that `recommend()` uses, without final selection.
- `decide_next_action`: names the products it would recommend now and, for each
  relevant question, the probability that the answer would swap one of them.
  The code asks when any estimate reaches `ask_threshold` (default 0.25), always
  asks at least one question, and recommends when no questions remain or only
  the final turn is left. `--stop-rule` selects other numeric rules
  (`semantic_entropy`, `confidence`, `entropy`, `retrieval_swap`).
- `choose_question`: on ASK, picks among the questions above the threshold
  (skipped with `--fixed-order`, which takes the next YAML question, and when
  only one qualifies).
- `recommend`: the shared `recommend()` below, or the default slate when no
  question has been asked. ATR policies use the same service.

Each step is logged in `tool_calls_per_turn` and shown in the demo.

After elicitation, `recommend()` reads the visible dialogue and generates a
2–4 word product search query, plus a numeric target and ceiling only when
explicitly stated. When a target is stated, there is also price floor of `0.4 * target_price`; to avoid budget products with deceptive wording dominating the search. The retrieval returns up to
15 products by default, and adds default-slate products that satisfy the price bounds. For branching ATR, the immediately preceding
recommendations are also added, as a sort of "state" of the recommender's best products at each turn. The selector judges their fit using the visible
conversation. 

The retrieval/index serializer and the final API evidence cards are deliberately
different. Retrieval text contains title, brand, price, average rating,
specifications, up to six feature bullets, and description; it does not contain
rating counts or review excerpts. Final selection and purchase calls share a
richer product-card renderer with rating count, up to ten feature bullets
(bounded to 5,500 characters), specifications bounded to 2,200 characters, and
up to five review excerpts of 500 characters each. 

## Purchase evaluation

Each checkpoint in branching ATR uses an independent purchase decision with the shopper's full
private needs, background, and offered product cards.
Earlier purchase decisions are not supplied to later checkpoints, to ensure decisions are independent and properly evaluating counterfactuals, and hidden recommendations do not appear in the continuing buyer conversation.

After the offered product cards, the purchase instruction is:
```text
Decide as this shopper using their private needs. Ignore products above a hard budget. A product qualifies when its listing plausibly covers each top need; ordinary uses don't require strong evidence of ordinary features. Preferences and small misses can be traded off. Choose PURCHASE with the best qualifying product_number, or NO_PURCHASE if none qualifies.
```
## Optional catalog collection

The supplied catalogs are used in the paper, and can be used to replicate results. The scraper functionality used to populate products from Amazon is included in the repo and can be used to update listings etc. over time. 

## Repository layout

```text
configs/                    category configuration and default recall slate
data/personas/               original personas for all 40 categories
data/categories/             products, question banks, generated indices
src/sandbox/agents/         buyer and recommender behavior
src/sandbox/catalog.py      catalog loading and stateless hybrid retrieval
src/sandbox/simulation.py   one conversation and ATR branching
scripts/run_eval.py         parallel evaluation and aggregate output
scripts/demo.py             live simulation, replay, and comparison
scripts/scrape_category.py  catalog collection
```
