# E-commerce Reviews – What frustrates customers most?

> [!IMPORTANT]
> **Two problems contain 86% of negative reviews.**
> - **Orders not arrived, or with a problem still unresolved:** 54% of negative reviews.
> - **Orders that arrived wrong, incomplete, damaged or poor:** 31%.
>
> Faster delivery alone would not be enough, because 60% of negative reviews came from orders delivered on time.

![Interactive customer review map](assets/review-map.gif)

**[Try it live →](https://interactive-customer-review-map.streamlit.app/)** · [Full report (PDF)](report/olist_negative_sentiment_geometry_report.pdf) · [Analysis notebook](notebook/olist_negative_sentiment_geometry_analysis.ipynb)

## Goal

Help a customer-experience team decide what to fix first without reading 36,567 reviews. **Do complaints come from a few main problems, or from everything customers talk about?** If a few problems cause most of them, fixing those first is a realistic plan.

## Context

The data is the public [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) dataset of Brazilian marketplace reviews, in Portuguese. It was a course project in natural language processing, and the checks against delivery records were added later.

- **Size:** 98,410 reviews. 40,641 contain text, and 36,567 have enough text to analyse.
- **Negative review:** 1 or 2 stars (28.9% of the analysed reviews). 3 stars is neutral, and 4 or 5 is positive.
- **Who is included:** 75% of unhappy customers write a comment, against 35% of happy ones. Only 14.6% of *all* reviews are negative, so the results describe customers who wrote something.

## Skills

- **Text preparation:** cleaning, filtering and labelling Portuguese reviews
- **NLP and unsupervised learning:** embeddings, clustering, dimensionality reduction, neighbour analysis
- **Validation:** stability checks, model comparison, and a test against independent delivery records
- **Product and communication:** a Streamlit app and recommendations for non-technical users

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

## Results

The model sorted the reviews into seven groups of similar text. **Two of them contain 86% of all negative reviews.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/negative-reviews-by-group-dark.svg">
  <img alt="Bar chart of negative reviews in seven groups. Not arrived or still unresolved has 5,745 and wrong, incomplete, damaged or poor has 3,313. The other five have 72 to 640 each." src="assets/negative-reviews-by-group-light.svg">
</picture>

| Group | Share of all negative reviews | Negative reviews within the group | Negative reviews from undelivered orders |
|---|---|---|---|
| **1. Not arrived, or still unresolved** | 54% | 75% | 53% |
| **2. Wrong, incomplete, damaged or poor** | 31% | 52% | 7% |
| The other five groups, mostly praise | 14% | 1–15% | 47% |

- **Delivery records separate the two problems.** The model read only the review text, yet the first group contains **70% of all undelivered orders**.
- **Undelivered orders get the worst reviews.** 83% are negative, against 41% for late orders and 20% for on-time orders.
- **Delivery explains only part of the problem.** 60% of negative reviews come from orders delivered on time.

The **[app](https://interactive-customer-review-map.streamlit.app/)** shows every review as a dot. Users can colour by mood, topic or group, filter by date or text, and open the reviews behind any area.

## Recommendation

These follow from patterns in the data. They have not been tested.

| Problem | Recommended action | Business reason |
|---|---|---|
| **Undelivered orders** | Contact the customer before asking for a review | 83% of these reviews are negative |
| **Wrong, incomplete, damaged or poor orders** | Run a separate project on order accuracy and quality | 91% of the negative reviews in this group came from on-time orders, so faster delivery will not fix them |
| **Mixed causes in the second group** | Sort its reviews by cause before assigning a team | It mixes several problems, and 28% of its reviews are positive |

---

## Approach

```mermaid
flowchart LR
    A["<b>98,410</b><br/>reviews"] --> B["<b>36,567</b><br/>with usable text"]
    B --> C["<b>7 groups</b><br/>of similar text"]
    C --> D["<b>2 groups</b> contain<br/>86% of negatives"]
    D --> E["<b>2 problems</b><br/>to fix"]
    R[("Delivery<br/>records")] -.->|check| D
```

### 1. Business understanding

**Goal:** find the problems behind most negative reviews, so the customer-experience team knows what to fix first.

- **Known:** star ratings show *whether* a customer is unhappy.
- **Missing:** what they are unhappy *about*.
- **Question:** if reviews with similar text are placed together, do the negative ones end up in the same groups?

### 2. Data understanding

- Checked star ratings, text length and missing text.
- Compared star ratings with a Portuguese dictionary of positive and negative words.
- Found that the two agree on only 46% of reviews, because many complaints are written politely.

### 3. Data preparation

- Converted the text to lowercase and removed links, digits and common filler words.
- Removed texts under 12 characters, such as "ok". This kept 90% of them.

### 4. Modelling

- Turned each review into numbers that represent its meaning (embeddings).
- Used three models: **MiniLM** (many languages), **BERTimbau** (Portuguese) and **OpenCLIP** (text and images).
- Grouped similar reviews with K-means.
- Drew 2-D maps with PCA, t-SNE and UMAP, for exploring only.

### 5. Evaluation

I checked the result in five ways.

- **Does it match real deliveries? Yes.** Most undelivered orders are in the first group, although the model never saw delivery data.
- **Are negative reviews really close together? Yes.** Among the 20 reviews most similar to a negative one, 60–73% are also negative. Chance would give 29%.
- **Does it repeat when I rerun it? Almost always.** In 19 of 20 reruns, two groups contain 85–87% of negative reviews. In one rerun, they contain 63%.
- **Does it depend on the number of groups? Partly.** With 4 to 7 groups, two are mostly negative. With 8 to 10, three or four are. In every case, they contain 86–91% of negative reviews.
- **Does it depend on the model? Partly.** Two groups contain 86% of negative reviews with MiniLM and 82% with BERTimbau, but only 45% with OpenCLIP.

### 6. Key decisions and trade-offs

| Stage | Decision | Why | Trade-off |
|---|---|---|---|
| Business understanding | **Group similar reviews instead of predicting ratings** | The ratings already exist, so predicting them adds nothing. | A person has to read each group to understand its topic. |
| Data understanding | **Use stars, not the dictionary, to mark a review as negative** | Stars are the customer's own judgment. | One rating covers delivery, product and service together. |
| Data preparation | **Keep full words instead of cutting them to their root (stemming)** | Cutting merges different words and makes examples hard to read. | About twice as many distinct words to handle. |
| Modelling | **Seven groups instead of two** | Two groups separate more cleanly (silhouette score), but they only show happy and unhappy customers. Seven show topics. | The groups overlap more. |
| Modelling | **Report the MiniLM results** | Its groups match the star ratings best (adjusted mutual information 0.20, BERTimbau 0.18, OpenCLIP 0.07). | A Portuguese-only model may read some phrases better. |

### 7. What changed my mind

- **First conclusion:** the problem is delivery, not product quality. I based it on the most common words in each group.
- **New evidence:** delivery records show that most negative reviews came from on-time orders.
- **Final conclusion:** there are two problems, and each needs its own fix.

### 8. Limitations

> [!WARNING]
> **The groups overlap.** Some reviews could belong to more than one (silhouette score 0.06–0.10), so the shares are approximate.

- **Delivery status is from the day the review was requested.** It can miss orders delivered in parts.
- **The data covers one marketplace, one country and one language.** Other markets may differ.

## Run it

<details>
<summary>Show the commands</summary>

```bash
pip install -r requirements.txt

# app (reads shipped projection caches, no GPU needed)
pip install -r interactive-map-lite/requirements.txt
streamlit run interactive-map-lite/app.py

# reproduce the analysis
python scripts/run_submission_pipeline.py --validate-only     # check package completeness
python scripts/run_submission_pipeline.py --skip-report-pack  # rebuild projections from caches
pip install sentence-transformers transformers torch open_clip_torch umap-learn   # full pipeline only
python scripts/run_submission_pipeline.py                     # full pipeline (embeddings are slow on CPU)

# recompute the figures in this README (see the script for the optional order and embedding checks)
python scripts/check_readme_figures.py
python scripts/make_charts.py        # redraw the chart

# notebook: set PHASE3_RECOMPUTE = False and RUN_HEAVY_3D = False for a quick rerun
jupyter notebook notebook/olist_negative_sentiment_geometry_analysis.ipynb

# report
cd report && latexmk -pdf olist_negative_sentiment_geometry_report.tex
```

</details>

## Structure

<details>
<summary>Show the folders</summary>

```text
interactive-customer-review-map/
├── interactive-map-lite/     # Streamlit app (app.py, requirements.txt)
├── src/                      # data, preprocessing, embeddings, projection, clustering, evaluation
├── scripts/                  # run_submission_pipeline.py, check_readme_figures.py, make_charts.py and helpers
├── notebook/                 # main analysis notebook
├── report/                   # LaTeX source, compiled PDF, figures
├── data/                     # source reviews + processed / projection caches
├── artifacts/                # cached evaluation tables (cluster sizes, topic table, CIs)
└── assets/                   # README media
```

</details>
