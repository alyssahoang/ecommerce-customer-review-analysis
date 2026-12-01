# E-commerce Reviews – What frustrates customers most?

> **Answer:** Two problems hold 86% of negative reviews. The larger one is **orders that had not arrived**, and the other is **orders that arrived wrong, incomplete, damaged or poor**. Delivery records confirm the first and separate it from the second. Better delivery alone would not be enough: 60% of negative reviews came from orders delivered on time.

![Interactive customer review map](assets/review-map.gif)

**[Try it live →](https://interactive-customer-review-map.streamlit.app/)** · [Full report (PDF)](report/olist_negative_sentiment_geometry_report.pdf) · [Analysis notebook](notebook/olist_negative_sentiment_geometry_analysis.ipynb)

## Goal

Help a customer-experience team decide what to fix first without reading 36,567 reviews. The question underneath: **do complaints gather around a few concrete problems, or spread across everything customers talk about?** If they gather, "fix the top two issues" is a realistic plan. If they spread, it is not.

## Context

The data is the public [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) dataset of Brazilian marketplace reviews, written in Portuguese.

- **98,410 reviews, of which 40,641 contain text.** Removing texts under 12 characters, such as "ok" or "bom", leaves 36,567.
- **1–2 stars count as negative** (28.9% of the modelled reviews), 3 as neutral, 4–5 as positive (62.2%).
- **Unhappy customers write more.** 75% of negative reviewers leave text, against 35% of positive ones. Only 14.6% of *all* reviews are negative, so shares in this project describe people who wrote something.
- **English snippets** in the app come from a published translation file. All modelling uses the Portuguese text.

This was a course project in natural language processing. The checks against delivery records were added later.

## Skills

- **Text preparation:** cleaning, length filtering and labelling of Portuguese reviews
- **NLP embeddings:** three model families compared under one pipeline
- **Unsupervised learning:** clustering, dimensionality reduction and neighbour analysis
- **Validation:** 20-seed and cluster-count stability checks, bootstrap intervals, and a test against independent delivery records
- **Product building:** an interactive Streamlit app for non-technical users
- **Insight communication:** turning clusters into decisions about what to fix

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

## Results

**Two of seven clusters hold 86% of negative reviews, in 38% of all reviews.**

| Problem | Share of reviews | Share of negative reviews | Negative rate | What the delivery records say |
|---|---|---|---|---|
| **1. The order had not arrived** | 21% | 54% | 75% | 44% were undelivered when the review was requested, against 13% overall |
| **2. The order arrived wrong, incomplete, damaged or poor** | 17% | 31% | 52% | 94% were delivered on time |
| The other five clusters, mostly praise | 62% | 14% | 1–15% | 87–97% were delivered on time |

- **The first problem is real, not just wording.** The model saw only text, yet this one cluster contains **70% of all undelivered orders**.
- **An undelivered order is the strongest trigger for a bad review.** 83% of those reviews are negative, against 41% when late and 20% when on time.
- **Delivery is not the whole story.** 38% of negative reviews come from undelivered orders, 3% from late ones and **60% from orders delivered on time**. Order accuracy and product quality account for much of that 60%.
- **The second cluster is mixed.** Reading a sample of 30 of its negative reviews shows missing items, wrong items, damage and poor quality. 28% of the cluster is positive, so it needs a closer look before anyone acts on a single cause.

### The app

- **Business Summary:** KPIs, topic and mood distributions, monthly trend, word clouds.
- **Projection Map:** every dot is a review. Colour by mood, topic or cluster, switch between UMAP, t-SNE and PCA, and filter by date, topic, mood or free text.
- **Review Deepdive:** click, lasso or box-select dots to read the reviews and explore their nearest neighbours.
- **Methods:** projection and clustering diagnostics for the technical reader.

## Recommendation

These follow from observed patterns. They are not tested interventions.

- **Act before the review request goes out on undelivered orders.** Contact the customer first, because 83% of these reviews are negative.
- **Treat order accuracy as a second, separate project.** Faster delivery will not fix wrong, missing or damaged items, because 91% of the negative reviews in that cluster came from orders delivered on time.
- **Split the second cluster by cause before assigning owners.** Missing items, wrong items, damage and quality belong to different teams.
- **Track the two clusters monthly** as early-warning signals, and check the first one against delivery records.

---

## Approach

```mermaid
flowchart LR
    A["<b>1. Frame</b><br/>few problems,<br/>or general unhappiness?"] --> B["<b>2. Analyse</b><br/>embed the text,<br/>find where complaints sit"]
    B --> C["<b>3. Pivot</b><br/>labels, cluster count,<br/>and the conclusion"]
    C --> D["<b>4. Choose</b><br/>weigh each method<br/>against an alternative"]
    D --> E["<b>5. Validate</b><br/>seeds, models,<br/>delivery records"]
```

### 1. Frame the problem

The usual approach trains a model to predict whether a review is negative. Here the star rating already says so. What a team lacks is **where** the complaints sit and whether they share a cause. I therefore turned each review into a point, so that similar reviews lie close together, and asked whether negative reviews form dense islands or spread thinly.

### 2. Analyse

I measured concentration in two ways, so that the answer would not depend on one method:

- **By cluster:** how unevenly are negative reviews spread across groups of similar reviews?
- **By neighbour, without clusters:** of the 20 reviews closest to a negative one, how many are negative? The answer is 60–73% across the three models, against 29% by chance.

Both say that complaints gather. The answer to the research question is **both patterns at once**: a few complaint-heavy regions, plus a thinner layer spread across other topics.

### 3. Pivot

- **Labels: from words to stars.** A Portuguese sentiment dictionary looked like a natural label, but it agreed with star ratings only 46% of the time. Only about a quarter of 1–2 star reviews use negative words, because many complaints are polite. I kept stars as the label and the dictionary as a diagnostic.
- **Cluster count: from the best score to a useful one.** The silhouette score, which measures how separate clusters are, favoured two clusters. Two groups only restate "happy" and "unhappy". I fixed seven for all models, giving up separation to gain readable themes.
- **Conclusion: from one problem to two.** The first version of this README read the cluster keywords and concluded that the problem was logistics, not product quality. Joining the delivery records showed that 60% of negative reviews came from orders delivered on time, so I rewrote the conclusion.

### 4. Choose a solution, and what each choice costs

| Decision | Alternative | Why this one | Trade-off |
|---|---|---|---|
| Unsupervised map | Train a sentiment classifier | Stars already give sentiment, and the team needs causes | No accuracy score to report, and clusters need interpretation |
| Star rating as label | Sentiment dictionary | Captures polite complaints | One star rating mixes delivery, product and service |
| Keep full words | Stemming | Stemming halves the vocabulary but merges distinct words and makes examples hard to read | Larger, sparser vocabulary |
| Drop texts under 12 characters | Keep everything | Removes "ok" and "bom" while keeping 90% of texts | Loses very short complaints |
| MiniLM for the two-problem result | BERTimbau or OpenCLIP | Clusters agree best with sentiment (adjusted mutual information 0.20, against 0.18 and 0.07) | Multilingual, so it may miss Portuguese nuance |
| K-means with seven clusters | Spectral clustering | Scales to every review, and spectral clustering scored −0.20 on silhouette for MiniLM | Forces each review into one group |
| Maps for exploring, full vectors for conclusions | Judge from the 2-D picture | Projections distort distances | The picture and the numbers can look different |

**Why compare three models?** To see whether the result belongs to the customers or to the model. BERTimbau is trained on Brazilian Portuguese, MiniLM on many languages, and OpenCLIP on text paired with images, so agreement among them is informative.

### 5. Validate

- **Model:** the two most negative clusters hold 86% of negative reviews in MiniLM, 82% in BERTimbau and **45% in OpenCLIP**. The two language models agree. OpenCLIP, trained for images, separates complaints poorly.
- **Random start:** with seven clusters, 19 of 20 seeds give 85–87%. One gives 63%.
- **Number of clusters:** from 4 to 10 clusters, the groups where most reviews are negative together hold 86–91% of negative reviews, in 38–43% of all reviews. With eight or more clusters there are three or four such groups, so "two problems" depends on the zoom level, but the concentration does not.
- **Independent data:** delivery dates never entered the model, and they match the first cluster.

### Limitations

- **Clusters overlap.** Silhouette scores are 0.06–0.10, so these are dense regions in one cloud, not separate groups.
- **The "island" test disagrees across models.** It requires a cluster to be both negative and denser than average. BERTimbau and OpenCLIP each have one, and MiniLM has none.
- **Delivery status is measured on the day the review was requested**, so it can miss partly delivered orders.
- **A star rating is one number** for delivery, product and service together.
- **One marketplace, one country, one language.** The themes may not transfer.

## Run it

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

# notebook: set PHASE3_RECOMPUTE = False and RUN_HEAVY_3D = False for a quick rerun
jupyter notebook notebook/olist_negative_sentiment_geometry_analysis.ipynb

# report
cd report && latexmk -pdf olist_negative_sentiment_geometry_report.tex
```

## Structure

```text
interactive-customer-review-map/
├── interactive-map-lite/     # Streamlit app (app.py, requirements.txt)
├── src/                      # data, preprocessing, embeddings, projection, clustering, evaluation
├── scripts/                  # run_submission_pipeline.py, check_readme_figures.py and helpers
├── notebook/                 # main analysis notebook
├── report/                   # LaTeX source, compiled PDF, figures
├── data/                     # source reviews + processed / projection caches
├── artifacts/                # cached evaluation tables (cluster sizes, topic table, CIs)
└── assets/                   # README media
```
