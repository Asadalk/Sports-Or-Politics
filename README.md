# Sports vs Politics Text Classification: Comparative Study

## Abstract
This report presents a supervised text classification system that distinguishes between Sports and Politics documents. Using a Kaggle-sourced BBC Fulltext subset (Politics and Sports), we implement a reproducible pipeline that: (i) loads train/test splits, (ii) preprocesses text (lowercasing, punctuation removal, stopword filtering), (iii) constructs three feature spaces (Bag of Words, TF‑IDF, and N‑grams), and (iv) trains and compares three widely used classifiers (Multinomial Naive Bayes, Logistic Regression, and Linear SVM). We evaluate models using accuracy, precision, recall, and F1 on the held‑out test set and discuss results, robustness, limitations, and future directions. The experiments show near‑perfect test performance, reflecting strong lexical separability between the two domains.

## 1. Introduction
Classifying text into topical categories is a foundational NLP task. In the news domain, Sports and Politics often exhibit distinct terminology and phrase structures, enabling simple lexical models to achieve high accuracy. This study focuses on a clean, practical pipeline that a practitioner can run locally to compare feature representations and model families without external dependencies beyond scikit‑learn. The aim is to document an end‑to‑end workflow—from data collection and preprocessing to evaluation—while providing insight into why certain combinations perform well, how to test robustness, and what limitations remain.

Contributions:
- A transparent pipeline for Sports vs Politics classification with three feature spaces and three models.
- A simple, maintainable preprocessing routine aligned with common practices.
- A detailed analysis of results and guidance on robustness and reproducibility.

## 2. Data Collection
We used the BBC Fulltext dataset published on Kaggle (author: Yufengdev). From the dataset, we extracted only the Politics and Sports categories. Each article was saved as a standalone `.txt` file. To facilitate supervised learning and evaluation, the data was organized into train and test splits:

```
dataset/
  train/
    sports/*.txt
    politics/*.txt
  test/
    sports/*.txt
    politics/*.txt
```

This structure mirrors common practice in text classification and allows straightforward loading of labeled documents via directory names.

Data usage and licensing: We respect the dataset’s licensing and usage conditions. No copyrighted article content is reproduced in this report; only derived metrics and summaries are presented.

## 3. Dataset Description and Analysis
The dataset comprises full‑text news articles under two categories: Sports and Politics. Key characteristics are:
- Articles are long‑form and rich in domain‑specific vocabulary.
- The splits are roughly balanced, providing comparable numbers of Sports and Politics documents in train and test.

Expected lexical signals:
- Sports: words and phrases like “match”, “goal”, “stadium”, “tournament”, “coach”, “league”, “penalty”, and multi‑word expressions such as “red card”, “penalty shootout”.
- Politics: terms such as “parliament”, “minister”, “election”, “policy”, “coalition”, “budget”, “treaty”, “executive order”, and bigrams like “prime minister”.

These signals suggest that classic bag‑of‑words and n‑gram features should separate the classes well, particularly when combined with stopword removal and punctuation normalization.

## 4. Preprocessing Pipeline
Preprocessing standardizes inputs and reduces noise:
- Lowercasing: converts all text to lowercase.
- Punctuation removal: strips non‑alphanumeric characters, reducing token fragmentation.
- Whitespace normalization: collapses repeated whitespace to single spaces.
- Stopword filtering: removes common English function words (via scikit‑learn vectorizers), focusing on content words.

This routine is intentionally simple: it avoids lemmatization or stemming for clarity and speed, yet suffices for separable news topics. In scenarios with heavy inflection or mixed‑domain content, lemmatization or stemming may yield additional gains.

## 5. Feature Representations
We compare three common feature spaces:
- Bag of Words (BoW): Unigram counts using `CountVectorizer`.
- TF‑IDF: Unigram TF‑IDF weights using `TfidfVectorizer`.
- N‑grams: Unigram + bigram counts using `CountVectorizer` with `ngram_range=(1, 2)`.

Shared settings across feature spaces:
- Preprocessor: the pipeline described above.
- Stopwords: `stop_words='english'` in scikit‑learn.
- Minimum document frequency: `min_df=2` to filter extremely rare tokens and reduce noise.

Rationale:
- BoW captures token presence and frequency; robust for distinct vocabularies.
- TF‑IDF down‑weights ubiquitous terms and up‑weights distinctive ones; useful for longer articles.
- N‑grams represent short phrases, critical for domain‑specific expressions (“prime minister”, “red card”).

## 6. Models
We evaluate three widely used linear classifiers:
- Multinomial Naive Bayes (MNB): a probabilistic model well‑suited to count‑based features; efficient and strong on text.
- Logistic Regression (LR): a linear classifier with L2 regularization; strong baselines on sparse features.
- Linear Support Vector Machine (LinearSVC): margin‑based linear classifier; often top‑performer on high‑dimensional text features.

Hyperparameters:
- LR: `max_iter=1000` (default regularization).
- LinearSVC: `max_iter=10000` to ensure convergence on large sparse matrices.
- Default settings elsewhere to reflect out‑of‑the‑box baselines.

## 7. Experimental Setup
Data splits:
- Train: loaded from `dataset/train/sports` and `dataset/train/politics`.
- Test: loaded from `dataset/test/sports` and `dataset/test/politics`.

Evaluation metrics:
- Accuracy: fraction of correct predictions.
- Precision (Sports=1): predicted Sports that are actually Sports.
- Recall (Sports=1): actual Sports correctly predicted.
- F1 (Sports=1): harmonic mean of precision and recall.

Implementation details:
- Vectorizers are fit on training data only; test data is transformed with the trained vectorizer (avoids leakage).
- Each feature space is paired with each classifier, yielding nine combinations.
- Metrics are computed on the held‑out test set.

## 8. Results and Discussion
The pipeline outputs a formatted comparison table. Empirical results on the Kaggle BBC Politics vs Sports dataset are:

| Feature | Model | Accuracy | Precision | Recall | F1 |
|---------|-------|----------|-----------|--------|----|
| BoW | MultinomialNB | 1.000 | 1.000 | 1.000 | 1.000 |
| BoW | LogisticRegression | 0.994 | 0.988 | 1.000 | 0.994 |
| BoW | LinearSVM | 1.000 | 1.000 | 1.000 | 1.000 |
| TFIDF | MultinomialNB | 1.000 | 1.000 | 1.000 | 1.000 |
| TFIDF | LogisticRegression | 0.994 | 0.988 | 1.000 | 0.994 |
| TFIDF | LinearSVM | 1.000 | 1.000 | 1.000 | 1.000 |
| NGrams | MultinomialNB | 1.000 | 1.000 | 1.000 | 1.000 |
| NGrams | LogisticRegression | 0.994 | 0.988 | 1.000 | 0.994 |
| NGrams | LinearSVM | 1.000 | 1.000 | 1.000 | 1.000 |

Interpretation:
- Near‑perfect performance across BoW, TF‑IDF, and N‑grams indicates strong lexical separability.
- LinearSVM and MNB achieve perfect test scores; LR is nearly perfect, with minor differences likely due to regularization strength and data idiosyncrasies.
- Bigram features help capture key phrases but are not strictly necessary here given the strong unigram signals.

Are these results “too good” (overfitting)?
- The scores are on a held‑out test split, not the training set, so they indicate generalization to similarly sourced documents.
- The domains (Sports vs Politics) in BBC news are stylistically distinct; perfect scores can be realistic.
- To probe robustness further, see Section 9.

## 9. Robustness Checks and Overfitting Considerations
To validate that results are not artifacts of specific splits or settings, we recommend:
- Stratified k‑fold cross‑validation on the combined dataset (re‑splitting train/test internally) to obtain mean ± std of metrics.
- Confusion matrices and per‑class reports (macro/micro averages) to ensure that both classes are equally well‑handled.
- Domain shift tests: evaluate on different time slices or alternate sources (e.g., other outlets) to assess generalization.
- Ablations: vary `min_df`, remove bigrams, or disable stopwords to measure sensitivity; tune LR/SVM regularization (`C`).
- Error analysis: manually inspect misclassifications (e.g., sports business articles, political coverage of sports policy) to understand edge cases.

Given the current results and dataset separation, the evidence suggests genuine separability rather than overfitting to noise.

## 10. Limitations
- Domain specificity: Results reflect BBC reporting style; cross‑domain performance may drop.
- Mixed content: Articles blending sports economics or political aspects of sports can be ambiguous.
- Preprocessing simplicity: No lemmatization/stemming; while clarity is preferred, some corpora benefit from morphological normalization.
- Hyperparameter defaults: Minimal tuning was applied; targeted optimization may yield marginal differences.
- Class definitions: Binary labels ignore subtopics (e.g., football vs cricket; domestic vs international politics), which could be explored with multi‑class setups.

## 11. Ethical and Practical Considerations
- Licensing and attribution: Use datasets per their terms and do not republish article content.
- Bias and fairness: Topic classification may reflect editorial styles; conclusions should be contextualized.
- Reproducibility: Record environment versions and ensure deterministic preprocessing.

## 12. Reproducibility and Implementation Details
Folder structure:
```
dataset/
  train/
    sports/*.txt
    politics/*.txt
  test/
    sports/*.txt
    politics/*.txt
```

Run the pipeline:
```
python3 B23CM1008_prob4.py dataset
```

Implementation points:
- Vectorizers (`CountVectorizer`/`TfidfVectorizer`) use a custom preprocessor and `stop_words='english'` with `min_df=2`.
- Classifiers: `MultinomialNB`, `LogisticRegression(max_iter=1000)`, `LinearSVC(max_iter=10000)`.
- Output: a formatted table with Accuracy, Precision, Recall, and F1.

Optional extensions:
- Export metrics as CSV/Markdown for inclusion in reports.
- Add CLI to classify a single new document using the best model.
- Add confusion matrix and per‑class breakdown prints.

## 13. Future Work
- Scale to multi‑class categories (e.g., business, tech, entertainment) for broader evaluation.
- Introduce character n‑grams and subword features to handle misspellings and stylistic variance.
- Apply lemmatization/stemming and experiment with different stopword lists.
- Hyperparameter tuning: grid search for LR/SVM regularization and n‑gram ranges; evaluate k‑fold CV.
- Cross‑corpus tests: train on BBC, test on another outlet to assess domain transfer.
- Lightweight neural baselines (e.g., averaged word embeddings with linear classifiers) where allowed.

## 14. Conclusion
We presented a comprehensive, reproducible pipeline for classifying BBC Politics vs Sports articles. With straightforward preprocessing and classic feature spaces (BoW, TF‑IDF, N‑grams), linear models (MNB, LR, LinearSVM) achieve near‑perfect performance on the held‑out test set, underscoring the lexical distinctiveness of these domains. While results are strong, we outline robustness checks and limitations to ensure thoughtful interpretation. The approach provides a clean baseline for future expansion to richer feature engineering, additional categories, and cross‑domain evaluation.

## 15. References
- Kaggle: BBC Fulltext and Category (Yufengdev). Dataset page and license.
- Scikit‑learn documentation: feature extraction and linear models.
- Text classification best practices in academic and applied literature.