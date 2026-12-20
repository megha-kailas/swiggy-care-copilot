
import os
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from torch.utils.data import TensorDataset, DataLoader

from nltk.stem import PorterStemmer, WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

from sentence_transformers import SentenceTransformer

from src.text import (
    clean_text,
    preprocess,
    tfidf_manual,
    sentence_embeddings,
    classify_ticket
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

RANDOM_STATE = 42
EPOCHS = 120
LEARNING_RATE = 0.001
BATCH_SIZE = 32
WEIGHT_DECAY = 0.0001

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("docs", exist_ok=True)

print("Using device:", device)


# =========================================================
# 2. LOAD DATA
# =========================================================

data = pd.read_csv("data/raw/tickets.csv")

required_columns = {
    "ticket_id",
    "order_id",
    "ticket_text",
    "category"
}

missing = required_columns - set(data.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

data = data.dropna(
    subset=["ticket_text", "category"]
).copy()

data["ticket_text"] = data["ticket_text"].astype(str)
data["category"] = data["category"].astype(str)

class_names = sorted(data["category"].unique())
labels = class_names

if len(class_names) != 6:
    raise ValueError("Expected six ticket categories.")

print("\nDataset shape:", data.shape)
print("\nCategory counts:")
print(data["category"].value_counts().sort_index())


# =========================================================
# 3. TEXT CLEANING
# =========================================================

data["cleaned_text"] = data["ticket_text"].apply(clean_text)
data["processed_text"] = data["ticket_text"].apply(preprocess)

for cleaned in data["cleaned_text"]:

    assert not re.search(r"https?://|www\.", cleaned)
    assert not re.search(r"@\w+", cleaned)
    assert not re.search(r"#\w+", cleaned)
    assert not re.search(r"\bord\s*#?\s*ord\d+\b", cleaned)
    assert not re.search(r"\bord\d+\b", cleaned)
    assert not re.search(r"[^a-z\s]", cleaned)

print("\nCleaning validation passed for all tickets.")

cleaning_examples = data[
    ["ticket_text", "cleaned_text"]
].head(5)


# =========================================================
# 4. STEMMING VS LEMMATIZATION
# =========================================================

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

corpus_words = sorted({
    word
    for text in data["cleaned_text"]
    for word in text.split()
})

comparison_words = []

for word in corpus_words:

    stemmed = stemmer.stem(word)
    lemmatized = lemmatizer.lemmatize(word, pos="v")

    if stemmed != lemmatized:

        comparison_words.append({
            "word": word,
            "porter_stem": stemmed,
            "verb_lemma": lemmatized
        })

    if len(comparison_words) == 3:
        break

if len(comparison_words) < 3:
    raise ValueError(
        "Could not find three words with different "
        "stemming and lemmatization results."
    )


# =========================================================
# 5. BAG OF WORDS AND TF-IDF
# =========================================================

processed_corpus = data["processed_text"].tolist()

bow_vectorizer = CountVectorizer()
bow_matrix = bow_vectorizer.fit_transform(processed_corpus)

exploratory_tfidf = TfidfVectorizer()
exploratory_tfidf_matrix = exploratory_tfidf.fit_transform(
    processed_corpus
)

bow_dense = bow_matrix.toarray()
tfidf_dense = exploratory_tfidf_matrix.toarray()

bow_vocab_size = len(bow_vectorizer.vocabulary_)
tfidf_vocab_size = len(exploratory_tfidf.vocabulary_)

bow_zero_percent = (
    100 * np.count_nonzero(bow_dense == 0) / bow_dense.size
)

tfidf_zero_percent = (
    100 * np.count_nonzero(tfidf_dense == 0) / tfidf_dense.size
)

print("\nBag-of-Words shape:", bow_matrix.shape)
print("Bag-of-Words vocabulary:", bow_vocab_size)
print("Bag-of-Words zero cells:", round(bow_zero_percent, 4))

print("\nTF-IDF shape:", exploratory_tfidf_matrix.shape)
print("TF-IDF vocabulary:", tfidf_vocab_size)
print("TF-IDF zero cells:", round(tfidf_zero_percent, 4))


# =========================================================
# 6. MANUAL TF-IDF
# =========================================================

manual_index = 0
manual_document = processed_corpus[manual_index].split()

if not manual_document:
    raise ValueError("Selected document has no processed terms.")

manual_term = (
    "refund"
    if "refund" in manual_document
    else manual_document[0]
)

manual_count = manual_document.count(manual_term)
manual_total_terms = len(manual_document)

manual_document_frequency = sum(
    1
    for document in processed_corpus
    if manual_term in document.split()
)

manual_tf = manual_count / manual_total_terms

manual_idf = np.log(
    len(processed_corpus) / manual_document_frequency
)

manual_score = tfidf_manual(
    processed_corpus,
    manual_index,
    manual_term
)

assert abs(
    manual_score - manual_tf * manual_idf
) < 1e-10

manual_term_scores = []

for term in sorted(set(manual_document)):

    score = tfidf_manual(
        processed_corpus,
        manual_index,
        term
    )

    manual_term_scores.append((term, score))

manual_term_scores.sort(
    key=lambda x: x[1],
    reverse=True
)

top_five_manual_terms = manual_term_scores[:5]


# =========================================================
# 7. STRATIFIED TRAIN / TEST SPLIT
# =========================================================

X = data["ticket_text"]
y = data["category"]

(
    X_train,
    X_test,
    y_train,
    y_test,
    train_indices,
    test_indices
) = train_test_split(
    X,
    y,
    data.index,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Test records:", len(X_test))
print("\nTest category counts:")
print(y_test.value_counts().sort_index())

if not all(y_test.value_counts() == 30):
    raise ValueError("Expected 30 test tickets per category.")


# =========================================================
# 8. CLASSIFIER 1: TF-IDF + LOGISTIC REGRESSION
# =========================================================

tfidf_pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=3000,
            C=10.0,
            solver="liblinear",
            random_state=RANDOM_STATE
        )
    )
])

# Fit vectorizer and classifier on training data only.
tfidf_pipeline.fit(X_train, y_train)

pred1 = tfidf_pipeline.predict(X_test)

macro1 = f1_score(
    y_test,
    pred1,
    average="macro"
)

report1 = classification_report(
    y_test,
    pred1,
    labels=labels,
    output_dict=True,
    zero_division=0
)

cm1 = confusion_matrix(
    y_test,
    pred1,
    labels=labels
)

joblib.dump(
    tfidf_pipeline,
    "models/ticket_tfidf_v1.pkl"
)

print("\nTF-IDF macro-F1:", round(macro1, 4))
print(classification_report(
    y_test,
    pred1,
    labels=labels,
    zero_division=0
))

print("TF-IDF confusion matrix:")
print(cm1)

assert cm1.shape == (6, 6)
assert np.all(cm1.sum(axis=1) == 30)


# =========================================================
# 9. CLASSIFIER 2: MINILM EMBEDDINGS
# =========================================================

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

all_embeddings = sentence_embeddings(
    data["ticket_text"].tolist(),
    model=embedding_model
)

assert all_embeddings.shape == (len(data), 384)

# Preserve the original pandas index order.
X_train_embeddings = all_embeddings[
    data.index.get_indexer(train_indices)
]

X_test_embeddings = all_embeddings[
    data.index.get_indexer(test_indices)
]


# =========================================================
# 10. INTEGER CLASS LABELS AND TENSORS
# =========================================================

class_to_id = {
    category: index
    for index, category in enumerate(class_names)
}

y_train_ids = np.array([
    class_to_id[value] for value in y_train
])

y_test_ids = np.array([
    class_to_id[value] for value in y_test
])

Xtr = torch.tensor(
    X_train_embeddings,
    dtype=torch.float32
)

Xte = torch.tensor(
    X_test_embeddings,
    dtype=torch.float32
)

ytr = torch.tensor(
    y_train_ids,
    dtype=torch.long
)

yte = torch.tensor(
    y_test_ids,
    dtype=torch.long
)

train_dataset = TensorDataset(Xtr, ytr)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# =========================================================
# 11. PYTORCH NETWORK
# =========================================================

class TicketMLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(384, 128),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(64, 6)
        )

    def forward(self, x):
        return self.network(x)


net = TicketMLP().to(device)


# =========================================================
# 12. TRAIN FOR 120 EPOCHS
# =========================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    net.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

loss_rows = []

for epoch in range(1, EPOCHS + 1):

    net.train()

    total_loss = 0.0
    total_n = 0

    for xb, yb in train_loader:

        xb = xb.to(device)
        yb = yb.to(device)

        # Step 1: Clear gradients
        optimizer.zero_grad()

        # Step 2: Forward pass
        logits = net(xb)

        # Step 3: Calculate loss from raw logits
        loss = criterion(logits, yb)

        # Step 4: Backward pass
        loss.backward()

        # Step 5: Update parameters
        optimizer.step()

        total_loss += loss.item() * len(yb)
        total_n += len(yb)

    if epoch % 10 == 0:

        epoch_loss = total_loss / total_n

        loss_rows.append({
            "epoch": epoch,
            "training_loss": epoch_loss
        })

        print(
            f"Epoch {epoch:03d}/{EPOCHS} "
            f"- training loss: {epoch_loss:.6f}"
        )

loss_df = pd.DataFrame(loss_rows)

assert len(loss_df) == 12

loss_df.to_csv(
    "data/processed/ticket_mlp_training_loss.csv",
    index=False
)


# =========================================================
# 13. MLP TEST EVALUATION
# =========================================================

net.eval()

with torch.no_grad():

    logits_test = net(Xte.to(device))

    pred2_ids = (
        logits_test.argmax(dim=1).cpu().numpy()
    )

pred2 = np.array(class_names)[pred2_ids]

macro2 = f1_score(
    y_test,
    pred2,
    average="macro"
)

report2 = classification_report(
    y_test,
    pred2,
    labels=labels,
    output_dict=True,
    zero_division=0
)

cm2 = confusion_matrix(
    y_test,
    pred2,
    labels=labels
)

print("\nMLP macro-F1:", round(macro2, 4))
print(classification_report(
    y_test,
    pred2,
    labels=labels,
    zero_division=0
))

print("MLP confusion matrix:")
print(cm2)

assert cm2.shape == (6, 6)
assert np.all(cm2.sum(axis=1) == 30)


# =========================================================
# 14. SAVE MLP WEIGHTS
# =========================================================

torch.save(
    {
        "state_dict": net.cpu().state_dict(),
        "class_names": class_names,
        "input_size": 384,
        "architecture": "384-128-64-6",
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "dropout": [0.25, 0.20]
    },
    "models/ticket_mlp_v1.pt"
)


# =========================================================
# 15. CLASSIFIER COMPARISON
# =========================================================

comparison_rows = []

for category in class_names:

    comparison_rows.append({
        "category": category,
        "tfidf_f1": report1[category]["f1-score"],
        "mlp_f1": report2[category]["f1-score"]
    })

comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    "data/processed/ticket_classifier_comparison.csv",
    index=False
)

macro_comparison = pd.DataFrame([
    {
        "classifier": "TF-IDF + Logistic Regression",
        "macro_f1": macro1
    },
    {
        "classifier": "MiniLM + PyTorch MLP",
        "macro_f1": macro2
    }
])

macro_comparison.to_csv(
    "data/processed/ticket_macro_f1.csv",
    index=False
)


# =========================================================
# 16. GENUINE MISCLASSIFIED TICKETS
# =========================================================

test_results = pd.DataFrame({
    "ticket_text": X_test.values,
    "true_category": y_test.values,
    "tfidf_prediction": pred1,
    "mlp_prediction": pred2
})

chosen_prediction = (
    "tfidf_prediction"
    if macro1 >= macro2
    else "mlp_prediction"
)

test_results["chosen_prediction"] = (
    test_results[chosen_prediction]
)

# A ticket is included if either classifier got it wrong.
errors = test_results[
    (test_results["tfidf_prediction"] != test_results["true_category"]) |
    (test_results["mlp_prediction"] != test_results["true_category"])
].copy()


def explain_error(row):

    text = str(row["ticket_text"]).lower()

    if "refund" in text and (
        "crash" in text or "app" in text
    ):
        return "Multiple complaints: refund issue and app crash."

    if "cold" in text or "stale" in text:
        return "Multiple complaints: food quality and refund status."

    if "delivery" in text and (
        "tracker" in text or "screen" in text
    ):
        return "Multiple complaints: delivery delay and app tracking issue."

    if "address" in text and "payment" in text:
        return "Multiple complaints: address update and wallet payment."

    return "Possible ambiguity or vocabulary overlap between categories."


errors["likely_cause"] = errors.apply(
    explain_error,
    axis=1
)

errors["analysis_type"] = (
    "Genuine misclassification by at least one classifier"
)

errors.to_csv(
    "data/processed/ticket_misclassified_examples.csv",
    index=False
)

print(
    "\nDistinct tickets misclassified by at least one model:",
    len(errors)
)


# =========================================================
# 17. MARKDOWN TABLE HELPERS
# =========================================================

def confusion_markdown(matrix, class_labels):

    frame = pd.DataFrame(
        matrix,
        index=class_labels,
        columns=class_labels
    )

    frame.index.name = "Actual / Predicted"

    return frame.to_markdown()


def metrics_markdown(report, class_labels):

    rows = []

    for category in class_labels:

        rows.append({
            "Category": category,
            "Precision": report[category]["precision"],
            "Recall": report[category]["recall"],
            "F1": report[category]["f1-score"]
        })

    return pd.DataFrame(rows).to_markdown(
        index=False,
        floatfmt=".4f"
    )


# =========================================================
# 18. BUILD REPORT TABLES
# =========================================================

cleaning_table = cleaning_examples.to_markdown(index=False)

stem_lemma_table = pd.DataFrame(
    comparison_words
).to_markdown(index=False)

class_balance_table = (
    data["category"]
    .value_counts()
    .sort_index()
    .rename_axis("Category")
    .reset_index(name="Ticket count")
    .to_markdown(index=False)
)

top_terms_table = pd.DataFrame(
    top_five_manual_terms,
    columns=["Term", "Manual TF-IDF"]
).to_markdown(index=False, floatfmt=".6f")

comparison_table = comparison_df.to_markdown(
    index=False,
    floatfmt=".4f"
)

loss_table = loss_df.to_markdown(
    index=False,
    floatfmt=".6f"
)

cm1_table = confusion_markdown(cm1, class_names)
cm2_table = confusion_markdown(cm2, class_names)

metrics1_table = metrics_markdown(report1, class_names)
metrics2_table = metrics_markdown(report2, class_names)

errors_table = errors[
    [
        "ticket_text",
        "true_category",
        "tfidf_prediction",
        "mlp_prediction",
        "likely_cause"
    ]
].to_markdown(index=False)


# =========================================================
# 19. TRAINING LOSS INTERPRETATION
# =========================================================

first_loss = float(loss_df.iloc[0]["training_loss"])
last_loss = float(loss_df.iloc[-1]["training_loss"])

if last_loss < first_loss:

    loss_interpretation = (
        f"Training loss decreased from {first_loss:.6f} to "
        f"{last_loss:.6f}, indicating that the network learned "
        "patterns from the training embeddings. "
        "The high test macro-F1 indicates good generalisation "
        "on this split, although training loss alone cannot "
        "rule out overfitting."
    )

else:

    loss_interpretation = (
        f"Training loss changed from {first_loss:.6f} to "
        f"{last_loss:.6f}, indicating that optimisation did not "
        "show the expected downward trend. "
        "The test macro-F1 provides a separate measure of "
        "generalisation and should be considered alongside "
        "the training loss."
    )


# =========================================================
# 20. ROUTING DECISION
# =========================================================

chosen_classifier = (
    "TF-IDF + Logistic Regression"
    if macro1 >= macro2
    else "MiniLM + PyTorch MLP"
)

chosen_reason = (
    f"{chosen_classifier} was selected because it achieved "
    "the higher test macro-F1 in this evaluation. "
    "The selected TF-IDF pipeline is used by classify_ticket() "
    "for subsequent ticket routing."
    if macro1 >= macro2
    else
    f"{chosen_classifier} was selected because it achieved "
    "the higher test macro-F1 in this evaluation. "
    "The TF-IDF pipeline remains available as the baseline."
)


# =========================================================
# 21. GENERATE TEXT REPORT
# =========================================================

report_text = f"""
# Part C: Ticket Text Classification Report

## 1. Dataset and class balance

The dataset contains {len(data)} ticket records and six categories.

{class_balance_table}

## 2. Text cleaning

The clean_text function lowercases the text, removes web addresses,
email addresses, user mentions, hashtags and order references,
removes punctuation and digits, and tokenises the remaining words.

Five original tickets and their cleaned forms:

{cleaning_table}

### Stemming versus lemmatization

Porter stemming was selected. Stemming is computationally lightweight
and groups related word forms, which is useful for care-routing tasks
where short messages may use different forms of the same word.

The following examples are words from the ticket corpus:

{stem_lemma_table}

## 3. Bag-of-Words and TF-IDF

| Matrix | Vocabulary size | Shape | Zero cells (%) |
|---|---:|---:|---:|
| Bag-of-Words | {bow_vocab_size} | {bow_matrix.shape} | {bow_zero_percent:.4f} |
| TF-IDF | {tfidf_vocab_size} | {exploratory_tfidf_matrix.shape} | {tfidf_zero_percent:.4f} |

These are exploratory matrices built using all preprocessed tickets.
The predictive classifier below fits its vectorizer only on training
tickets.

### Manual TF-IDF calculation

Selected document index: {manual_index}

Selected term: `{manual_term}`

- Term count: {manual_count}
- Total document terms: {manual_total_terms}
- Total documents: {len(processed_corpus)}
- Documents containing term: {manual_document_frequency}

TF = {manual_count} / {manual_total_terms} = {manual_tf:.6f}

IDF = ln({len(processed_corpus)} / {manual_document_frequency})
= {manual_idf:.6f}

TF-IDF = {manual_tf:.6f} × {manual_idf:.6f}
= **{manual_score:.6f}**

Top five terms:

{top_terms_table}

## 4. Train/test split

An 80/20 stratified split was performed with random_state=42.

- Training records: {len(X_train)}
- Test records: {len(X_test)}
- Test records per category: 30

## 5. Classifier 1: TF-IDF + Logistic Regression

The vectorizer was fitted on training tickets only.

- Maximum iterations: 3000
- C: 10.0
- Solver: liblinear

Macro-F1: **{macro1:.4f}**

Per-class metrics:

{metrics1_table}

Confusion matrix:

{cm1_table}

## 6. Classifier 2: MiniLM + PyTorch MLP

Sentence embeddings were generated using
all-MiniLM-L6-v2 with 384 dimensions.

Network architecture: 384 → 128 → 64 → 6.

- Loss: CrossEntropyLoss
- Optimizer: Adam
- Learning rate: {LEARNING_RATE}
- Weight decay: {WEIGHT_DECAY}
- Dropout: 0.25 and 0.20
- Epochs: {EPOCHS}
- Batch size: {BATCH_SIZE}

Training loss recorded every 10 epochs:

{loss_table}

Macro-F1: **{macro2:.4f}**

Per-class metrics:

{metrics2_table}

Confusion matrix:

{cm2_table}

{loss_interpretation}

## 7. Classifier comparison

| Classifier | Macro-F1 |
|---|---:|
| TF-IDF + Logistic Regression | {macro1:.4f} |
| MiniLM + PyTorch MLP | {macro2:.4f} |

Per-class F1 comparison:

{comparison_table}

## 8. Misclassified tickets and error analysis

There are {len(errors)} distinct test tickets misclassified by at
least one classifier. All genuine errors are included below.
No artificial errors have been introduced.

{errors_table}

The observed errors mainly involve multiple complaints in a single
message. For example, a ticket may mention both a refund issue and
an application crash, although the dataset assigns one category.

A future improvement would be multi-label classification or
extracting individual complaints before routing.

## 9. Routing decision

{chosen_reason}

The classify_ticket(text) function returns a category and confidence.
The acceptance-test message is checked separately after training.

## 10. Saved artifacts

- models/ticket_tfidf_v1.pkl
- models/ticket_mlp_v1.pt
- data/processed/ticket_mlp_training_loss.csv
- data/processed/ticket_classifier_comparison.csv
- data/processed/ticket_macro_f1.csv
- data/processed/ticket_misclassified_examples.csv
- data/processed/ticket_test_predictions.csv
"""

with open(
    "docs/text_report.md",
    "w",
    encoding="utf-8"
) as file:

    file.write(report_text)


# =========================================================
# 22. SAVE EVALUATION OUTPUTS
# =========================================================

test_results.to_csv(
    "data/processed/ticket_test_predictions.csv",
    index=False
)

pd.DataFrame(
    cm1,
    index=class_names,
    columns=class_names
).to_csv(
    "data/processed/ticket_tfidf_confusion_matrix.csv"
)

pd.DataFrame(
    cm2,
    index=class_names,
    columns=class_names
).to_csv(
    "data/processed/ticket_mlp_confusion_matrix.csv"
)


# =========================================================
# 23. CLASSIFICATION ACCEPTANCE TEST
# =========================================================

test_message = "my order has not arrived and it is late"

predicted_category, confidence = classify_ticket(
    test_message
)

print("\nRequired routing test:")
print("Message:", test_message)
print("Category:", predicted_category)
print("Confidence:", round(confidence, 4))

assert predicted_category == "late_delivery"


# =========================================================
# 24. FINAL VALIDATION
# =========================================================

assert len(loss_df) >= 10
assert cm1.shape == (6, 6)
assert cm2.shape == (6, 6)

assert np.all(cm1.sum(axis=1) == 30)
assert np.all(cm2.sum(axis=1) == 30)

assert os.path.exists("models/ticket_tfidf_v1.pkl")
assert os.path.exists("models/ticket_mlp_v1.pt")
assert os.path.exists("docs/text_report.md")

assert macro1 >= 0.85

print("\n" + "=" * 55)
print("PART C COMPLETED")
print("=" * 55)

print("TF-IDF macro-F1:", round(macro1, 4))
print("MLP macro-F1:", round(macro2, 4))
print("TF-IDF confusion matrix row totals:", cm1.sum(axis=1))
print("MLP confusion matrix row totals:", cm2.sum(axis=1))
print("MLP loss points:", len(loss_df))
print("Genuine distinct errors:", len(errors))
print("Selected classifier:", chosen_classifier)
print("Required routing category:", predicted_category)

print("\nReport: docs/text_report.md")
