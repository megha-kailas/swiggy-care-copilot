
# Part C: Ticket Text Classification Report

## 1. Dataset and class balance

The dataset contains 900 ticket records and six categories.

| Category              |   Ticket count |
|:----------------------|---------------:|
| app_or_account        |            150 |
| food_quality          |            150 |
| late_delivery         |            150 |
| payment_failure       |            150 |
| refund_status         |            150 |
| wrong_or_missing_item |            150 |

## 2. Text cleaning

The clean_text function lowercases the text, removes web addresses,
email addresses, user mentions, hashtags and order references,
removes punctuation and digits, and tokenises the remaining words.

Five original tickets and their cleaned forms:

| ticket_text                                                                           | cleaned_text                                                                      |
|:--------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                   | got paneer instead of chicken wrong item delivered this is urgent                 |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT                     | card was charged and the app says payment pending this is urgent                  |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474       | incomplete order delivered the raita is absent                                    |
| order delayed by almost an hour, nobody is updating me, thanks                        | order delayed by almost an hour nobody is updating me thanks                      |

### Stemming versus lemmatization

Porter stemming was selected. Stemming is computationally lightweight
and groups related word forms, which is useful for care-routing tasks
where short messages may use different forms of the same word.

The following examples are words from the ticket corpus:

| word        | porter_stem   | verb_lemma   |
|:------------|:--------------|:-------------|
| already     | alreadi       | already      |
| application | applic        | application  |
| are         | are           | be           |

## 3. Bag-of-Words and TF-IDF

| Matrix | Vocabulary size | Shape | Zero cells (%) |
|---|---:|---:|---:|
| Bag-of-Words | 194 | (900, 194) | 96.0704 |
| TF-IDF | 194 | (900, 194) | 96.0704 |

These are exploratory matrices built using all preprocessed tickets.
The predictive classifier below fits its vectorizer only on training
tickets.

### Manual TF-IDF calculation

Selected document index: 0

Selected term: `refund`

- Term count: 1
- Total document terms: 7
- Total documents: 900
- Documents containing term: 129

TF = 1 / 7 = 0.142857

IDF = ln(900 / 129)
= 1.942582

TF-IDF = 0.142857 × 1.942582
= **0.277512**

Top five terms:

| Term    |   Manual TF-IDF |
|:--------|----------------:|
| come    |        0.511931 |
| noth    |        0.511931 |
| back    |        0.421750 |
| promis  |        0.401916 |
| account |        0.373249 |

## 4. Train/test split

An 80/20 stratified split was performed with random_state=42.

- Training records: 720
- Test records: 180
- Test records per category: 30

## 5. Classifier 1: TF-IDF + Logistic Regression

The vectorizer was fitted on training tickets only.

- Maximum iterations: 3000
- C: 10.0
- Solver: liblinear

Macro-F1: **0.9889**

Per-class metrics:

| Category              |   Precision |   Recall |     F1 |
|:----------------------|------------:|---------:|-------:|
| app_or_account        |      0.9667 |   0.9667 | 0.9667 |
| food_quality          |      1.0000 |   1.0000 | 1.0000 |
| late_delivery         |      1.0000 |   0.9667 | 0.9831 |
| payment_failure       |      0.9677 |   1.0000 | 0.9836 |
| refund_status         |      1.0000 |   1.0000 | 1.0000 |
| wrong_or_missing_item |      1.0000 |   1.0000 | 1.0000 |

Confusion matrix:

| Actual / Predicted    |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               29 |              0 |               0 |                 1 |               0 |                       0 |
| food_quality          |                0 |             30 |               0 |                 0 |               0 |                       0 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                0 |              0 |               0 |                 0 |              30 |                       0 |
| wrong_or_missing_item |                0 |              0 |               0 |                 0 |               0 |                      30 |

## 6. Classifier 2: MiniLM + PyTorch MLP

Sentence embeddings were generated using
all-MiniLM-L6-v2 with 384 dimensions.

Network architecture: 384 → 128 → 64 → 6.

- Loss: CrossEntropyLoss
- Optimizer: Adam
- Learning rate: 0.001
- Weight decay: 0.0001
- Dropout: 0.25 and 0.20
- Epochs: 120
- Batch size: 32

Training loss recorded every 10 epochs:

|      epoch |   training_loss |
|-----------:|----------------:|
|  10.000000 |        0.097768 |
|  20.000000 |        0.035887 |
|  30.000000 |        0.019445 |
|  40.000000 |        0.014576 |
|  50.000000 |        0.007573 |
|  60.000000 |        0.006985 |
|  70.000000 |        0.006291 |
|  80.000000 |        0.005069 |
|  90.000000 |        0.008445 |
| 100.000000 |        0.006035 |
| 110.000000 |        0.003684 |
| 120.000000 |        0.002586 |

Macro-F1: **0.9779**

Per-class metrics:

| Category              |   Precision |   Recall |     F1 |
|:----------------------|------------:|---------:|-------:|
| app_or_account        |      0.9355 |   0.9667 | 0.9508 |
| food_quality          |      1.0000 |   0.9667 | 0.9831 |
| late_delivery         |      1.0000 |   0.9667 | 0.9831 |
| payment_failure       |      0.9677 |   1.0000 | 0.9836 |
| refund_status         |      0.9667 |   0.9667 | 0.9667 |
| wrong_or_missing_item |      1.0000 |   1.0000 | 1.0000 |

Confusion matrix:

| Actual / Predicted    |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               29 |              0 |               0 |                 1 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               1 |                       0 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 0 |              29 |                       0 |
| wrong_or_missing_item |                0 |              0 |               0 |                 0 |               0 |                      30 |

Training loss decreased from 0.097768 to 0.002586, indicating that the network learned patterns from the training embeddings. The high test macro-F1 indicates good generalisation on this split, although training loss alone cannot rule out overfitting.

## 7. Classifier comparison

| Classifier | Macro-F1 |
|---|---:|
| TF-IDF + Logistic Regression | 0.9889 |
| MiniLM + PyTorch MLP | 0.9779 |

Per-class F1 comparison:

| category              |   tfidf_f1 |   mlp_f1 |
|:----------------------|-----------:|---------:|
| app_or_account        |     0.9667 |   0.9508 |
| food_quality          |     1.0000 |   0.9831 |
| late_delivery         |     0.9831 |   0.9831 |
| payment_failure       |     0.9836 |   0.9836 |
| refund_status         |     1.0000 |   0.9667 |
| wrong_or_missing_item |     1.0000 |   1.0000 |

## 8. Misclassified tickets and error analysis

There are 4 distinct test tickets misclassified by at
least one classifier. All genuine errors are included below.
No artificial errors have been introduced.

| ticket_text                                                                                                                                                  | true_category   | tfidf_prediction   | mlp_prediction   | likely_cause                                                 |
|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------|:-------------------|:-----------------|:-------------------------------------------------------------|
| cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status   | refund_status      | app_or_account   | Possible ambiguity or vocabulary overlap between categories. |
| The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality    | food_quality       | refund_status    | Multiple complaints: food quality and refund status.         |
| the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery   | app_or_account     | app_or_account   | Multiple complaints: delivery delay and app tracking issue.  |
| unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761                       | app_or_account  | payment_failure    | payment_failure  | Multiple complaints: address update and wallet payment.      |

The observed errors mainly involve multiple complaints in a single
message. For example, a ticket may mention both a refund issue and
an application crash, although the dataset assigns one category.

A future improvement would be multi-label classification or
extracting individual complaints before routing.

## 9. Routing decision

TF-IDF + Logistic Regression was selected because it achieved the higher test macro-F1 in this evaluation. The selected TF-IDF pipeline is used by classify_ticket() for subsequent ticket routing.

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


## Misclassified Test Tickets

The held-out test set contained 180 tickets.

| Evaluation | Errors |
|---|---:|
| TF-IDF + Logistic Regression | 2 |
| MiniLM + PyTorch MLP | 4 |
| Distinct tickets misclassified by at least one model | 4 |
| Assignment requirement | 5 |

### Genuine misclassification examples

**1. Refund status and application issue**
- Actual: refund_status
- TF-IDF: refund_status
- MLP: app_or_account
- Cause: Multiple complaints in one ticket.

**2. Food quality and refund status**
- Actual: food_quality
- TF-IDF: food_quality
- MLP: refund_status
- Cause: Overlapping food-quality and refund-related language.

**3. Delivery delay and application issue**
- Actual: late_delivery
- TF-IDF: app_or_account
- MLP: app_or_account
- Cause: Delivery delay and tracking/application problems appear together.

**4. Address update and payment failure**
- Actual: app_or_account
- TF-IDF: payment_failure
- MLP: payment_failure
- Cause: Address-update and wallet-payment complaints appear together.

### Evaluation limitation

Four distinct genuine misclassified tickets were observed. The assignment asks for at least five distinct examples. The available held-out predictions do not provide a fifth distinct error. No additional example has been fabricated.
