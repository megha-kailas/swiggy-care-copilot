# Part D: Retrieval-Augmented Generation (RAG) Report

## 1. Chunking Strategy

The Care Policy Handbook contains 12 policy sections, P01-P12.

Two chunking strategies were implemented:

- Section-based chunking: one complete chunk per policy section.
- Fixed-size chunking: consecutive 200-character chunks.

The section chunker produced 12 chunks. The fixed-size chunker produced 15 chunks.

Section-based chunking preserves policy boundaries and keeps related rules together. Fixed-size chunking creates more uniform chunks but can split words and sentences.

### Fixed-size boundary examples

1. FIXED_001 ends with "60 minutes or" and FIXED_002 begins with "more after the". This separates the 60-minute compensation rule.
2. FIXED_002 ends with "original paym" and FIXED_003 begins with "ent method". This splits the phrase "original payment method".
3. FIXED_003 ends with "order was pl" and FIXED_004 begins with "aced.". This breaks a sentence across two chunks.

These splits can reduce retrieval quality because important terms and their context may be separated.

## 2. Embeddings and Similarity

Both chunking strategies were embedded using sentence-transformers/all-MiniLM-L6-v2.

- Embedding dimensions: 384.
- Section embedding shape: (12, 384).
- Fixed-size embedding shape: (15, 384).

A custom cosine similarity function was implemented using the dot product and vector norms. It was compared against sklearn cosine_similarity on 20 vector pairs.

The maximum absolute difference was 9.920940557961444e-08, within the required tolerance of 1e-6.

## 3. Retrieval Evaluation

Twelve labelled in-scope questions were evaluated against the expected policy sections.

| Retrieval method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section semantic retrieval | 10/12 (83.33%) | 11/12 (91.67%) |
| Fixed-size semantic retrieval | 9/12 (75.00%) | 11/12 (91.67%) |
| Keyword baseline | 6/12 (50.00%) | 9/12 (75.00%) |

### Section semantic retrieval: top-1 results

| Question | Expected | Retrieved | Correct |
|---|---|---|---|
| Q01 Late delivery compensation | P01 | P04 | No |
| Q02 Refund timeline | P02 | P02 | Yes |
| Q03 Missing item | P03 | P03 | Yes |
| Q04 Food quality | P04 | P04 | Yes |
| Q05 Failed payment | P05 | P05 | Yes |
| Q06 Cash on delivery | P06 | P06 | Yes |
| Q07 Cancellation | P07 | P07 | Yes |
| Q08 Promo codes | P08 | P08 | Yes |
| Q09 Mobile number change | P09 | P09 | Yes |
| Q10 App problem | P10 | P10 | Yes |
| Q11 Gold membership | P11 | P11 | Yes |
| Q12 Escalation | P12 | P10 | No |

Q01 retrieves P04 because the wording about food arriving after an hour is semantically similar to food-quality complaints. P01 is present in the top three.

Q12 retrieves P10 instead of P12. The wording about an unresolved issue for three days does not sufficiently match the escalation policy's wording about 48 hours. P12 is not present in the top three.

The keyword baseline performs less well because users often express policy concepts using different words from the handbook. For example, a question about a missing side dish may not use the exact policy vocabulary.

## 4. Grounded Answer Generation

The prompt builder in src/llm.py includes the following sections:

- Goal
- Context
- Constraint
- Format
- Example

Two worked examples are included: one policy-grounded answer and one out-of-scope refusal.

The deterministic mock LLM extracts evidence from the first retrieved context chunk, removes Markdown headings, and returns the first sentence with its policy citation. It does not generate unsupported policy details.

The answer function retrieves the top three section chunks and uses the top result when its score meets MIN_SCORE.

## 5. Hallucination and Refusal Evaluation

The selected threshold is MIN_SCORE = 0.15.

The lowest in-scope top-1 score was 0.200679 for Q03. The highest out-of-scope top-1 score was 0.109430 for the laptop recommendation question.

| Question | Top-1 score | Result |
|---|---:|---|
| Q01 | 0.359471 | P04 retrieved; incorrect |
| Q02 | 0.475532 | P02 retrieved; correct |
| Q03 | 0.200679 | P03 retrieved; correct |
| Q04 | 0.205890 | P04 retrieved; correct |
| Q05 | 0.544778 | P05 retrieved; correct |
| Q06 | 0.621288 | P06 retrieved; correct |
| Q07 | 0.445273 | P07 retrieved; correct |
| Q08 | 0.449730 | P08 retrieved; correct |
| Q09 | 0.493155 | P09 retrieved; correct |
| Q10 | 0.527177 | P10 retrieved; correct |
| Q11 | 0.647829 | P11 retrieved; correct |
| Q12 | 0.342683 | P10 retrieved; incorrect |
| OOS01 | 0.047081 | Correctly refused |
| OOS02 | 0.109430 | Correctly refused |
| OOS03 | 0.015544 | Correctly refused |

Results:

- Correct policy IDs: 10/12.
- Correct out-of-scope refusals: 3/3.
- In-scope refusals: 0/12.

The threshold separates the tested in-scope and out-of-scope questions. This is an evaluation-set observation, not a guarantee for unseen questions. The two incorrect in-scope retrievals demonstrate that passing the threshold does not guarantee the correct policy is retrieved.

## 6. RAG Compared with Fine-Tuning

RAG retrieves relevant handbook content at query time and uses that content to ground an answer.
It is suitable when policies change frequently because the handbook and its indexed chunks can be updated without retraining a language model.
The similarity threshold can also be adjusted using a labelled evaluation set to control refusal behaviour.
Fine-tuning changes model parameters using training examples and is more appropriate for learning recurring task patterns or output formats.
For this project, ticket classification is better handled by the trained TF-IDF classifier because it learns category boundaries from labelled ticket examples.
RAG is better suited to policy questions because answers must reflect the current handbook and cite its policy IDs.
The deterministic mock LLM provides reproducible demonstration behaviour, but it is not a production generative language model.


## 3.1 Fixed-size and Keyword Baseline: Top-1 Results

| Question | Expected | Fixed-size top-1 | Keyword top-1 |
|---|---|---|---|
| Q01 | P01 | FIXED_005 (P03/P04) | P04 |
| Q02 | P02 | FIXED_003 (P02) | P02 |
| Q03 | P03 | FIXED_004 (P02/P03) | P01 |
| Q04 | P04 | FIXED_005 (P03/P04) | P04 |
| Q05 | P05 | FIXED_006 (P04/P05) | P02 |
| Q06 | P06 | FIXED_008 (P06/P07) | P01 |
| Q07 | P07 | FIXED_009 (P07) | P07 |
| Q08 | P08 | FIXED_010 (P07/P08) | P01 |
| Q09 | P09 | FIXED_012 (P09/P10) | P09 |
| Q10 | P10 | FIXED_012 (P09/P10) | P10 |
| Q11 | P11 | FIXED_008 (P06/P07) | P11 |
| Q12 | P12 | FIXED_013 (P10/P11) | P02 |

For fixed-size retrieval, a chunk is counted as correct when its text overlaps the expected policy section, even if it contains text from an adjacent policy.
