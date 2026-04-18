#  Error Analysis

I analyzed model failures to understand limitations.

---

##  Failure Case 1: Very Short Text
Example: "ok", "fine"

Problem:
- No emotional signal in text
- Model relies only on metadata

---

##  Failure Case 2: Conflicting Signals
Example:
"I feel tired but motivated"

Problem:
- Mixed emotional signals confuse model

---

##  Failure Case 3: High stress but positive text
Problem:
- Metadata and text contradict each other

---

##  Failure Case 4: Missing values
Problem:
- Some rows have NaN in sleep or stress

---

##  Failure Case 5: Ambiguous emotion words
Example:
"it's okay"

Problem:
- Can be calm or neutral

---

##  Failure Case 6: Repetitive short patterns
Example:
"good good good"

Problem:
- TF-IDF overfits repetition

---

##  Failure Case 7: Low data diversity
Problem:
- Similar patterns in dataset reduce generalization

---

##  Failure Case 8: Intensity misclassification
Problem:
- Model confuses adjacent classes (3 vs 4)

---

##  Failure Case 9: Weak contextual understanding
Problem:
- No deep semantic understanding of text

---

##  Failure Case 10: Noisy labels
Problem:
- Human annotations inconsistent

---

##  Improvements
- Use transformer-based embeddings (BERT-like models)
- Better feature balancing
- Data cleaning & label correction