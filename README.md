#  ArvyaX Machine Learning System

## Problem Statement
This system predicts a user's emotional state and intensity based on journal text and contextual signals, and then recommends meaningful actions to guide mental well-being.

---

##  Approach

We treat this as a **multi-task machine learning problem**:

1. Emotional State Prediction (Classification)
2. Intensity Prediction (Classification: 1–5)
3. Decision Engine (Rule-based reasoning system)

---

##  Features Used

### Text Features
- journal_text processed using TF-IDF (n-grams 1–2)

### Metadata Features
- stress_level
- energy_level
- sleep_hours
- duration_min
- time_of_day
- previous_day_mood
- reflection_quality

### Engineered Features
- text_length
- word_count
- stress_energy_ratio

---

##  Models Used
- Logistic Regression for Emotional State
- Logistic Regression for Intensity

---

##  Decision Engine
Rule-based system that recommends:
- what to do (e.g., breathing, deep work, rest)
- when to do it (now, within_15_min, later_today, etc.)

---

##  How to Run

```bash
python main.py



---

##  Output File
- predictions.csv contains final predictions and recommendations

---

##  Key Idea
The system goes beyond prediction and focuses on **guidance and emotional understanding**.