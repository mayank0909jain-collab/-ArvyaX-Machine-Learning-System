import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score




train = pd.read_csv(r"C:\ArvyaX_Project\ArvyaX_Project\Sample_arvyax_reflective_dataset.xlsx - Dataset_120.csv")

test = pd.read_csv(r"C:\ArvyaX_Project\ArvyaX_Project\arvyax_test_inputs_120.xlsx - Sheet1.csv")

train["journal_text"] = train["journal_text"].astype(str)
test["journal_text"] = test["journal_text"].astype(str)




def create_features(df):
    df["text_length"] = df["journal_text"].apply(len)
    df["word_count"] = df["journal_text"].apply(lambda x: len(x.split()))
    df["stress_energy_ratio"] = df["stress_level"] / (df["energy_level"] + 1)
    return df

train = create_features(train)
test = create_features(test)




categorical_features = [
"ambience_type",
"time_of_day",
"previous_day_mood",
"face_emotion_hint",
"reflection_quality"
]

numeric_features = [
"duration_min",
"sleep_hours",
"energy_level",
"stress_level",
"text_length",
"word_count",
"stress_energy_ratio"
]



numeric_pipeline = Pipeline([
("imputer", SimpleImputer(strategy="mean")),
("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
("imputer", SimpleImputer(strategy="most_frequent")),
("onehot", OneHotEncoder(handle_unknown="ignore"))
])

text_pipeline = TfidfVectorizer(
max_features=2000,
ngram_range=(1,2),
stop_words="english",
min_df=2
)


preprocessor = ColumnTransformer([
("text", text_pipeline, "journal_text"),
("num", numeric_pipeline, numeric_features),
("cat", categorical_pipeline, categorical_features)
])




X = train.drop(["emotional_state","intensity"], axis=1)

y_state = train["emotional_state"]
y_intensity = train["intensity"]




X_train, X_val, y_state_train, y_state_val, y_int_train, y_int_val = train_test_split(
    X,
    y_state,
    y_intensity,
    test_size=0.2,
    random_state=42
)




state_model = Pipeline([
("preprocess", preprocessor),
("model", LogisticRegression(max_iter=500))
])

state_model.fit(X_train, y_state_train)




intensity_model = Pipeline([
("preprocess", preprocessor),
("model", LogisticRegression(max_iter=500))
])

intensity_model.fit(X_train, y_int_train)



state_pred_val = state_model.predict(X_val)
intensity_pred_val = intensity_model.predict(X_val)

print("STATE ACCURACY")
print(accuracy_score(y_state_val, state_pred_val))

print("\nINTENSITY ACCURACY")
print(accuracy_score(y_int_val, intensity_pred_val))




state_test = state_model.predict(test)
intensity_test = intensity_model.predict(test)

probs_test = intensity_model.predict_proba(test)
confidence_test = probs_test.max(axis=1)

uncertain_test = (confidence_test < 0.6).astype(int)




def decision_engine(state, intensity, stress, energy, time):

    if stress >= 4 and energy <= 2:
        return "box_breathing", "now"

    if energy >= 4 and state in ["focused","calm"]:
        return "deep_work", "now"

    if intensity >= 4 and stress >= 4:
        return "grounding", "within_15_min"

    if energy <= 2:
        return "rest", "later_today"

    if time in ["night","late_evening"]:
        return "sleep", "tonight"

    if stress >= 3:
        return "journaling", "within_15_min"

    return "light_planning", "later_today"




actions = []
timings = []

for i,row in test.iterrows():

    action,time = decision_engine(
        state_test[i],
        intensity_test[i],
        row["stress_level"],
        row["energy_level"],
        row["time_of_day"]
    )

    actions.append(action)
    timings.append(time)




output = pd.DataFrame({

"id": test["id"],
"predicted_state": state_test,
"predicted_intensity": intensity_test,
"confidence": confidence_test,
"uncertain_flag": uncertain_test,
"what_to_do": actions,
"when_to_do": timings

})

output.to_csv("predictions.csv", index=False)

print("✅ predictions.csv saved successfully")