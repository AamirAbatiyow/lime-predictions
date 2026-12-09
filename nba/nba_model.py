import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt

# -----------------------------
# Load and flatten JSON dataset
# -----------------------------
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

with open(DATA_DIR / 'lebron_games.json', 'r') as f:
    data = json.load(f)

records = []
for sample in data:
    flat = {}
    # Player stats
    for k, v in sample['player_stats'].items():
        flat[f'player_{k}'] = v
    # Game context
    for k, v in sample['game_context'].items():
        flat[f'game_{k}'] = v
    # Opponent defense
    for k, v in sample['opponent_defense'].items():
        flat[f'opp_{k}'] = v
    # Target
    flat['result'] = sample['result']
    records.append(flat)

df = pd.DataFrame(records)

# -----------------------------
# Encode categorical features
# -----------------------------
# Identify object (string) columns
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
categorical_cols.remove('result')  # target is separate

# Encode object columns
for col in categorical_cols:
    df[col] = df[col].astype('category').cat.codes

# -----------------------------
# Encode target
# -----------------------------
le = LabelEncoder()
df['result_encoded'] = le.fit_transform(df['result'])

# -----------------------------
# Features and target
# -----------------------------
X = df.drop(columns=['result', 'result_encoded'])
y = df['result_encoded']

# -----------------------------
# Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Train XGBoost
# -----------------------------
clf = XGBClassifier(
    objective='multi:softprob',
    num_class=len(le.classes_),
    eval_metric='mlogloss',
    use_label_encoder=False
)
clf.fit(X_train, y_train)

print("✅ Model trained")
print(f"Test accuracy: {clf.score(X_test, y_test):.2f}")

# -----------------------------
# LIME Explainer
# -----------------------------
feature_names = X_train.columns.tolist()
explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train.to_numpy(),
    feature_names=feature_names,
    class_names=le.classes_.tolist(),
    mode='classification'
)

# Pick a sample to explain
i = 1
sample_input = X_test.iloc[i].to_numpy()
true_class = le.inverse_transform([y_test.iloc[i]])[0]
pred_class = le.inverse_transform([clf.predict([sample_input])[0]])[0]

print("True class:", true_class)
print("Predicted class:", pred_class)

# Wrapper to ensure predict_proba works with LIME
def predict_fn_proba(x):
    return clf.predict_proba(x)

# Explain all classes
num_classes = len(le.classes_)
exp = explainer.explain_instance(
    data_row=sample_input,
    predict_fn=predict_fn_proba,
    num_features=10,
    labels=list(range(num_classes))  # force explanation for all classes
)

# Plot explanation for all classes
for label in exp.available_labels():
    fig = exp.as_pyplot_figure(label=label)
    plt.title(f"LIME explanation for class: {le.inverse_transform([label])[0]}")
    plt.show()

# Print top features for each class
for label in exp.available_labels():
    print(f"\nClass {le.inverse_transform([label])[0]} explanation:")
    for feature, weight in exp.as_list(label=label):
        print(f"{feature}: {weight:.3f}")

# -----------------------------
# Save XGBoost model
# -----------------------------
clf.save_model(str(DATA_DIR / "lebron_model.json"))
