import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ---------------- Load Datasets ----------------
@st.cache_data
def load_data():
    prevention_df = pd.read_csv("C:/Users/SKR/Downloads/synthetic_prevention.csv")  # ✅ Updated
    detection_df = pd.read_csv("C:/Users/SKR/Downloads/social_media_crimes_unique.csv")  # ✅ Updated
    return prevention_df, detection_df

prevention_df, detection_df = load_data()

# ---------------- Prepare Features & Labels ----------------
X_prev = prevention_df["Text/Link"].astype(str)
y_prev = prevention_df["Label"]   # ✅ prevention dataset uses "Label"

X_det = detection_df["crimeadditionalinfo"].astype(str)
y_det = detection_df["label"]     # ✅ detection dataset uses "label"

# ---------------- Train/Test Split ----------------
X_prev_train, X_prev_test, y_prev_train, y_prev_test = train_test_split(X_prev, y_prev, test_size=0.2, random_state=42)
X_det_train, X_det_test, y_det_train, y_det_test = train_test_split(X_det, y_det, test_size=0.2, random_state=42)

# ---------------- Vectorization ----------------
vectorizer_prev = CountVectorizer()
X_prev_train_vec = vectorizer_prev.fit_transform(X_prev_train)
X_prev_test_vec = vectorizer_prev.transform(X_prev_test)

vectorizer_det = CountVectorizer()
X_det_train_vec = vectorizer_det.fit_transform(X_det_train)
X_det_test_vec = vectorizer_det.transform(X_det_test)

# ---------------- Train Models ----------------
model_prev = MultinomialNB()
model_prev.fit(X_prev_train_vec, y_prev_train)

model_det = MultinomialNB()
model_det.fit(X_det_train_vec, y_det_train)

# ---------------- Benchmarks ----------------
# Prevention
y_prev_pred = model_prev.predict(X_prev_test_vec)
prev_accuracy = accuracy_score(y_prev_test, y_prev_pred)
prev_precision = precision_score(y_prev_test, y_prev_pred, average="weighted", zero_division=0)
prev_recall = recall_score(y_prev_test, y_prev_pred, average="weighted", zero_division=0)
prev_f1 = f1_score(y_prev_test, y_prev_pred, average="weighted", zero_division=0)

# Detection
y_det_pred = model_det.predict(X_det_test_vec)
det_accuracy = accuracy_score(y_det_test, y_det_pred)
det_precision = precision_score(y_det_test, y_det_pred, average="weighted", zero_division=0)
det_recall = recall_score(y_det_test, y_det_pred, average="weighted", zero_division=0)
det_f1 = f1_score(y_det_test, y_det_pred, average="weighted", zero_division=0)

# ---------------- Streamlit GUI ----------------
st.title("🛡 Social media Cybercrime Detection & Prevention System")

st.write("This system classifies cybercrime incidents into *Detection* or *Prevention* categories based on your input.")

# Show Benchmarks
st.subheader("📊 Model Performance Benchmarks")
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🔒 Prevention Model")
    st.write(f"*Accuracy:* {prev_accuracy:.2f}")
    st.write(f"*Precision:* {prev_precision:.2f}")
    st.write(f"*Recall:* {prev_recall:.2f}")
    st.write(f"*F1 Score:* {prev_f1:.2f}")

with col2:
    st.markdown("### 🕵 Detection Model")
    st.write(f"*Accuracy:* {det_accuracy:.2f}")
    st.write(f"*Precision:* {det_precision:.2f}")
    st.write(f"*Recall:* {det_recall:.2f}")
    st.write(f"*F1 Score:* {det_f1:.2f}")

# Choose Model
option = st.radio("Choose the system:", ("Prevention", "Detection"))

# User Input
user_input = st.text_area("📝 Enter the incident details here:")

# Predict Button
if st.button("Classify"):
    if user_input.strip() != "":
        if option == "Prevention":
            vec = vectorizer_prev.transform([user_input])
            prediction = model_prev.predict(vec)[0]
            st.success(f"✅ Predicted Prevention Category: *{prediction}*")
        else:
            vec = vectorizer_det.transform([user_input])
            prediction = model_det.predict(vec)[0]
            st.success(f"✅ Predicted Detection Category: *{prediction}*")
    else:
        st.warning("⚠ Please enter some text before classification.")

# ---------------- Extra Info ----------------
with st.expander("ℹ About this system"):
    st.write("""
    - *Prevention model* is trained on synthetic_prevention.csv.
    - *Detection model* is trained on social_media_crimes_unique.csv.
    - Shows *Accuracy, Precision, Recall, and F1-score* for both models.
    """)
