import streamlit as st
import joblib


# Page config 
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="📩",
    layout="centered"
)


# Load model
@st.cache_resource              # Caches the model so it doesn't reload on every interaction
def load_model():
    return joblib.load("model/spam_model.pkl")              # match your exact path

model = load_model()


# UI Layout
st.title("📩 SMS Spam Classifier")
st.markdown("Built with TF-IDF + Naive Bayes · Trained on UCI SMS dataset")

st.divider()


# Text input box
user_input=st.text_area(
    label="Enter an SMS message:",
    placeholder="e.g. Congratulations! You've won a $1000 gift card. Click here to claim.",
    height=120
)


# Predict button
if st.button("🔍 Check Message", use_container_width=True):
    if user_input.strip() == "":
        st.warning("Please enter a message first.")
    else:
        prediction=model.predict([user_input])[0]                    # "spam" or "ham"
        proba=model.predict_proba([user_input])[0]                   # [ham_prob, spam_prob]

        spam_confidence=round(proba[1]*100, 1)
        ham_confidence=round(proba[0]*100, 1)

        st.divider()

        if prediction == "spam":
            st.error(f"🚨 SPAM - {spam_confidence}% confidence")
        else:
            st.success(f"✅ HAM (Not Spam) - {ham_confidence}% confidence")

        #confidence bar
        st.markdown("**Confidence breakdown:**")
        col1, col2 = st.columns(2)
        col1.metric("Ham", f"{ham_confidence}%")
        col2.metric("Spam", f"{spam_confidence}%")

        st.progress(spam_confidence/100)

st.divider()
st.caption("Krish · Spam Classifier Project")