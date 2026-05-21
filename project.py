import streamlit as st
import pandas as pd
from streamlit_option_menu import option_menu
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
import cohere

# --- API Keys ---
APP_API_KEY = "AIzaSyALE0r2lSq4nbZU9P7BQHes2Vo7FkVNXyI"  # your login key
COHERE_API_KEY = "ZwDvugBaDa7BiNAHIWxqYkTBVlYfZjEh4WvyXUtV"

# --- Cohere Client Init ---
co = cohere.Client(COHERE_API_KEY)

# --- Load and preprocess dataset ---
df = pd.read_csv("chat_dataset.csv")

le = LabelEncoder()
df["sentiment"] = le.fit_transform(df["sentiment"])
x = df["message"]
y = df["sentiment"]

vectorizer = TfidfVectorizer(stop_words='english')
x_vectorized = vectorizer.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(x_vectorized, y, test_size=0.2, random_state=42)

rf_classifier = RandomForestClassifier(n_estimators=200, random_state=42)
rf_classifier.fit(x_train, y_train)

sentiment_counts = df["sentiment"].value_counts()
sentiment_labels = le.inverse_transform(sentiment_counts.index)

# --- Session state for login and prediction history ---
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_logs" not in st.session_state:
    st.session_state.user_logs = []
if "live_blog_logs" not in st.session_state:
    st.session_state.live_blog_logs = []

# --- Bad words list ---
BAD_WORDS = ["bitch", "fuck", "asshole", "bastard", "shit"]

# --- Login Page ---
if not st.session_state.logged_in:
    st.title("🔐 Login Required")
    with st.form("login_form"):
        email = st.text_input("Enter your email")
        password = st.text_input("Enter your password", type="password")
        submit = st.form_submit_button("Login")
        if submit:
            if email == "marvi@gmail.com" and password == "1234":
                st.success("✅ Login successful!")
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("❌ Invalid credentials")

# --- Main App ---
if st.session_state.logged_in:
    with st.sidebar:
        selected = option_menu(
            "Admin Panel", ["Dashboard", "Predict", "Live Blog", "About us", "Dataset", "Logout"],
            icons=["cast", "robot", "chat-dots", "people", "table", "box-arrow-right"],
            menu_icon="cast", default_index=0, orientation="vertical"
        )

    # --- Dashboard ---
    if selected == "Dashboard":
        st.title("📊 Sentiment Analysis Dashboard")
        st.write("Welcome to the chat sentiment analysis system.\n")

        fig, ax = plt.subplots(figsize=(3, 4))
        ax.pie(sentiment_counts, labels=sentiment_labels, autopct="%1.1f%%", startangle=140,
               colors=["#66b3ff", "#99ff99", "#ff9999"])
        ax.set_title("Sentiment Distribution in Dataset")
        ax.axis("equal")
        st.pyplot(fig)

        st.subheader("🔢 Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Messages", len(df))
        col2.metric("Positive", sentiment_counts.get(le.transform(["positive"])[0], 0))
        col3.metric("Neutral", sentiment_counts.get(le.transform(["neutral"])[0], 0))
        col4.metric("Negative", sentiment_counts.get(le.transform(["negative"])[0], 0))

    # --- Predict Page ---
    elif selected == "Predict":
        st.title("🤖 Real-time Sentiment Prediction")
        user_input = st.text_input("Enter a chat message:")
        if st.button("Analyze"):
            if user_input:
                user_vector = vectorizer.transform([user_input])
                prediction = rf_classifier.predict(user_vector)
                predicted_label = le.inverse_transform(prediction)[0]
                st.success(f"Predicted Sentiment: **{predicted_label}**")
                st.session_state.user_logs.append({
                    "message": user_input,
                    "sentiment": predicted_label
                })
            else:
                st.warning("Please enter a message.")
        if st.session_state.user_logs:
            st.subheader("📝 Prediction History")
            history_df = pd.DataFrame(st.session_state.user_logs)
            st.dataframe(history_df)
            st.download_button("📥 Download History as CSV", history_df.to_csv(index=False),
                               file_name="prediction_history.csv", mime="text/csv")

    # --- Live Blog Comment Analysis + Cohere ---
    elif selected == "Live Blog":
        st.title("📝 Live Blog Comment Sentiment Analysis")
        api_key_input = st.text_input("Enter your API Key:", type="password")
        if api_key_input == APP_API_KEY:
            st.success("API key verified! You can enter live blog comments now.")
            live_comment = st.text_input("Enter live blog comment:")

            if st.button("Analyze Live Comment"):
                if not live_comment:
                    st.warning("Please enter a live blog comment.")
                elif any(word in live_comment.lower() for word in BAD_WORDS):
                    st.error("🚫 Inappropriate language detected. Please revise your comment.")
                else:
                    # Sentiment prediction
                    live_vector = vectorizer.transform([live_comment])
                    live_pred = rf_classifier.predict(live_vector)
                    live_label = le.inverse_transform(live_pred)[0]

                    # Cohere auto-reply
                    try:
                        prompt = f"User: {live_comment}\nModerator:"
                        response = co.generate(
                            model="command-xlarge",
                            prompt=prompt,
                            max_tokens=50,
                            temperature=0.7
                        )
                        if response and hasattr(response, "generations") and response.generations:
                            reply = response.generations[0].text.strip()
                        else:
                            reply = "⚠️ No reply generated."
                    except Exception as e:
                        reply = f"⚠️ Cohere error: {str(e)}"

                    st.success(f"Predicted Sentiment: **{live_label}**")
                    st.info(f"🗨️ Auto-Reply: {reply}")

                    st.session_state.live_blog_logs.append({
                        "comment": live_comment,
                        "sentiment": live_label,
                        "reply": reply
                    })

            if st.session_state.live_blog_logs:
                st.subheader("📋 Live Blog Comment History")
                live_df = pd.DataFrame(st.session_state.live_blog_logs)
                st.dataframe(live_df)
                st.download_button("📥 Download Live Blog CSV",
                                   data=live_df.to_csv(index=False),
                                   file_name="live_blog_comment_history.csv",
                                   mime="text/csv")
        else:
            st.info("🔑 Please enter your API Key to access live blog comment analysis.")

    # --- About Us ---
    elif selected == "About us":
        st.header("📌 About the Project")
        st.markdown("""
        ### 💬 Chat Sentiment Analyzer
        
        Welcome to the **Chat Sentiment Analyzer** — a machine learning-powered web application built to detect the emotional tone in chat messages in real time.

        This project uses artificial intelligence to classify user-generated chat messages into three primary sentiments:
        - 😊 **Positive**
        - 😐 **Neutral**
        - 😠 **Negative**

        ### 🔍 How It Works

        - ✨ Uses **TF-IDF Vectorization** to convert text into meaningful numerical features.
        - 🌲 Applies a **Random Forest Classifier** trained on a custom chat dataset.
        - 🧠 Analyzes input messages instantly and provides live sentiment predictions.
        - 💻 Developed using **Python** and **Streamlit** for an intuitive and interactive interface.

        ### 📊 Dataset Information

        - **Format:** CSV
        - **Columns:** `message`, `sentiment`
        - **Sentiment Labels:** Positive, Neutral, Negative
        - **Dataset Type:** Custom, labeled chat-based conversation samples

        ### 👨‍💻 Developed By

        - **Ladani Marvi**  
          Department of Computer Engineering  
          Government Polytechnic for Girls, Ahmedabad  

        This project is part of an internship in **Machine Learning**, focusing on real-world applications of Natural Language Processing.

        """)

    # --- Dataset ---
    elif selected == "Dataset":
        st.header("📂 Chat Dataset")
        st.dataframe(df)

    # --- Logout ---
    elif selected == "Logout":
        st.session_state.logged_in = False
        st.success("Logged out successfully.")
        st.rerun()
