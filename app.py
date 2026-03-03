import streamlit as st
import pandas as pd
import sqlite3
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from transformers import pipeline
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

# --- 1. App Configuration ---
st.set_page_config(page_title="Review Intelligence Hub", layout="wide")

# --- 2. Database & Multi-Tenant Logic ---
def init_db():
    conn = sqlite3.connect('reviews_db.sqlite')
    cursor = conn.cursor()
    
    # NEW: Secure Users Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password_hash TEXT
        )
    ''')
    
    # UPGRADED: Added 'account_owner' for Data Isolation
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS customer_reviews (
            review_id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_owner TEXT,
            customer_id TEXT,
            review_text TEXT,
            sentiment TEXT,
            emotion TEXT,
            category TEXT,
            is_repeat_customer BOOLEAN,
            urgency_score INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    return conn

def check_repeat_customer(customer_id, account_owner, conn):
    """Checks for repeat customers ONLY within the current user's business."""
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM customer_reviews WHERE customer_id = ? AND account_owner = ?", (customer_id, account_owner))
    return cursor.fetchone()[0] > 0

def calculate_urgency(sentiment, emotion, is_repeat):
    score = 10 
    if sentiment == 'Negative': score += 40
    if emotion in ['Anger', 'Disgust']: score += 30
    if emotion == 'Sadness': score += 20
    if is_repeat and sentiment == 'Negative': score += 20
    return min(score, 100)

# --- 3. Security & Authentication Screen ---
def auth_screen(conn):
    """Handles Login and Registration workflows securely."""
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False

    if st.session_state["logged_in"]:
        return True

    st.markdown("<br><br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("<h2 style='text-align: center;'>🔒 Review Intelligence Hub</h2>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center;'>Log in or create a free account to analyze your private customer data.</p>", unsafe_allow_html=True)
        
        tab_login, tab_signup = st.tabs(["Login", "Sign Up"])
        
        # --- LOGIN SYSTEM ---
        with tab_login:
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                if st.form_submit_button("Secure Login", use_container_width=True):
                    cursor = conn.cursor()
                    cursor.execute("SELECT password_hash FROM users WHERE username = ?", (username,))
                    result = cursor.fetchone()
                    
                    if result and check_password_hash(result[0], password):
                        st.session_state["logged_in"] = True
                        st.session_state["current_user"] = username
                        st.rerun()
                    else:
                        st.error("🚨 Incorrect username or password.")
                        
        # --- REGISTRATION SYSTEM ---
        with tab_signup:
            with st.form("signup_form"):
                st.info("Your data is strictly isolated. Other companies cannot see your reviews.")
                new_user = st.text_input("Choose a Username")
                new_pass = st.text_input("Choose a Password", type="password")
                if st.form_submit_button("Create Free Account", use_container_width=True):
                    cursor = conn.cursor()
                    cursor.execute("SELECT * FROM users WHERE username = ?", (new_user,))
                    if cursor.fetchone():
                        st.error("⚠️ Username already exists. Please choose another.")
                    elif len(new_user) < 3 or len(new_pass) < 5:
                        st.error("⚠️ Username must be at least 3 characters and Password at least 5 characters.")
                    else:
                        # Hash the password before saving!
                        hashed_pw = generate_password_hash(new_pass)
                        cursor.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)", (new_user, hashed_pw))
                        conn.commit()
                        st.success("✅ Account successfully created! You can now switch to the Login tab.")
                        
    return False

# --- 4. Advanced AI Models (Cached) ---
@st.cache_resource
def load_nlp_models():
    nltk.download('vader_lexicon', quiet=True)
    sia = SentimentIntensityAnalyzer()
    emotion_classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", return_all_scores=False)
    vector_model = SentenceTransformer('all-MiniLM-L6-v2')
    category_classifier = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")
    return sia, emotion_classifier, vector_model, category_classifier

# --- Helper Functions ---
def get_business_category(text, classifier):
    candidate_labels = ["Product Quality", "Customer Service", "Shipping & Delivery", "Pricing & Billing", "User Experience"]
    try: return classifier(text[:512], candidate_labels)['labels'][0]
    except: return "Uncategorized"

def generate_draft_response(emotion, urgency, category, customer_id):
    if urgency >= 80: return f"URGENT ESCALATION: Hi {customer_id}, I am a senior manager. I see we dropped the ball regarding {category}. I am looking into your account immediately. When are you free for a brief call?"
    elif emotion == 'Joy': return f"Hi {customer_id}, thank you so much for the amazing feedback on our {category}! As a thank you, here is a 10% discount code for your next visit."
    elif emotion in ['Sadness', 'Disappointment', 'Anger']: return f"Hi {customer_id}, we are truly sorry that your experience with our {category} didn't meet your expectations. We'd love to make this right. Please DM us your order number."
    else: return f"Hi {customer_id}, thank you for taking the time to leave your feedback regarding {category}. We appreciate your business."

@st.cache_data
def convert_df_to_csv(df):
    # Drop the internal account_owner column before letting the user download the CSV
    export_df = df.drop(columns=['account_owner'], errors='ignore')
    return export_df.to_csv(index=False).encode('utf-8')

def generate_executive_summary(df):
    if df.empty: return "Not enough data to generate a report."
    total_reviews = len(df)
    avg_urgency = df['urgency_score'].mean()
    top_emotion = df['emotion'].mode()[0] if not df['emotion'].empty else "N/A"
    top_category = df['category'].mode()[0] if not df['category'].empty else "N/A"
    neg_percent = (len(df[df['sentiment'] == 'Negative']) / total_reviews) * 100 if total_reviews > 0 else 0
    return f"""
    **Automated Brand Health Summary**
    *Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M")}*
    
    The system has processed a total of **{total_reviews} customer reviews**. 
    Currently, the average urgency score across all tickets is **{avg_urgency:.1f}/100**. 
    The most dominant emotional driver among your customers right now is **{top_emotion}**. 
    Our AI indicates that **{top_category}** is the most frequently mentioned business area in recent feedback.
    Additionally, **{neg_percent:.1f}%** of your recent reviews are classified as strictly negative.
    """

# --- 5. Main Application ---
def main():
    conn = init_db()
    
    # SECURITY GATEWAY: Block access if not logged in
    if not auth_screen(conn):
        return
        
    current_user = st.session_state["current_user"]
    
    # SIDEBAR: User Session Management & Developer Profile
    with st.sidebar:
        st.markdown(f"🏢 **Logged in:** `{current_user}`")
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state["logged_in"] = False
            st.session_state["current_user"] = None
            st.rerun()
            
        st.divider()
        
        # --- NEW: Professional Developer Profile ---
        st.markdown("### 👨‍💻 Developed By")
        st.info("""
        **Vangari Sai Sampath** *Application Architect & AI Developer* Built with Python, Streamlit, and state-of-the-art NLP models.
        """)
        
        st.markdown("Interested in custom enterprise applications, AI integrations, or technical consulting?")
        
        # Native Streamlit link button that opens the user's default email client
        st.link_button(
            label="✉️ Send Enquiry via Email", 
            url="mailto:saisampath786@gmail.com?subject=Enquiry:%20Customer%20Review%20Intelligence%20App",
            use_container_width=True
        )
            
    st.title("Customer Review Intelligence Hub")
    
    with st.spinner("Initializing AI Engines..."):
        sia, emotion_classifier, vector_model, category_classifier = load_nlp_models()
        
    tab_submit, tab_dashboard, tab_action, tab_semantic, tab_report = st.tabs([
        "📝 Ingest & Upload", "📊 Analytics", "🚨 Action Center", "🧠 AI Strategy & Search", "📈 Reporting & Export"
    ])
    
    # --- TAB 1: Ingest & Bulk Upload ---
    with tab_submit:
        col_single, col_bulk = st.columns(2)
        
        with col_single:
            st.markdown("### Single Review Entry")
            with st.form("review_form"):
                cust_id = st.text_input("Customer ID", placeholder="CUST-1001")
                review_text = st.text_area("Review Text", placeholder="Enter feedback...")
                if st.form_submit_button("Analyze & Save") and cust_id and review_text:
                    scores = sia.polarity_scores(review_text)
                    sentiment = 'Positive' if scores['compound'] >= 0.05 else 'Negative' if scores['compound'] <= -0.05 else 'Neutral'
                    try: emotion = emotion_classifier(review_text[:512])[0]['label'].capitalize()
                    except: emotion = "Unknown"
                    
                    category = get_business_category(review_text, category_classifier)
                    is_repeat = check_repeat_customer(cust_id, current_user, conn)
                    urgency = calculate_urgency(sentiment, emotion, is_repeat)
                    
                    cursor = conn.cursor()
                    # SECURE INSERT: Tags this row with the current user's username
                    cursor.execute('INSERT INTO customer_reviews (account_owner, customer_id, review_text, sentiment, emotion, category, is_repeat_customer, urgency_score) VALUES (?, ?, ?, ?, ?, ?, ?, ?)', 
                                   (current_user, cust_id, review_text, sentiment, emotion, category, is_repeat, urgency))
                    conn.commit()
                    st.success(f"Saved to {current_user}'s account! Category: {category} | Emotion: {emotion}")

        with col_bulk:
            st.markdown("### 📂 Bulk Excel/CSV Upload")
            uploaded_file = st.file_uploader("Upload dataset", type=['csv', 'xlsx'])
            if uploaded_file is not None:
                if st.button("Process Batch File"):
                    with st.spinner("Running deep AI analysis on bulk data..."):
                        try:
                            if uploaded_file.name.endswith('.csv'):
                                try: batch_df = pd.read_csv(uploaded_file, encoding='utf-8', on_bad_lines='skip', engine='python')
                                except:
                                    uploaded_file.seek(0)
                                    batch_df = pd.read_csv(uploaded_file, encoding='latin1', on_bad_lines='skip', engine='python')
                            else: batch_df = pd.read_excel(uploaded_file)
                                
                            if 'customer_id' not in batch_df.columns or 'review_text' not in batch_df.columns:
                                st.error("Validation Failed: Missing required columns 'customer_id' or 'review_text'.")
                            else:
                                records_to_insert = []
                                progress_bar = st.progress(0)
                                total_rows = len(batch_df)
                                
                                for index, row in batch_df.iterrows():
                                    c_id = str(row['customer_id'])
                                    r_text = str(row['review_text'])
                                    if pd.isna(r_text) or r_text.strip() == "": continue
                                        
                                    scores = sia.polarity_scores(r_text)
                                    sentiment = 'Positive' if scores['compound'] >= 0.05 else 'Negative' if scores['compound'] <= -0.05 else 'Neutral'
                                    try: emotion = emotion_classifier(r_text[:512])[0]['label'].capitalize()
                                    except: emotion = "Unknown"
                                    
                                    category = get_business_category(r_text, category_classifier)
                                    is_repeat = check_repeat_customer(c_id, current_user, conn)
                                    urgency = calculate_urgency(sentiment, emotion, is_repeat)
                                    
                                    # Tagging batch inserts with current_user
                                    records_to_insert.append((current_user, c_id, r_text, sentiment, emotion, category, is_repeat, urgency))
                                    if index % 10 == 0: progress_bar.progress(min((index + 1) / total_rows, 1.0))
                                
                                cursor = conn.cursor()
                                cursor.executemany('''
                                    INSERT INTO customer_reviews 
                                    (account_owner, customer_id, review_text, sentiment, emotion, category, is_repeat_customer, urgency_score) 
                                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                ''', records_to_insert)
                                conn.commit()
                                progress_bar.progress(1.0)
                                st.success(f"Successfully processed {len(records_to_insert)} reviews for {current_user}!")
                        except Exception as e: st.error(f"Error: {e}")

    # --- DATA ISOLATION QUERY ---
    # We ONLY pull data that belongs to the person logged in.
    df = pd.read_sql_query("SELECT * FROM customer_reviews WHERE account_owner = ?", conn, params=(current_user,))

    # --- TAB 2: Analytics ---
    with tab_dashboard:
        if not df.empty:
            st.markdown("### 📈 Brand Health Metrics")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Reviews", len(df))
            m2.metric("Repeat Customers", len(df[df['is_repeat_customer'] == True]['customer_id'].unique()))
            m3.metric("Average Urgency", f"{df['urgency_score'].mean():.1f}")
            m4.metric("Negative Sentiment %", f"{(len(df[df['sentiment'] == 'Negative']) / len(df) * 100):.1f}%")
            st.divider()
            c1, c2 = st.columns(2)
            with c1: st.plotly_chart(px.pie(df, names='sentiment', title='Overall Sentiment', hole=0.4, color='sentiment', color_discrete_map={'Positive':'#2ecc71', 'Negative':'#e74c3c', 'Neutral':'#95a5a6'}), use_container_width=True)
            with c2:
                cat_counts = df['category'].value_counts().reset_index()
                cat_counts.columns = ['category', 'count']
                st.plotly_chart(px.bar(cat_counts, x='count', y='category', orientation='h', title='Reviews by Business Area', color='category'), use_container_width=True)
            st.divider()
            c3, c4 = st.columns(2)
            with c3:
                emo_counts = df['emotion'].value_counts().reset_index()
                emo_counts.columns = ['emotion', 'count']
                st.plotly_chart(px.bar(emo_counts, x='emotion', y='count', title='Deep Emotion Breakdown', color='emotion'), use_container_width=True)
            with c4:
                df['date'] = pd.to_datetime(df['timestamp']).dt.date
                trend_df = df.groupby('date')['urgency_score'].mean().reset_index()
                st.plotly_chart(px.line(trend_df, x='date', y='urgency_score', title='Average Urgency Score Over Time', markers=True), use_container_width=True)

    # --- TAB 3: Action Center ---
    with tab_action:
        st.markdown("### 🚨 High Priority Tickets")
        urgent_df = df[df['urgency_score'] >= 70].sort_values(by='urgency_score', ascending=False)
        if urgent_df.empty:
            st.success("All caught up! No high-urgency reviews currently in the queue.")
        else:
            st.markdown("#### 🛠️ Bulk Operations")
            col_bulk1, col_bulk2 = st.columns(2)
            with col_bulk1:
                st.download_button(label="⬇️ Download Active Urgent Tickets (CSV)", data=convert_df_to_csv(urgent_df), file_name=f"active_urgent_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv", use_container_width=True)
            with col_bulk2:
                if st.button("✅ Mark ALL Urgent Tickets as Resolved", type="primary", use_container_width=True):
                    cursor = conn.cursor()
                    # Secure update: Only modifies current user's tickets
                    cursor.execute("UPDATE customer_reviews SET urgency_score = 0 WHERE urgency_score >= 70 AND account_owner = ?", (current_user,))
                    conn.commit()
                    st.rerun()
            st.divider()
            
            for _, row in urgent_df.iterrows():
                badge = "⭐ Repeat" if row['is_repeat_customer'] else "New"
                with st.expander(f"🔴 Score {row['urgency_score']}: {row['customer_id']} | Area: {row['category']} | {badge}"):
                    st.write(f"**Emotion:** {row['emotion']} | **Review:** {row['review_text']}")
                    col_btn, col_msg = st.columns([1, 4])
                    with col_btn:
                        if st.button("✅ Mark Resolved", key=f"resolve_{row['review_id']}"):
                            cursor = conn.cursor()
                            # Secure update
                            cursor.execute("UPDATE customer_reviews SET urgency_score = 0 WHERE review_id = ? AND account_owner = ?", (row['review_id'], current_user))
                            conn.commit()
                            st.rerun() 
                    with col_msg: st.caption("Clear this ticket from the active queue.")
        
        st.divider()
        st.markdown("### 🗄️ Past Resolved Cases (Audit Archive)")
        resolved_df = df[df['urgency_score'] == 0].sort_values(by='timestamp', ascending=False)
        if resolved_df.empty: st.info("No resolved cases found in the archive yet.")
        else:
            col_met, col_dl = st.columns([1, 3])
            with col_met: st.metric("Total Tickets Resolved", len(resolved_df))
            with col_dl:
                st.markdown("<br>", unsafe_allow_html=True)
                st.download_button(label="⬇️ Download Resolved Cases Archive (CSV)", data=convert_df_to_csv(resolved_df), file_name=f"resolved_archive_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv", use_container_width=True)

    # --- TAB 4: AI Strategy & Semantic Search ---
    with tab_semantic:
        st.markdown("### 🔎 Semantic Idea Search")
        if not df.empty:
            query = st.text_input("Enter a concept to search within your reviews (e.g., 'hard to use'):")
            if query:
                with st.spinner("Searching meaning..."):
                    q_emb = vector_model.encode([query])
                    r_emb = vector_model.encode(df['review_text'].tolist())
                    df['sim_score'] = cosine_similarity(q_emb, r_emb)[0]
                    matches = df[df['sim_score'] > 0.3].sort_values(by='sim_score', ascending=False).head(5)
                    if matches.empty: st.info("No conceptual matches found.")
                    else:
                        for _, r in matches.iterrows():
                            st.write(f"**Match: {r['sim_score']:.2f} | Category: {r['category']} | Emotion: {r['emotion']}**")
                            st.write(f"\"{r['review_text']}\"")
                            st.divider()
                            
            st.markdown("### 🤖 Smart Auto-Responder")
            def format_review_dropdown(review_id):
                row = df[df['review_id'] == review_id].iloc[0]
                snippet = row['review_text'][:40] + "..." if len(row['review_text']) > 40 else row['review_text']
                return f"{row['customer_id']} | {row['category']} | \"{snippet}\""
                
            s_id = st.selectbox("Select a review to draft a response for:", options=df['review_id'].tolist(), format_func=format_review_dropdown)
            s_row = df[df['review_id'] == s_id].iloc[0]
            st.info(f"**Full Review:** {s_row['review_text']}")
            draft = generate_draft_response(s_row['emotion'], s_row['urgency_score'], s_row['category'], s_row['customer_id'])
            st.text_area("AI Generated Draft:", value=draft, height=120)

    # --- TAB 5: Reporting & Export ---
    with tab_report:
        st.markdown("### 📋 Automated Executive Summary")
        st.info(generate_executive_summary(df))
        st.divider()
        st.markdown("### 📥 Data Export")
        if not df.empty: st.download_button("⬇️ Download Enriched AI Dataset (CSV)", data=convert_df_to_csv(df), file_name="enriched_ai_reviews.csv", mime="text/csv")

    conn.close()

if __name__ == "__main__":
    main()
    