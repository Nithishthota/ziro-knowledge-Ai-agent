import streamlit as st
import pandas as pd
from io import BytesIO
from analyzer import prepare_problem_queries, validate_kb
from clustering import cluster_questions
from knowledge_checker import check_knowledge_gaps
from article_generator import make_article, make_faq
from report_generator import make_gap_report, make_markdown_report


from pathlib import Path
from io import StringIO

APP_DIR = Path(__file__).resolve().parent

# Fallback sample data means the app can still start if the GitHub data/
# folder was accidentally omitted. Uploaded files can still be used normally.
FALLBACK_SAMPLES = {
    "sample_tickets.csv": """ticket_id,question,agent_feedback,handle_time_minutes,resolution_summary,agent_notes
T001,How do I reset my account password?,Unhelpful,18,Customer could not find reset instructions,Agent searched old internal chat
T002,I forgot my password and cannot sign in,Unhelpful,22,Password reset link was not clear,No current KB steps found
T003,How can I change my registered mobile number?,Helpful,5,Customer updated profile,Existing profile article helped
T004,Money was deducted but my order failed,Unhelpful,30,Payment status needed manual checking,Agent escalated to payments team
T005,Payment deducted but order not placed,Unhelpful,27,Order was not created after payment,Agent searched internal chat
T006,Where can I see my refund status?,Unhelpful,19,Customer needed refund tracking steps,Existing article may be incomplete
T007,How can I update my delivery address?,Helpful,6,Customer changed address,Existing profile article helped
T008,My refund has not arrived how do I track it?,Unhelpful,21,Customer asked for refund timeline,Agent could not find clear timeline
T009,How do I download my invoice?,Unhelpful,17,Invoice download steps unclear,Documentation gap suspected
T010,Where can I get the bill for my order?,Unhelpful,16,Customer could not locate invoice,Documentation gap suspected
""",
    "kb_articles.csv": """article_id,title,content
KB01,Password Reset,Customers can reset their account password from the sign in page using the Forgot Password link. Follow the email verification instructions.
KB02,Profile Management,Customers can update profile details including their registered mobile number and delivery address from account settings.
KB03,Payment Methods,This article describes supported payment methods and how to add or remove a payment method. It does not explain failed orders after a successful debit.
KB04,Refund Basics,Refunds are processed after an order cancellation or return is approved. Contact support for transaction-specific questions.
""",
    "query_logs.csv": """query,result_count
payment successful but order missing,0
how to download tax invoice,0
refund tracking timeline,0
change phone number,4
password reset link not received,0
""",
}

def load_sample_csv(filename):
    sample_path = APP_DIR / "data" / filename
    if sample_path.exists():
        return load_sample_csv(Path(sample_path).name)
    return pd.read_csv(StringIO(FALLBACK_SAMPLES[filename])).fillna("")

st.set_page_config(page_title="Ziro Knowledge Gap Detector", page_icon="🧠", layout="wide")

st.title("🧠 Ziro Digital — Knowledge Base Gap Detector")
st.caption("Find recurring unanswered customer questions and draft better support documentation.")

with st.sidebar:
    st.header("Analysis settings")
    high_handle_time = st.number_input("High handle time threshold (minutes)", min_value=1, max_value=240, value=15)
    n_clusters = st.slider("Question clusters", min_value=2, max_value=8, value=3)
    use_transformer = st.checkbox("Use Sentence Transformers (optional)", value=False,
        help="Requires the optional sentence-transformers package and downloads a model. Leave off for the lightweight free mode.")
    st.divider()
    st.caption("Privacy: files are processed by this app session. Use synthetic or anonymized data; do not upload personal customer information.")

with st.expander("1. Get started / expected CSV columns", expanded=True):
    st.markdown("""
    Upload three CSV files. Column names can vary; the app recognizes common alternatives.

    **Tickets:** `ticket_id`, `question`, `agent_feedback`, `handle_time_minutes`, `resolution_summary`, `agent_notes`

    **Knowledge base:** `article_id`, `title`, `content`

    **Query logs:** `query`, `result_count` (zero means no results)

    You can download working sample files below. The sample data is fictional.
    """)
    sample_tickets = load_sample_csv("sample_tickets.csv")
    sample_kb = load_sample_csv("kb_articles.csv")
    sample_logs = load_sample_csv("query_logs.csv")
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇ Sample tickets CSV", sample_tickets.to_csv(index=False).encode("utf-8"), "sample_tickets.csv", "text/csv")
    c2.download_button("⬇ Sample KB CSV", sample_kb.to_csv(index=False).encode("utf-8"), "kb_articles.csv", "text/csv")
    c3.download_button("⬇ Sample query logs CSV", sample_logs.to_csv(index=False).encode("utf-8"), "query_logs.csv", "text/csv")

st.header("2. Upload your data")
c1, c2, c3 = st.columns(3)
tickets_file = c1.file_uploader("Resolved support tickets", type=["csv"], key="tickets")
kb_file = c2.file_uploader("Existing KB articles", type=["csv"], key="kb")
logs_file = c3.file_uploader("Internal KB query logs", type=["csv"], key="logs")

use_demo = st.button("Try the agent with sample data", type="primary")

def read_upload(upload, sample_path):
    if upload is not None:
        return pd.read_csv(upload).fillna("")
    return load_sample_csv(Path(sample_path).name)

if use_demo or (tickets_file and kb_file and logs_file):
    try:
        tickets = read_upload(tickets_file, "data/sample_tickets.csv")
        kb = read_upload(kb_file, "data/kb_articles.csv")
        logs = read_upload(logs_file, "data/query_logs.csv")

        valid_kb, kb_message = validate_kb(kb)
        if not valid_kb:
            st.error(kb_message)
            st.stop()

        problems = prepare_problem_queries(tickets, logs, high_handle_time)
        if len(problems) < 2:
            st.warning("Only one or zero problem questions were found. Add more unhelpful tickets or zero-result query logs.")
            st.dataframe(problems, use_container_width=True)
            st.stop()

        st.header("3. Analysis results")
        with st.spinner("Grouping similar questions and checking documentation..."):
            clustered = cluster_questions(problems, n_clusters, use_transformer)
            gaps = check_knowledge_gaps(clustered, kb, use_transformer)

        total = len(problems)
        missing = int((gaps["gap_status"] == "Missing").sum())
        partial = int((gaps["gap_status"] == "Possibly incomplete").sum())
        covered = int((gaps["gap_status"] == "Likely covered").sum())

        a, b, c, d = st.columns(4)
        a.metric("Problem questions", total)
        b.metric("Missing topics", missing)
        c.metric("Possibly incomplete", partial)
        d.metric("Likely covered", covered)

        st.subheader("Question clusters and knowledge gaps")
        show_cols = ["cluster", "cluster_topic", "frequency", "gap_status", "best_article", "similarity"]
        st.dataframe(gaps[show_cols].sort_values("frequency", ascending=False), use_container_width=True)

        st.subheader("Cluster frequency")
        chart = gaps.set_index("cluster_topic")["frequency"]
        st.bar_chart(chart)

        st.subheader("4. Draft documentation")
        options = gaps["cluster_topic"].tolist()
        selected_topic = st.selectbox("Choose a topic to draft", options)
        chosen = gaps[gaps["cluster_topic"] == selected_topic].iloc[0]
        article = make_article(chosen, clustered, kb)
        faq = make_faq(chosen, clustered)
        st.markdown(article)
        st.markdown("**Suggested FAQ pairs**")
        st.dataframe(pd.DataFrame(faq), use_container_width=True)

        st.download_button("⬇ Download this Markdown article", article.encode("utf-8"),
                           "draft_knowledge_article.md", "text/markdown")
        st.download_button("⬇ Download FAQ CSV", pd.DataFrame(faq).to_csv(index=False).encode("utf-8"),
                           "suggested_faq.csv", "text/csv")

        st.subheader("5. Export the full gap report")
        report_csv = make_gap_report(gaps)
        report_md = make_markdown_report(gaps, total)
        st.download_button("⬇ Download gap report CSV", report_csv, "knowledge_gap_report.csv", "text/csv")
        st.download_button("⬇ Download gap report Markdown", report_md.encode("utf-8"),
                           "knowledge_gap_report.md", "text/markdown")

        with st.expander("See the questions used in the analysis"):
            st.dataframe(clustered, use_container_width=True)

        st.info("Review every generated article before publishing. Similarity scores are indicators, not proof that an article is correct or complete.")
    except Exception as e:
        st.error(f"Something went wrong: {e}")
        st.markdown("Check that your CSV files have headers and contain the required information. You can also try the sample files.")
else:
    st.info("Upload all three CSV files, or tap **Try the agent with sample data** to see a complete demonstration.")
    st.markdown("**Tip:** The sample data is fictional and designed to show missing, incomplete, and already documented topics.")
