import streamlit as st
from agent_loop import run_agent

st.set_page_config(page_title="AI React Agent", layout="wide")
st.title("🤖 AI Shopping Assistant")
st.markdown("Ask questions about product prices and discounts!")

# Input from UI
user_question = st.text_input(
    "Enter your question:",
    value="What is the price of a laptop after applying the gold discount tier?",
    placeholder="e.g., What is the price of a laptop after applying the gold discount tier?"
)

# Run agent button
if st.button("Get Answer", type="primary"):
    if user_question.strip():
        with st.spinner("Running agent..."):
            try:
                result = run_agent(user_question)
                st.success("Done!")
                st.markdown("### Agent Response")
                st.write(result)
            except Exception as e:
                st.error(f"Error: {str(e)}")
    else:
        st.warning("Please enter a question.")
