
import streamlit as st
import torch
import json
import pickle
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.models import SummarizationModel, QAModel, BM25Retriever
import numpy as np

class LegalAIApp:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.load_models()

    @st.cache_resource
    def load_models(_self):
        """Load trained models and preprocessor"""
        try:
            # Load preprocessor
            with open('../data/processed/preprocessor.pkl', 'rb') as f:
                preprocessor_state = pickle.load(f)

            _self.word2idx = preprocessor_state['word2idx']
            _self.idx2word = preprocessor_state['idx2word']
            _self.vocab_size = len(preprocessor_state['vocab'])
            _self.max_doc_len = preprocessor_state['max_doc_len']
            _self.max_summary_len = preprocessor_state['max_summary_len']
            _self.max_question_len = preprocessor_state['max_question_len']
            _self.max_answer_len = preprocessor_state['max_answer_len']

            # Load models
            _self.summarization_model = SummarizationModel(_self.vocab_size)
            _self.qa_model = QAModel(_self.vocab_size)

            # Load model weights if they exist
            if os.path.exists('../models/summarization_model.pth'):
                _self.summarization_model.load_state_dict(
                    torch.load('../models/summarization_model.pth', map_location=_self.device)
                )

            if os.path.exists('../models/qa_model.pth'):
                _self.qa_model.load_state_dict(
                    torch.load('../models/qa_model.pth', map_location=_self.device)
                )

            _self.summarization_model.to(_self.device)
            _self.qa_model.to(_self.device)
            _self.summarization_model.eval()
            _self.qa_model.eval()

            # Load sample documents for Q&A retrieval
            with open('../data/raw/legal_documents.json', 'r', encoding='utf-8') as f:
                documents = json.load(f)

            doc_texts = [doc['document_text'] for doc in documents]
            _self.bm25_retriever = BM25Retriever()
            _self.bm25_retriever.fit(doc_texts)
            _self.documents = documents

            return True

        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            return False

    def preprocess_text(self, text):
        """Preprocess text for model input"""
        import re

        # Clean text
        text = re.sub(r'\s+', ' ', text.strip().lower())
        text = re.sub(r'[^a-zA-Z0-9\s\.,;:!?()-]', '', text)

        # Convert to sequence
        words = text.split()
        sequence = [self.word2idx.get('<START>', 2)]

        for word in words:
            if word in self.word2idx:
                sequence.append(self.word2idx[word])
            else:
                sequence.append(self.word2idx.get('<UNK>', 1))

        sequence.append(self.word2idx.get('<END>', 3))

        return sequence

    def sequence_to_text(self, sequence):
        """Convert sequence back to text"""
        words = []
        for idx in sequence:
            if idx == 0:  # <PAD>
                continue
            elif idx == 3:  # <END>
                break
            elif idx in self.idx2word:
                word = self.idx2word[idx]
                if word not in ['<PAD>', '<UNK>', '<START>', '<END>']:
                    words.append(word)

        return ' '.join(words)

    def pad_sequence(self, sequence, max_len):
        """Pad sequence to max length"""
        if len(sequence) > max_len:
            return sequence[:max_len]
        else:
            return sequence + [0] * (max_len - len(sequence))

    def summarize_document(self, document_text):
        """Generate summary for document"""
        try:
            # Preprocess
            sequence = self.preprocess_text(document_text)
            padded_sequence = self.pad_sequence(sequence, self.max_doc_len)

            # Convert to tensor
            input_tensor = torch.tensor([padded_sequence], dtype=torch.long).to(self.device)

            # Generate summary
            with torch.no_grad():
                output_sequence = self.summarization_model(input_tensor)
                output_sequence = output_sequence.cpu().numpy()[0]

            # Convert back to text
            summary = self.sequence_to_text(output_sequence)

            return summary if summary else "Unable to generate summary."

        except Exception as e:
            return f"Error generating summary: {str(e)}"

    def answer_question(self, question_text):
        """Answer question using retrieval + generation"""
        try:
            # Retrieve relevant documents
            retrieved_docs = self.bm25_retriever.retrieve(question_text, top_k=1)

            if not retrieved_docs:
                return "No relevant documents found."

            context_text = retrieved_docs[0]['document']

            # Preprocess question and context
            question_seq = self.preprocess_text(question_text)
            context_seq = self.preprocess_text(context_text)

            question_padded = self.pad_sequence(question_seq, self.max_question_len)
            context_padded = self.pad_sequence(context_seq, self.max_doc_len)

            # Convert to tensors
            question_tensor = torch.tensor([question_padded], dtype=torch.long).to(self.device)
            context_tensor = torch.tensor([context_padded], dtype=torch.long).to(self.device)

            # Generate answer
            with torch.no_grad():
                output_sequence = self.qa_model(context_tensor, question_tensor)
                output_sequence = output_sequence.cpu().numpy()[0]

            # Convert back to text
            answer = self.sequence_to_text(output_sequence)

            return answer if answer else "Unable to generate answer."

        except Exception as e:
            return f"Error generating answer: {str(e)}"

def main():
    st.set_page_config(
        page_title="Legal AI Assistant",
        page_icon="⚖️",
        layout="wide"
    )

    st.title("⚖️ Legal AI Assistant")
    st.markdown("*AI-powered Legal Document Summarization and Question Answering System*")

    # Initialize app
    if 'app' not in st.session_state:
        with st.spinner("Loading AI models..."):
            st.session_state.app = LegalAIApp()

    app = st.session_state.app

    # Create tabs
    tab1, tab2, tab3 = st.tabs(["📝 Document Summarization", "❓ Question Answering", "📊 About"])

    with tab1:
        st.header("Document Summarization")
        st.markdown("Enter a legal document to get an AI-generated summary.")

        # Sample documents dropdown
        sample_docs = {
            "Select a sample document": "",
            "Employment Contract Dispute": """SUPREME COURT OF INDIA - Civil Appeal No. 123 of 2023. The appellant, a software company based in Bangalore, filed an appeal against the order of the Karnataka High Court regarding breach of employment contract. The case involves wrongful termination of an employee who was dismissed without following due process. The employee was working as a senior software engineer for 5 years. The company argued that the employee violated confidentiality agreements by sharing sensitive code with competitors. The High Court ruled in favor of the employee, stating that the termination was procedurally incorrect and awarded compensation of Rs. 5 lakhs. The Supreme Court upheld the decision, emphasizing that employers must follow due process even in cases of alleged misconduct.""",
            "School Fee Regulation Case": """DELHI HIGH COURT - Writ Petition No. 456 of 2023. The petitioner, a private school in New Delhi, challenged the Delhi government's fee regulation policy. The school argued that the fee cap imposed by the government violates their fundamental right to trade and business. The government defended the policy stating it protects parents from excessive fee hikes. The court examined similar cases from other states and international practices. The bench comprising Justice A.K. Sharma and Justice B.R. Patel noted that while schools have right to reasonable profit, they cannot exploit parents. The court struck down the blanket fee cap but allowed government to regulate fees above 15% annual increase."""
        }

        selected_doc = st.selectbox("Choose a sample document:", list(sample_docs.keys()))

        if selected_doc != "Select a sample document":
            document_text = st.text_area(
                "Legal Document Text:",
                value=sample_docs[selected_doc],
                height=200,
                help="Edit or paste your own legal document text here."
            )
        else:
            document_text = st.text_area(
                "Legal Document Text:",
                height=200,
                placeholder="Paste your legal document text here..."
            )

        if st.button("Generate Summary", type="primary"):
            if document_text.strip():
                with st.spinner("Generating summary..."):
                    summary = app.summarize_document(document_text)

                st.success("Summary Generated!")
                st.write("**Summary:**")
                st.info(summary)
            else:
                st.error("Please enter a document to summarize.")

    with tab2:
        st.header("Question Answering")
        st.markdown("Ask questions about Indian legal documents and get AI-powered answers.")

        # Sample questions
        sample_questions = {
            "Select a sample question": "",
            "What compensation was awarded to the employee?": "What compensation was awarded to the employee?",
            "Which court originally heard the employment case?": "Which court originally heard the employment case?",
            "What percentage fee increase is allowed without regulation?": "What percentage fee increase is allowed without regulation?",
            "What was the company's allegation against the employee?": "What was the company's allegation against the employee?"
        }

        selected_question = st.selectbox("Choose a sample question:", list(sample_questions.keys()))

        if selected_question != "Select a sample question":
            question_text = st.text_input(
                "Your Question:",
                value=sample_questions[selected_question],
                help="Edit or type your own question here."
            )
        else:
            question_text = st.text_input(
                "Your Question:",
                placeholder="Type your legal question here..."
            )

        if st.button("Get Answer", type="primary"):
            if question_text.strip():
                with st.spinner("Finding answer..."):
                    answer = app.answer_question(question_text)

                st.success("Answer Found!")
                st.write("**Answer:**")
                st.info(answer)
            else:
                st.error("Please enter a question.")

    with tab3:
        st.header("About Legal AI Assistant")

        st.markdown("""
        ### 🎯 Project Overview
        This Legal AI Assistant is built using advanced deep learning techniques to help with:
        - **Document Summarization**: Generate concise summaries of legal documents
        - **Question Answering**: Answer questions about legal cases and documents

        ### 🧠 Technical Architecture
        - **BiLSTM Encoder-Decoder**: For sequence-to-sequence tasks
        - **Attention Mechanism**: To focus on relevant parts of documents
        - **BM25 Retrieval**: For finding relevant documents for Q&A
        - **PyTorch Framework**: For deep learning model implementation

        ### 📊 Model Details
        - **Dataset**: 100 Indian legal documents (demo version)
        - **Vocabulary Size**: Built from legal document corpus
        - **Architecture**: BiLSTM with attention mechanism
        - **Evaluation Metrics**: ROUGE for summarization, F1 for Q&A

        ### 🚀 Features
        ✅ Document summarization with attention mechanism  
        ✅ Question answering with document retrieval  
        ✅ Sample legal documents for testing  
        ✅ Interactive web interface  
        ✅ Real-time AI inference  

        ### 📝 Usage Instructions
        1. **Summarization**: Paste a legal document and click "Generate Summary"
        2. **Q&A**: Ask questions about legal cases and get AI-powered answers
        3. **Samples**: Use provided sample documents and questions for testing

        ---
        *Built with PyTorch, Streamlit, and ❤️*
        """)

        # Model status
        st.subheader("🔧 System Status")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Models Loaded", "✅ Ready")
        with col2:
            st.metric("Dataset Size", "100 docs")
        with col3:
            st.metric("Vocab Size", f"{app.vocab_size:,}")

if __name__ == "__main__":
    main()
