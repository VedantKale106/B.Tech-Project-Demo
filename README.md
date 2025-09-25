# Legal AI Assistant - Indian Legal Document Summarization & Q&A

A complete AI-powered system for summarizing Indian legal documents and answering questions using BiLSTM encoder-decoder with attention mechanism.

## 🏗️ Project Structure

```
legal_ai_project/
│
├── data/
│   ├── raw/                    # Raw dataset files
│   │   └── legal_documents.json
│   └── processed/              # Processed data and preprocessor
│       ├── processed_data.json
│       └── preprocessor.pkl
│
├── src/                        # Source code
│   ├── preprocess.py          # Data preprocessing
│   ├── models.py              # BiLSTM models with attention
│   └── train.py               # Training script
│
├── models/                     # Trained model weights
│   ├── summarization_model.pth
│   └── qa_model.pth
│
├── app/                        # Streamlit web application
│   └── streamlit_app.py
│
├── requirements.txt            # Python dependencies
└── README.md                  # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd legal_ai_project
pip install -r requirements.txt
```

### 2. Run Data Preprocessing

```bash
cd src
python preprocess.py
```

### 3. Train Models

```bash
python train.py
```

### 4. Launch Web Application

```bash
cd ../app
streamlit run streamlit_app.py
```

## 📊 Dataset

- **Size**: 100 Indian legal documents (demo version)
- **Format**: JSON with document text, summaries, and Q&A pairs
- **Structure**: 
  ```json
  {
    "doc_id": "case_001",
    "document_text": "Legal document content...",
    "summary": "Generated summary...",
    "questions": ["Question 1", "Question 2"],
    "answers": ["Answer 1", "Answer 2"]
  }
  ```

## 🧠 Model Architecture

### Summarization Model
- **Encoder**: BiLSTM for document encoding
- **Decoder**: LSTM with attention mechanism
- **Input**: Legal document text
- **Output**: Extractive summary

### Q&A Model  
- **Retriever**: BM25 algorithm for document retrieval
- **Encoder**: Separate BiLSTM encoders for context and questions
- **Decoder**: LSTM with attention for answer generation
- **Pipeline**: Question → Retrieve Context → Generate Answer

## 🎯 Features

- ✅ Document summarization with attention mechanism
- ✅ Question answering with document retrieval
- ✅ Interactive Streamlit web interface
- ✅ Sample legal documents for testing
- ✅ Real-time AI inference
- ✅ BiLSTM encoder-decoder architecture

## 📝 Usage

### Command Line Training
```bash
# Preprocess data
cd src
python preprocess.py

# Train models
python train.py
```

### Web Application
1. Launch: `streamlit run app/streamlit_app.py`
2. Open browser at `http://localhost:8501`
3. Use the interface to:
   - Summarize legal documents
   - Ask questions about cases
   - Try sample documents and questions

## 🔧 Configuration

### Model Parameters
- **Embedding Dimension**: 256
- **Hidden Size**: 512
- **Number of Layers**: 2
- **Dropout**: 0.3
- **Batch Size**: 8 (demo)
- **Epochs**: 5 (demo)

### Sequence Lengths
- **Document**: 512 tokens
- **Summary**: 128 tokens  
- **Question**: 64 tokens
- **Answer**: 128 tokens

## 📈 Evaluation Metrics

- **Summarization**: ROUGE-1, ROUGE-2, ROUGE-L
- **Question Answering**: F1 Score, Exact Match

## 🛠️ Development

### Adding New Documents
1. Add documents to `data/raw/legal_documents.json`
2. Run preprocessing: `python src/preprocess.py`
3. Retrain models: `python src/train.py`

### Modifying Models
- Edit `src/models.py` for architecture changes
- Adjust hyperparameters in `src/train.py`
- Update preprocessing in `src/preprocess.py`

## 🚨 Notes

- This is a demo version with 100 documents
- For production, use 5,000+ legal documents
- Models are trained for 5 epochs (increase for better performance)
- GPU recommended for training larger datasets

## 📚 Technical Details

- **Framework**: PyTorch
- **Frontend**: Streamlit
- **Retrieval**: BM25 algorithm
- **Architecture**: BiLSTM Encoder-Decoder with Attention
- **Language**: Python 3.7+

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Make changes
4. Submit pull request

---

*Built with PyTorch, Streamlit, and ❤️ for Indian Legal AI*
