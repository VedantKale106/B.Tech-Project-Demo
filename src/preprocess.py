import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import pickle
import re
import math
from collections import Counter

class DataPreprocessor:
    def __init__(self):
        self.vocab = {}
        self.word2idx = {}
        self.idx2word = {}
        self.max_doc_len = 512
        self.max_summary_len = 128
        self.max_question_len = 64
        self.max_answer_len = 128

    def clean_text(self, text):
        """Clean and normalize text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        # Convert to lowercase
        text = text.lower()
        # Remove special characters but keep legal punctuation
        text = re.sub(r'[^a-zA-Z0-9\s\.,;:!?()-]', '', text)
        return text

    def build_vocab(self, texts, min_freq=2):
        """Build vocabulary from texts"""
        word_counts = Counter()
        for text in texts:
            words = text.split()
            word_counts.update(words)

        # Add special tokens
        vocab = ['<PAD>', '<UNK>', '<START>', '<END>']

        # Add words above minimum frequency
        for word, count in word_counts.items():
            if count >= min_freq:
                vocab.append(word)

        self.vocab = vocab
        self.word2idx = {word: idx for idx, word in enumerate(vocab)}
        self.idx2word = {idx: word for idx, word in enumerate(vocab)}

        return len(vocab)

    def text_to_sequence(self, text, max_len):
        """Convert text to sequence of indices"""
        words = text.split()[:max_len-2]  # Leave space for START and END tokens
        sequence = [self.word2idx['<START>']]

        for word in words:
            if word in self.word2idx:
                sequence.append(self.word2idx[word])
            else:
                sequence.append(self.word2idx['<UNK>'])

        sequence.append(self.word2idx['<END>'])

        # Pad sequence
        while len(sequence) < max_len:
            sequence.append(self.word2idx['<PAD>'])

        return sequence[:max_len]

    def process_dataset(self, data_path):
        """Process the legal documents dataset"""
        print("Loading dataset...")
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        print(f"Processing {len(data)} documents...")

        # Extract all texts for vocabulary building
        all_texts = []
        documents, summaries, questions, answers = [], [], [], []

        for item in data:
            doc_text = self.clean_text(item['document_text'])
            summary = self.clean_text(item['summary'])

            documents.append(doc_text)
            summaries.append(summary)
            all_texts.extend([doc_text, summary])

            # Process Q&A pairs
            for q, a in zip(item['questions'], item['answers']):
                question = self.clean_text(q)
                answer = self.clean_text(a)
                questions.append(question)
                answers.append(answer)
                all_texts.extend([question, answer])

        print("Building vocabulary...")
        vocab_size = self.build_vocab(all_texts)
        print(f"Vocabulary size: {vocab_size}")

        # Convert texts to sequences
        print("Converting texts to sequences...")
        doc_sequences = [self.text_to_sequence(doc, self.max_doc_len) for doc in documents]
        summary_sequences = [self.text_to_sequence(summ, self.max_summary_len) for summ in summaries]
        question_sequences = [self.text_to_sequence(q, self.max_question_len) for q in questions]
        answer_sequences = [self.text_to_sequence(a, self.max_answer_len) for a in answers]

        # Fix: repeat contexts correctly
        repeat_times = math.ceil(len(questions) / len(documents))
        contexts = (doc_sequences * repeat_times)[:len(questions)]

        # Prepare datasets
        summarization_data = {
            'documents': doc_sequences,
            'summaries': summary_sequences
        }

        qa_data = {
            'questions': question_sequences,
            'answers': answer_sequences,
            'contexts': contexts
        }

        return summarization_data, qa_data, vocab_size

    def save_preprocessor(self, path):
        """Save preprocessor state"""
        state = {
            'vocab': self.vocab,
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'max_doc_len': self.max_doc_len,
            'max_summary_len': self.max_summary_len,
            'max_question_len': self.max_question_len,
            'max_answer_len': self.max_answer_len
        }

        with open(path, 'wb') as f:
            pickle.dump(state, f)

    def load_preprocessor(self, path):
        """Load preprocessor state"""
        with open(path, 'rb') as f:
            state = pickle.load(f)

        self.vocab = state['vocab']
        self.word2idx = state['word2idx']
        self.idx2word = state['idx2word']
        self.max_doc_len = state['max_doc_len']
        self.max_summary_len = state['max_summary_len']
        self.max_question_len = state['max_question_len']
        self.max_answer_len = state['max_answer_len']

if __name__ == "__main__":
    # Process the dataset
    preprocessor = DataPreprocessor()

    summarization_data, qa_data, vocab_size = preprocessor.process_dataset(
        'data/raw/legal_documents.json'
    )

    # Split data for training
    print("Splitting data...")

    # Summarization train/val/test split
    sum_docs = np.array(summarization_data['documents'])
    sum_targets = np.array(summarization_data['summaries'])

    sum_X_train, sum_X_temp, sum_y_train, sum_y_temp = train_test_split(
        sum_docs, sum_targets, test_size=0.3, random_state=42
    )
    sum_X_val, sum_X_test, sum_y_val, sum_y_test = train_test_split(
        sum_X_temp, sum_y_temp, test_size=0.5, random_state=42
    )

    # Q&A train/val/test split
    qa_contexts = np.array(qa_data['contexts'])
    qa_questions = np.array(qa_data['questions'])
    qa_answers = np.array(qa_data['answers'])

    qa_X_train, qa_X_temp, qa_q_train, qa_q_temp, qa_y_train, qa_y_temp = train_test_split(
        qa_contexts, qa_questions, qa_answers, test_size=0.3, random_state=42
    )
    qa_X_val, qa_X_test, qa_q_val, qa_q_test, qa_y_val, qa_y_test = train_test_split(
        qa_X_temp, qa_q_temp, qa_y_temp, test_size=0.5, random_state=42
    )

    # Save processed data
    processed_data = {
        'summarization': {
            'train': {'docs': sum_X_train.tolist(), 'summaries': sum_y_train.tolist()},
            'val': {'docs': sum_X_val.tolist(), 'summaries': sum_y_val.tolist()},
            'test': {'docs': sum_X_test.tolist(), 'summaries': sum_y_test.tolist()}
        },
        'qa': {
            'train': {'contexts': qa_X_train.tolist(), 'questions': qa_q_train.tolist(), 'answers': qa_y_train.tolist()},
            'val': {'contexts': qa_X_val.tolist(), 'questions': qa_q_val.tolist(), 'answers': qa_y_val.tolist()},
            'test': {'contexts': qa_X_test.tolist(), 'questions': qa_q_test.tolist(), 'answers': qa_y_test.tolist()}
        },
        'vocab_size': vocab_size
    }

    with open('data/processed/processed_data.json', 'w') as f:
        json.dump(processed_data, f)

    # Save preprocessor
    preprocessor.save_preprocessor('data/processed/preprocessor.pkl')

    print("Data preprocessing completed!")
    print(f"Summarization - Train: {len(sum_X_train)}, Val: {len(sum_X_val)}, Test: {len(sum_X_test)}")
    print(f"Q&A - Train: {len(qa_X_train)}, Val: {len(qa_X_val)}, Test: {len(qa_X_test)}")
