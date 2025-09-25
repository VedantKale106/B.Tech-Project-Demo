import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from collections import Counter
import numpy as np

# ====================== Attention ======================
class AttentionMechanism(nn.Module):
    """Attention mechanism for sequence-to-sequence models"""

    def __init__(self, hidden_size):
        super(AttentionMechanism, self).__init__()
        self.hidden_size = hidden_size
        self.attention = nn.Linear(hidden_size * 2, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs):
        batch_size = encoder_outputs.size(0)
        seq_len = encoder_outputs.size(1)

        # Repeat decoder hidden state for each encoder output
        decoder_hidden = decoder_hidden.unsqueeze(1).repeat(1, seq_len, 1)

        # Concatenate decoder hidden with encoder outputs
        energy = torch.cat((decoder_hidden, encoder_outputs), dim=2)

        # Compute attention scores
        attention_scores = self.v(torch.tanh(self.attention(energy)))
        attention_weights = F.softmax(attention_scores.squeeze(2), dim=1)

        # Compute context vector
        context_vector = torch.sum(attention_weights.unsqueeze(2) * encoder_outputs, dim=1)

        return context_vector, attention_weights

# ====================== Encoder ======================
class BiLSTMEncoder(nn.Module):
    """BiLSTM Encoder for document/question encoding"""

    def __init__(self, vocab_size, embedding_dim, hidden_size, num_layers=2, dropout=0.3):
        super(BiLSTMEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.bilstm = nn.LSTM(
            embedding_dim, hidden_size, num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        outputs, (hidden, cell) = self.bilstm(embedded)

        # Combine bidirectional outputs
        outputs = outputs[:, :, :self.hidden_size] + outputs[:, :, self.hidden_size:]

        # Merge forward/backward hidden states
        hidden = hidden.view(self.num_layers, 2, x.size(0), self.hidden_size).sum(dim=1)
        cell = cell.view(self.num_layers, 2, x.size(0), self.hidden_size).sum(dim=1)

        return outputs, hidden, cell

# ====================== Decoder ======================
class LSTMDecoder(nn.Module):
    """LSTM Decoder with attention"""

    def __init__(self, vocab_size, embedding_dim, hidden_size, num_layers=2, dropout=0.3):
        super(LSTMDecoder, self).__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.attention = AttentionMechanism(hidden_size)
        self.lstm = nn.LSTM(
            embedding_dim + hidden_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout
        )
        self.out = nn.Linear(hidden_size * 2, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, cell, encoder_outputs):
        embedded = self.dropout(self.embedding(input_token))

        # Attention
        context, attention_weights = self.attention(hidden[-1], encoder_outputs)
        context = context.unsqueeze(1)

        # LSTM step
        lstm_input = torch.cat((embedded, context), dim=2)
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))

        # Predict next token
        prediction_input = torch.cat((output, context), dim=2)
        prediction = self.out(prediction_input)

        return prediction, hidden, cell, attention_weights

# ====================== Summarization Model ======================
class SummarizationModel(nn.Module):
    """Summarization model: BiLSTM encoder + LSTM decoder"""

    def __init__(self, vocab_size, embedding_dim=256, hidden_size=512, num_layers=2, dropout=0.3):
        super(SummarizationModel, self).__init__()
        self.encoder = BiLSTMEncoder(vocab_size, embedding_dim, hidden_size, num_layers, dropout)
        self.decoder = LSTMDecoder(vocab_size, embedding_dim, hidden_size, num_layers, dropout)

    def forward(self, document, summary=None, max_length=128):
        batch_size = document.size(0)
        encoder_outputs, hidden, cell = self.encoder(document)

        decoder_hidden, decoder_cell = hidden, cell

        if summary is not None:  # Training
            outputs = []
            for i in range(summary.size(1) - 1):
                input_token = summary[:, i].unsqueeze(1)
                output, decoder_hidden, decoder_cell, _ = self.decoder(
                    input_token, decoder_hidden, decoder_cell, encoder_outputs
                )
                outputs.append(output)
            return torch.cat(outputs, dim=1)
        else:  # Inference
            outputs = []
            input_token = torch.ones(batch_size, 1, dtype=torch.long, device=document.device) * 2  # <START>

            for _ in range(max_length):
                output, decoder_hidden, decoder_cell, _ = self.decoder(
                    input_token, decoder_hidden, decoder_cell, encoder_outputs
                )
                predicted = output.argmax(dim=-1)
                outputs.append(predicted)
                input_token = predicted
                if (predicted == 3).all():  # <END>
                    break
            return torch.cat(outputs, dim=1)

# ====================== Q&A Model ======================
class QAModel(nn.Module):
    """Q&A model: BiLSTM encoders for context/question + LSTM decoder"""

    def __init__(self, vocab_size, embedding_dim=256, hidden_size=512, num_layers=2, dropout=0.3):
        super(QAModel, self).__init__()
        self.context_encoder = BiLSTMEncoder(vocab_size, embedding_dim, hidden_size, num_layers, dropout)
        self.question_encoder = BiLSTMEncoder(vocab_size, embedding_dim, hidden_size, num_layers, dropout)
        self.decoder = LSTMDecoder(vocab_size, embedding_dim, hidden_size, num_layers, dropout)
        self.fusion = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, context, question, answer=None, max_length=128):
        batch_size = context.size(0)

        # Encode context and question
        context_outputs, context_hidden, context_cell = self.context_encoder(context)
        question_outputs, question_hidden, question_cell = self.question_encoder(question)

        # --- FIX: Combine encoder outputs along the sequence dimension (dim=1) ---
        # This allows the decoder to attend to both context and question.
        encoder_outputs = torch.cat((context_outputs, question_outputs), dim=1)
        
        # Fuse hidden/cell for decoder initialization using last hidden states (This part is correct)
        context_h = context_hidden[-1]
        question_h = question_hidden[-1]
        fused_hidden = torch.tanh(self.fusion(torch.cat([context_h, question_h], dim=1)))
        decoder_hidden = fused_hidden.unsqueeze(0).repeat(self.decoder.lstm.num_layers, 1, 1)

        context_c = context_cell[-1]
        question_c = question_cell[-1]
        fused_cell = torch.tanh(self.fusion(torch.cat([context_c, question_c], dim=1)))
        decoder_cell = fused_cell.unsqueeze(0).repeat(self.decoder.lstm.num_layers, 1, 1)

        if answer is not None:  # Training
            outputs = []
            for i in range(answer.size(1) - 1):
                input_token = answer[:, i].unsqueeze(1)
                # --- FIX: Pass the combined encoder_outputs to the decoder ---
                output, decoder_hidden, decoder_cell, _ = self.decoder(
                    input_token, decoder_hidden, decoder_cell, encoder_outputs
                )
                outputs.append(output)
            return torch.cat(outputs, dim=1)
        else:  # Inference
            outputs = []
            input_token = torch.ones(batch_size, 1, dtype=torch.long, device=context.device) * 2  # <START>

            for _ in range(max_length):
                # --- FIX: Pass the combined encoder_outputs to the decoder ---
                output, decoder_hidden, decoder_cell, _ = self.decoder(
                    input_token, decoder_hidden, decoder_cell, encoder_outputs
                )
                predicted = output.argmax(dim=-1)
                outputs.append(predicted)
                input_token = predicted
                if (predicted == 3).all():  # <END>
                    break
            return torch.cat(outputs, dim=1)

# ====================== BM25 Retriever ======================
class BM25Retriever:
    """BM25 retriever for document ranking"""

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.documents = []
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []
        self.avgdl = 0

    def fit(self, documents):
        self.documents = documents
        self.doc_len = [len(doc.split()) for doc in documents]
        self.avgdl = sum(self.doc_len) / len(self.doc_len)

        df = Counter()
        for doc in documents:
            for word in set(doc.split()):
                df[word] += 1

        N = len(documents)
        self.idf = {word: math.log((N - freq + 0.5) / (freq + 0.5)) for word, freq in df.items()}
        self.doc_freqs = [Counter(doc.split()) for doc in documents]

    def get_scores(self, query):
        query_words = query.split()
        scores = []
        for i, doc_freq in enumerate(self.doc_freqs):
            score = 0
            doc_len = self.doc_len[i]
            for word in query_words:
                if word in doc_freq:
                    tf = doc_freq[word]
                    idf = self.idf.get(word, 0)
                    numerator = tf * (self.k1 + 1)
                    denominator = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl))
                    score += idf * (numerator / denominator)
            scores.append(score)
        return np.array(scores)

    def retrieve(self, query, top_k=5):
        scores = self.get_scores(query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [{"document": self.documents[idx], "score": scores[idx], "index": idx} for idx in top_indices]