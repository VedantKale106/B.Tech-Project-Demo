
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import numpy as np
from models import SummarizationModel, QAModel
import pickle
from tqdm import tqdm
import os

class LegalDataset(Dataset):
    """Dataset class for legal documents"""

    def __init__(self, data, task='summarization'):
        self.task = task
        if task == 'summarization':
            self.documents = data['docs']
            self.summaries = data['summaries']
        else:  # qa
            self.contexts = data['contexts']
            self.questions = data['questions']
            self.answers = data['answers']

    def __len__(self):
        if self.task == 'summarization':
            return len(self.documents)
        else:
            return len(self.contexts)

    def __getitem__(self, idx):
        if self.task == 'summarization':
            return {
                'document': torch.tensor(self.documents[idx], dtype=torch.long),
                'summary': torch.tensor(self.summaries[idx], dtype=torch.long)
            }
        else:
            return {
                'context': torch.tensor(self.contexts[idx], dtype=torch.long),
                'question': torch.tensor(self.questions[idx], dtype=torch.long),
                'answer': torch.tensor(self.answers[idx], dtype=torch.long)
            }

def train_summarization_model(train_data, val_data, vocab_size, epochs=10, batch_size=16, lr=0.001):
    """Train the summarization model"""
    print("Training Summarization Model...")

    # Create datasets and dataloaders
    train_dataset = LegalDataset(train_data, 'summarization')
    val_dataset = LegalDataset(val_data, 'summarization')

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = SummarizationModel(vocab_size)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0

        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} - Training'):
            documents = batch['document'].to(device)
            summaries = batch['summary'].to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(documents, summaries)

            # Calculate loss
            targets = summaries[:, 1:].contiguous().view(-1)  # Exclude <START> token
            outputs = outputs.view(-1, vocab_size)

            loss = criterion(outputs, targets)

            # Backward pass
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} - Validation'):
                documents = batch['document'].to(device)
                summaries = batch['summary'].to(device)

                outputs = model(documents, summaries)

                targets = summaries[:, 1:].contiguous().view(-1)
                outputs = outputs.view(-1, vocab_size)

                loss = criterion(outputs, targets)
                val_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        print(f'Epoch {epoch+1}/{epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}')
        print(f'  Val Loss: {avg_val_loss:.4f}')

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'models/summarization_model.pth')
            print(f'  New best model saved!')

    return model

def train_qa_model(train_data, val_data, vocab_size, epochs=10, batch_size=16, lr=0.001):
    """Train the Q&A model"""
    print("Training Q&A Model...")

    # Create datasets and dataloaders
    train_dataset = LegalDataset(train_data, 'qa')
    val_dataset = LegalDataset(val_data, 'qa')

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = QAModel(vocab_size)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0

        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} - Training'):
            contexts = batch['context'].to(device)
            questions = batch['question'].to(device)
            answers = batch['answer'].to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(contexts, questions, answers)

            # Calculate loss
            targets = answers[:, 1:].contiguous().view(-1)  # Exclude <START> token
            outputs = outputs.view(-1, vocab_size)

            loss = criterion(outputs, targets)

            # Backward pass
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} - Validation'):
                contexts = batch['context'].to(device)
                questions = batch['question'].to(device)
                answers = batch['answer'].to(device)

                outputs = model(contexts, questions, answers)

                targets = answers[:, 1:].contiguous().view(-1)
                outputs = outputs.view(-1, vocab_size)

                loss = criterion(outputs, targets)
                val_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        print(f'Epoch {epoch+1}/{epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}')
        print(f'  Val Loss: {avg_val_loss:.4f}')

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'models/qa_model.pth')
            print(f'  New best model saved!')

    return model

def main():
    print("Starting model training...")

    # Load processed data
    with open('data/processed/processed_data.json', 'r') as f:
        data = json.load(f)

    vocab_size = data['vocab_size']
    print(f"Vocabulary size: {vocab_size}")

    # Train summarization model
    print("\n" + "="*50)
    sum_model = train_summarization_model(
        data['summarization']['train'],
        data['summarization']['val'],
        vocab_size,
        epochs=5,  # Reduced for demo
        batch_size=8   # Reduced for demo
    )

    # Train Q&A model
    print("\n" + "="*50)
    qa_model = train_qa_model(
        data['qa']['train'],
        data['qa']['val'],
        vocab_size,
        epochs=5,  # Reduced for demo
        batch_size=8   # Reduced for demo
    )

    print("\nTraining completed!")
    print("Models saved:")
    print("  - models/summarization_model.pth")
    print("  - models/qa_model.pth")

if __name__ == "__main__":
    main()
