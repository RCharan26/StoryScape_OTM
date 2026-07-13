import os
import argparse
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

def clean_text_line(line):
    """Cleans a single line of text by removing non-alphabetic chars and lowercasing."""
    # Convert to lowercase
    line = line.lower().strip()
    # Replace common hyphens and punctuation with spaces
    for char in '-—_/\n\r':
        line = line.replace(char, ' ')
    # Keep only letters, spaces, and basic punctuation to split on
    words = line.split()
    cleaned_words = [w.strip('.,!?;:"()[]{}*\'`“”‘’') for w in words]
    return " ".join([w for w in cleaned_words if w])

def build_sequences(lines, tokenizer, max_sequence_len, max_sequences=15000):
    """
    Converts list of text lines into sequence inputs (X) and next-word targets (y).
    Uses prefix-based inputs to train the model.
    """
    input_sequences = []
    
    # Tokenize each line into integer sequences
    for line in lines:
        token_list = tokenizer.texts_to_sequences([line])[0]
        # Generate N-gram sequences from the line
        for i in range(1, len(token_list)):
            n_gram_seq = token_list[:i+1]
            input_sequences.append(n_gram_seq)
            if len(input_sequences) >= max_sequences:
                break
        if len(input_sequences) >= max_sequences:
            break
            
    if not input_sequences:
        raise ValueError("No sequences could be generated from the input lines. Please check the dataset.")
        
    # Pad sequences to max_sequence_len
    padded_sequences = pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre')
    
    # Split into inputs (X) and target label (y)
    X = padded_sequences[:, :-1]
    y = padded_sequences[:, -1]
    
    return X, y

def main():
    parser = argparse.ArgumentParser(description="Train a Simple RNN Story Generator Model")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--quick", action="store_true", help="Quick mode for rapid testing/sanity checks")
    parser.add_argument("--max-lines", type=int, default=3000, help="Maximum lines of text to load")
    parser.add_argument("--vocab-size", type=int, default=4000, help="Maximum vocabulary size")
    args = parser.parse_args()

    print("==========================================================")
    print("📖 Starting Simple RNN Story Generator Training Pipeline 📖")
    print("==========================================================")
    
    dataset_path = "cleaned_merged_fairy_tales_without_eos.txt"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at '{dataset_path}'")
        return

    # 1. Configuration adjustments for Quick Mode vs Full Mode
    epochs = args.epochs
    batch_size = args.batch_size
    max_lines = args.max_lines
    vocab_size = args.vocab_size
    max_sequences = 12000
    
    if args.quick:
        print("\n⚡ [Quick Mode Enabled] Downgrading settings for a fast training pass...")
        epochs = 2
        max_lines = 300
        vocab_size = 800
        max_sequences = 1500
        batch_size = 32

    # 2. Loading and Preprocessing dataset
    print(f"\n[Step 1] Loading fairy tales dataset (reading up to {max_lines} lines)...")
    cleaned_lines = []
    line_count = 0
    
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            cleaned = clean_text_line(line)
            if cleaned:
                cleaned_lines.append(cleaned)
                line_count += 1
                if line_count >= max_lines:
                    break
                    
    print(f"-> Successfully loaded and cleaned {len(cleaned_lines)} lines.")
    
    # 3. Tokenization
    print(f"\n[Step 2] Tokenizing text (Vocabulary Size Limit: {vocab_size})...")
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<oov>")
    tokenizer.fit_on_texts(cleaned_lines)
    
    # The actual vocabulary size is min(vocab_size, len(word_index) + 1)
    actual_vocab_size = min(vocab_size, len(tokenizer.word_index) + 1)
    print(f"-> Vocabulary contains {len(tokenizer.word_index)} unique tokens. Limit set to {actual_vocab_size}.")

    # 4. Sequence building
    # Standard fairy tale sentence prefix sequence length (e.g. 10 words context)
    max_seq_len = 11  # 10 words input + 1 target
    print(f"\n[Step 3] Building input sequences (Context size: {max_seq_len - 1} words)...")
    X, y = build_sequences(cleaned_lines, tokenizer, max_seq_len, max_sequences)
    print(f"-> Total sequence samples generated: {len(X)}")
    print(f"-> Input shape X: {X.shape}, Targets shape y: {y.shape}")

    # 5. Designing the RNN Model (One-to-Many architecture demonstration)
    # Simple RNN is used as requested.
    print("\n[Step 4] Compiling Simple RNN Model...")
    model = Sequential([
        Embedding(input_dim=actual_vocab_size, output_dim=64, input_length=max_seq_len - 1),
        SimpleRNN(128, return_sequences=False),
        Dense(actual_vocab_size, activation="softmax")
    ])
    
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    model.summary()

    # 6. Training
    print(f"\n[Step 5] Training model for {epochs} epochs (Batch size: {batch_size})...")
    
    # Set validation split to monitor metrics
    val_split = 0.1
    
    # Save the best model during training
    checkpoint = ModelCheckpoint(
        "story_generator_rnn.keras",
        monitor="loss",
        save_best_only=True,
        verbose=1
    )
    
    history = model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=val_split,
        callbacks=[checkpoint],
        verbose=1
    )

    # 7. Saving tokenizer and history
    print("\n[Step 6] Saving tokenizer and training logs...")
    
    # Save Tokenizer
    with open("tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)
    print("-> Tokenizer saved to 'tokenizer.pkl'.")
        
    # Save training history formatted for Streamlit charting
    history_dict = {
        'epoch': list(range(1, len(history.history['loss']) + 1)),
        'loss': history.history['loss'],
        'accuracy': history.history['accuracy'],
        'val_loss': history.history.get('val_loss', []),
        'val_accuracy': history.history.get('val_accuracy', []),
        'is_mock': False
    }
    with open("history.pkl", "wb") as f:
        pickle.dump(history_dict, f)
    print("-> History logs saved to 'history.pkl'.")
        
    print("\n🎉 Training Pipeline Completed successfully! Model is ready for story generation.")

if __name__ == "__main__":
    main()
