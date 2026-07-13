import sys
import os
import pickle
import numpy as np

# Mocking tensorflow imports and testing sequence structures
try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
    print("SUCCESS: TensorFlow and Keras imports are working fine!")
except ImportError as e:
    print(f"WARNING: TensorFlow import failed: {e}. Check if dependencies are installed in your active environment.")

# Test cleaning logic
def clean_text_line(line):
    line = line.lower().strip()
    for char in '-—_/\n\r':
        line = line.replace(char, ' ')
    words = line.split()
    cleaned_words = [w.strip('.,!?;:"()[]{}*\'`“”‘’') for w in words]
    return " ".join([w for w in cleaned_words if w])

# Test sequence building logic
def test_pipeline():
    test_lines = [
        "A brave little rabbit hopped into the green meadow.",
        "Once upon a time, there was a beautiful sapphire lake.",
        "The happy prince stood on a tall column overlooking the town."
    ]
    
    cleaned = [clean_text_line(line) for line in test_lines]
    print("\nCleaned test lines:")
    for c in cleaned:
        print(f" - {c}")
        
    # Fit tokenizer
    tokenizer = Tokenizer(oov_token="<oov>")
    tokenizer.fit_on_texts(cleaned)
    vocab_size = len(tokenizer.word_index) + 1
    print(f"\nTokenizer word index size: {vocab_size}")
    
    # Generate N-gram sequences
    input_sequences = []
    max_seq_len = 5
    for line in cleaned:
        token_list = tokenizer.texts_to_sequences([line])[0]
        for i in range(1, len(token_list)):
            n_gram_seq = token_list[:i+1]
            input_sequences.append(n_gram_seq)
            
    padded = pad_sequences(input_sequences, maxlen=max_seq_len, padding='pre')
    X = padded[:, :-1]
    y = padded[:, -1]
    
    print(f"Generated {len(X)} sequence tokens.")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    
    # Test compiling model
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=8, input_length=max_seq_len - 1),
        SimpleRNN(16, return_sequences=False),
        Dense(vocab_size, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    print("SUCCESS: Keras SimpleRNN model compiled successfully!")
    
if __name__ == "__main__":
    test_pipeline()
