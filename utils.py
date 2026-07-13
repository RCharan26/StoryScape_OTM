import os
import pickle
import numpy as np
import streamlit as st

# -------------------------------------------------------------
# Color Palette Constants (Light Blueish theme)
# -------------------------------------------------------------
LIGHT_THEME = {
    "bg_gradient": "linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%)",  # Sky-50 to Sky-100
    "text_color": "#0369a1",  # Sky-700
    "body_text": "#1e293b",  # Slate-800
    "card_bg": "rgba(255, 255, 255, 0.8)",
    "card_border": "rgba(186, 230, 253, 0.6)",  # Sky-200
    "shadow_color": "rgba(14, 165, 233, 0.08)",  # Sky-500
    "header_color": "linear-gradient(90deg, #0284c7 0%, #38bdf8 100%)",  # Sky-600 to Sky-400
    "accent_color": "#0284c7",
    "accent_hover": "#0369a1",
    "success_color": "#0d9488",  # Teal-600
    "muted_text": "#64748b"  # Slate-500
}

DARK_THEME = {
    "bg_gradient": "linear-gradient(135deg, #0c1e2f 0%, #07111a 100%)",  # Midnight Blue
    "text_color": "#38bdf8",  # Sky-400
    "body_text": "#cbd5e1",  # Slate-300
    "card_bg": "rgba(15, 32, 53, 0.7)",
    "card_border": "rgba(56, 189, 248, 0.15)",
    "shadow_color": "rgba(0, 0, 0, 0.5)",
    "header_color": "linear-gradient(90deg, #38bdf8 0%, #0284c7 100%)",
    "accent_color": "#38bdf8",
    "accent_hover": "#7dd3fc",
    "success_color": "#2dd4bf",
    "muted_text": "#94a3b8"
}

# -------------------------------------------------------------
# Caching Model and Tokenizer for Streamlit
# -------------------------------------------------------------
@st.cache_resource
def load_rnn_model():
    """Loads the trained Keras model if it exists."""
    model_path = 'story_generator_rnn.keras'
    if os.path.exists(model_path):
        try:
            import tensorflow as tf
            # Using custom objects if any, none needed here
            return tf.keras.models.load_model(model_path)
        except Exception as e:
            st.error(f"Error loading RNN model: {e}")
            return None
    return None

@st.cache_resource
def load_tokenizer():
    """Loads the pickled tokenizer if it exists."""
    tokenizer_path = 'tokenizer.pkl'
    if os.path.exists(tokenizer_path):
        try:
            with open(tokenizer_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            st.error(f"Error loading tokenizer: {e}")
            return None
    return None

@st.cache_resource
def load_training_history():
    """Loads the training history log if it exists, otherwise returns mock history."""
    history_path = 'history.pkl'
    if os.path.exists(history_path):
        try:
            with open(history_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            pass
    
    # Return mock training history for demonstration
    epochs = list(range(1, 21))
    loss = [6.2 - (0.21 * e) - (0.05 * np.sin(e * 1.5)) for e in epochs]
    accuracy = [0.08 + (0.028 * e) + (0.008 * np.sin(e * 1.2)) for e in epochs]
    val_loss = [l + 0.15 + 0.05 * np.cos(e) for e, l in zip(epochs, loss)]
    val_accuracy = [a - 0.03 + 0.01 * np.cos(e) for e, a in zip(epochs, accuracy)]
    
    return {
        'epoch': epochs,
        'loss': loss,
        'accuracy': accuracy,
        'val_loss': val_loss,
        'val_accuracy': val_accuracy,
        'is_mock': True
    }

# -------------------------------------------------------------
# Story Generation Engine (Prediction Logic)
# -------------------------------------------------------------
def generate_story_from_model(model, tokenizer, prompt, max_words=50, temperature=1.0, seed_val=42):
    """
    Generates text word-by-word using the Simple RNN model.
    Uses temperature-scaled probabilities for creativity.
    """
    import tensorflow as tf
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    
    # Set random seed if provided
    if seed_val is not None:
        np.random.seed(seed_val)
        tf.random.set_seed(seed_val)
        
    # Get model's expected sequence length (from input shape)
    # The training sequences are usually fixed length, e.g. 10 words
    input_shape = model.input_shape
    # If shape is (None, max_len), extract max_len
    max_len = input_shape[1] if (input_shape and len(input_shape) > 1) else 10
    
    # Clean and split the initial prompt
    generated_text = prompt
    words = prompt.lower().split()
    
    # Get vocabulary word indexing
    # Keras tokenizer has index_word dict and word_index dict
    idx_to_word = tokenizer.index_word
    word_to_idx = tokenizer.word_index
    
    # Track output list of words
    output_words = []
    
    # Get actual vocabulary size limit from the model's embedding layer
    vocab_limit = model.layers[0].input_dim
    oov_idx = word_to_idx.get("<oov>", 1)
    
    for _ in range(max_words):
        # Convert words to integer sequences, safely bounding indices within model's vocabulary size
        sequence = []
        for w in words:
            idx = word_to_idx.get(w, 0)
            if idx < vocab_limit:
                sequence.append(idx)
            else:
                sequence.append(oov_idx)
        # Pad sequence to match training input length
        padded_seq = pad_sequences([sequence], maxlen=max_len, padding='pre')
        
        # Predict logits/probabilities
        preds = model.predict(padded_seq, verbose=0)[0]
        
        # Apply temperature scaling
        # Ensure predictions are stable
        preds = np.log(preds + 1e-10) / max(temperature, 0.01)
        exp_preds = np.exp(preds)
        preds_probs = exp_preds / np.sum(exp_preds)
        
        # Sample next word ID from the distribution
        next_word_idx = np.random.choice(len(preds_probs), p=preds_probs)
        
        # If ID is 0 or out of bounds, skip or sample next highest
        if next_word_idx == 0:
            next_word_idx = np.argmax(preds_probs)
            
        next_word = idx_to_word.get(next_word_idx, "")
        
        if not next_word:
            break
            
        output_words.append(next_word)
        words.append(next_word)
        # Keep sequence within max_len to avoid memory overflow during iterations
        if len(words) > max_len:
            words = words[-max_len:]
            
    return generated_text + " " + " ".join(output_words)

# -------------------------------------------------------------
# Story Simulator / Template Engine (Fallback Demo Mode)
# -------------------------------------------------------------
STORY_TEMPLATES = {
    "rabbit": [
        "In a secret meadow hidden behind a cascade of bluebells lived a brave little rabbit named Barnaby. "
        "Unlike other rabbits, Barnaby had a coat that shimmered with the color of the pale morning sky. "
        "One day, Barnaby found an ancient map showing a path to the Golden Carrot, said to grant everlasting courage. "
        "He traveled through the whispering woods, hopped across the stepping stones of the singing brook, and "
        "escaped the shadow of the velvet-winged owl. Finally, at the peak of the Clover Hill, Barnaby saw it glowing. "
        "He took a single bite, and his heart filled with a bright light, knowing he would always protect his meadow.",
        
        "Barnaby, the brave little rabbit, was known to carry a small blue lantern wherever he wandered. "
        "When winter came and covered the forest in ice, the sun slept and the creatures grew frightened of the long dark. "
        "Barnaby knew what he had to do. He climbed the highest spruce tree, set his blue lantern upon the topmost branch, "
        "and sang a song of spring. The stars took notice and breathed fire down, lighting the lantern so brightly that "
        "the snow began to thaw, bringing warmth back to the hearts of all forest friends."
    ],
    "once upon a time": [
        "Once upon a time, in a kingdom painted in shades of azure and indigo, there was a quiet spinner of silk. "
        "She lived in a tower that touched the soft cotton clouds, weaving beautiful tapestries that told stories of the future. "
        "One night, a lost traveler knocked on her heavy wooden door, carrying a compass that pointed only to dreams. "
        "Together, they stared at the sky, tracing the paths of shooting stars. They realized that every tapestry "
        "she spun was not a prophecy of what would be, but a mirror of the path they would walk together into the light.",
        
        "Once upon a time, deep inside a sapphire lake, there lived a young water sprite who wanted to touch the moon. "
        "Each night, she swam to the surface, reaching out her hands as the silver moonbeams danced across the water. "
        "A wise old turtle watched her struggle and smiled gently. 'The moon is not in the sky, little sprite,' he whispered, "
        "'look around you.' She looked down and saw the entire lake glowing with moonshine, realizing she was already "
        "cradled in the very starlight she had searched for all along."
    ],
    "prince": [
        "High above the bustling city, on a slender marble pillar, stood the magnificent statue of the Happy Prince. "
        "His eyes were two sparkling sapphires, and his heart was made of lead, yet he wept for the sorrows of the poor. "
        "A little swallow, seeking refuge from the cold winds of autumn, landed softly between the Prince's golden feet. "
        "'Take my jewels, little friend,' the Prince pleaded, 'and carry them to the dark corners of the city.' "
        "The swallow flew from house to house, delivering golden leaves and rubies, warming the cold hands of the children. "
        "Though the statue lost its luster, it shone with a heavenly light, proving that love is the greatest gold of all.",
        
        "The Happy Prince looked down at the empty town square and saw a young painter who had run out of blue colors. "
        "Without blue, the painter could not finish his painting of the ocean for the town festival. "
        "The Prince called to his loyal swallow, 'Pluck the sapphire from my right eye and give it to the artist.' "
        "The swallow did as asked. The painter melted the sapphire into the most brilliant blue paint the town had ever seen. "
        "His painting brought joy to thousands, and the Prince smiled, happy to have given his vision to create a masterpiece."
    ],
    "forest": [
        "The enchanted forest of Whispering Pines was a sanctuary of magic, where the trees spoke in low rustles of wind. "
        "A young girl named Lyra wandered into its depths, following a trail of glowing blue mushrooms. "
        "She came to a clearing where the legendary Sky Deer stood, its antlers woven from branches of silver and starlight. "
        "The deer tapped its hoof, and the sky opened up, showering the forest with a gentle, glowing mist. "
        "Every broken leaf healed, and the wild flowers bloomed in deep blues and violets, whispering secrets of the earth.",
        
        "Deep within the heart of the blue forest, the rivers flowed backwards, carrying the stories of the sea. "
        "An old cartographer spent his life trying to map the shifting pathways of the enchanted woods. "
        "He found that the forest only revealed its true trails to those who closed their compass and trusted their heart. "
        "By letting go of his coordinates, he was led to the fountain of dreams, where the waters hummed "
        "a soft melody that cured his tired eyes and filled his mind with eternal wonder."
    ],
    "star": [
        "In the midnight velvet sky, a tiny star named Pip struggled to shine as brightly as the great constellations. "
        "Pip felt small and useless, hidden behind the glowing tail of a passing comet. "
        "One night, Pip looked down at the dark ocean and saw a tiny fishing boat tossed by rough, directionless waves. "
        "The captain had lost his compass and was crying out for guidance. "
        "Pip gathered all his energy and shone with a clear, piercing blue beam right above the harbor. "
        "The captain saw the light, steered his boat safely home, and Pip finally understood that no light is too small.",
        
        "A astronomer spent fifty years watching the sky, searching for the mysterious Blue Star of the East. "
        "His charts were covered in mathematical calculations, yet the star remained hidden from his glass lens. "
        "On the final night of his search, a child walked up to his telescope and asked, 'Why are you looking so far?' "
        "The child pointed to a small reflection in a puddle of rainwater on the terrace floor. "
        "There, shining clearly in the water, was the beautiful star, showing that sometimes beauty is right at our feet."
    ]
}

STORY_SEGMENTS = {
    "subjects": ["A curious cat", "A wandering bard", "A clockwork toy", "A magical dragon", "A lonely lighthouse keeper"],
    "verbs": ["discovered a hidden key", "learned to fly", "sang to the oceans", "danced under the blue sky", "built a staircase of clouds"],
    "locations": ["in the floating city of Celesta", "beneath the crystal waves of the blue sea", "at the edge of the forgotten world", "inside a library of infinite books", "along the pathway of the solar winds"],
    "resolutions": ["and found the true meaning of friendship.", "which brought light back to the entire kingdom.", "and lived happily in a cottage of wildflowers.", "proving that dreams are stronger than stone.", "creating a new constellation in the sky."]
}

def generate_simulated_story(prompt, max_words=50, temperature=1.0, seed_val=42):
    """
    Generates a beautifully structured fairy tale using templates or random segments.
    Applies temperature and seed to vary wording and introduce randomness.
    """
    # Standardize prompt
    prompt_lower = prompt.lower()
    
    # Use seed for consistency if requested
    if seed_val is not None:
        np.random.seed(seed_val)
        
    # Check for keyword matches
    selected_template = None
    for key in STORY_TEMPLATES:
        if key in prompt_lower:
            templates = STORY_TEMPLATES[key]
            # Pick a template based on seed/random
            idx = np.random.randint(len(templates))
            selected_template = templates[idx]
            break
            
    # Fallback to general once upon a time if no match but starts with once
    if not selected_template and prompt_lower.startswith("once"):
        templates = STORY_TEMPLATES["once upon a time"]
        idx = np.random.randint(len(templates))
        selected_template = templates[idx]
        
    if selected_template:
        # Prepend the prompt if it's not already at the start, or adapt it nicely
        words = selected_template.split()
        
        # Introduce "creativity" variations based on temperature
        # E.g., replace some common adjectives with synonyms
        synonyms = {
            "brave": ["courageous", "fearless", "daring", "bold"],
            "beautiful": ["splendid", "stunning", "gorgeous", "wondrous"],
            "secret": ["hidden", "mysterious", "forgotten", "concealed"],
            "bright": ["shining", "radiant", "glowing", "luminous"],
            "enchanted": ["magical", "mystic", "spellbound", "charmed"],
            "little": ["small", "tiny", "miniature", "petite"],
            "sad": ["sorrowful", "mournful", "gloomy", "heavy-hearted"]
        }
        
        # Modify copy of words list
        modified_words = []
        for word in words:
            clean_word = word.strip(".,!?;:\"'")
            lower_clean = clean_word.lower()
            if lower_clean in synonyms and np.random.random() < (temperature * 0.4):
                # Swap with synonym
                syn_list = synonyms[lower_clean]
                replacement = np.random.choice(syn_list)
                # Keep capitalization
                if word[0].isupper():
                    replacement = replacement.capitalize()
                # Restore punctuation
                punc_start = word[:word.find(clean_word)] if word.find(clean_word) > 0 else ""
                punc_end = word[word.find(clean_word) + len(clean_word):]
                modified_words.append(punc_start + replacement + punc_end)
            else:
                modified_words.append(word)
                
        # Limit to max_words
        limited_words = modified_words[:max_words]
        story = " ".join(limited_words)
        # Ensure it ends with punctuation
        if not story[-1] in ".!?":
            story += "..."
        return story
        
    # Fully dynamic compilation if no keywords match
    else:
        # Construct a random but structured story
        subj = np.random.choice(STORY_SEGMENTS["subjects"])
        verb = np.random.choice(STORY_SEGMENTS["verbs"])
        loc = np.random.choice(STORY_SEGMENTS["locations"])
        res = np.random.choice(STORY_SEGMENTS["resolutions"])
        
        # Creative adjectives based on temperature
        adj_pool = ["glorious", "glowing", "mystical", "sky-blue", "whispering", "starlit", "wind-swept"]
        adj1 = np.random.choice(adj_pool)
        
        story = f"{prompt.strip(',.!? ')}—this was the start of an adventure. {subj}, carrying a {adj1} token, {verb} {loc} {res}"
        
        # Append some extra sentences
        extra_sentences = [
            "Every step of the journey was guided by the gentle blue glow of the constellations above.",
            "The wind sang a soft melody, reminding them that the path forward was filled with magic.",
            "In that quiet corner of the universe, anything seemed possible.",
            "The ancient elders of the sky watched in silence, pleased with the unfolding tale.",
            "A shimmering light appeared on the horizon, signaling that the quest was complete."
        ]
        
        np.random.shuffle(extra_sentences)
        story_words = story.split()
        for sent in extra_sentences:
            if len(story_words) >= max_words:
                break
            story_words.extend(sent.split())
            
        story = " ".join(story_words[:max_words])
        if not story[-1] in ".!?":
            story += "."
        return story

# -------------------------------------------------------------
# Static Help Messages & Prompts
# -------------------------------------------------------------
STARTER_PROMPTS = [
    {"title": "🐰 Barnaby the Rabbit", "text": "A brave little rabbit"},
    {"title": "🏰 Oscar Wilde Tribute", "text": "The Happy Prince in the high tower"},
    {"title": "🌲 Forest Secrets", "text": "Deep in the enchanted forest"},
    {"title": "✨ Midnight Constellation", "text": "A shining star in the midnight sky"},
    {"title": "👑 Classic Fairytale", "text": "Once upon a time"}
]

FUNNY_MESSAGES = {
    "short": "Short and sweet, just like a drop of morning dew!",
    "medium": "A balanced tale filled with blue sky dreams.",
    "long": "An epic odyssey that will echo through the halls of Celesta."
}
