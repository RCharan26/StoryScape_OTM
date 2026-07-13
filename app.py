import os
import time
import datetime
import subprocess
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

# Import our utilities
import utils

# Set page configuration
st.set_page_config(
    page_title="StoryScape - Simple RNN Generator",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------------
# Initialize Session State
# -------------------------------------------------------------
if 'history' not in st.session_state:
    st.session_state.history = []
if 'theme' not in st.session_state:
    st.session_state.theme = 'light'  # Default to Light Blueish theme
if 'training_in_progress' not in st.session_state:
    st.session_state.training_in_progress = False
if 'training_logs' not in st.session_state:
    st.session_state.training_logs = ""

# -------------------------------------------------------------
# Custom Styling (Light Blueish Glassmorphic CSS Injector)
# -------------------------------------------------------------
def inject_custom_css():
    """Injects high-end ice-blue/light-blue themed styles."""
    theme = utils.LIGHT_THEME if st.session_state.theme == 'light' else utils.DARK_THEME
    
    st.markdown(f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Space+Grotesk:wght@400;600&family=Playfair+Display:ital,wght@0,600;1,400&display=swap');
        
        /* Base Page Setup */
        .stApp {{
            background: {theme["bg_gradient"]};
            color: {theme["body_text"]};
            font-family: 'Outfit', 'Segoe UI', sans-serif;
        }}
        
        h1, h2, h3 {{
            color: {theme["text_color"]};
            font-weight: 800;
        }}
        
        /* Typography titles */
        .gradient-title {{
            background: {theme["header_color"]};
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-family: 'Outfit', sans-serif;
            font-size: 3.2rem;
            font-weight: 800;
            margin-bottom: 5px;
            letter-spacing: -0.5px;
        }}
        
        .subtitle-desc {{
            font-size: 1.2rem;
            color: {theme["muted_text"]};
            margin-bottom: 30px;
            font-weight: 400;
        }}
        
        /* Glassmorphic Container Cards */
        .glass-card {{
            background: {theme["card_bg"]};
            border-radius: 20px;
            border: 1px solid {theme["card_border"]};
            box-shadow: 0 10px 40px 0 {theme["shadow_color"]};
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            padding: 30px;
            margin-bottom: 25px;
            transition: all 0.4s cubic-bezier(0.165, 0.84, 0.44, 1);
        }}
        
        .glass-card:hover {{
            transform: translateY(-5px);
            border-color: rgba(56, 189, 248, 0.4);
            box-shadow: 0 15px 50px 0 rgba(56, 189, 248, 0.2);
        }}
        
        /* Metric Mini Card */
        .metric-card {{
            background: {theme["card_bg"]};
            border-radius: 14px;
            border: 1px solid {theme["card_border"]};
            padding: 20px;
            text-align: center;
            box-shadow: 0 4px 15px {theme["shadow_color"]};
        }}
        
        .metric-title {{
            font-size: 0.9rem;
            color: {theme["muted_text"]};
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 5px;
        }}
        
        .metric-value {{
            font-size: 1.8rem;
            font-weight: 800;
            color: {theme["text_color"]};
        }}
        
        /* Sidebar Styling */
        [data-testid="stSidebar"] {{
            background: {theme["card_bg"]} !important;
            border-right: 1px solid {theme["card_border"]};
            backdrop-filter: blur(20px);
        }}
        
        /* Story Canvas Style */
        .story-text {{
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 1.4rem;
            line-height: 1.8;
            color: {theme["body_text"]};
            padding: 15px 0px;
            text-shadow: 0 1px 1px rgba(255,255,255,0.4);
        }}
        
        /* Modern Button Styling */
        .stButton>button {{
            background: {theme["header_color"]} !important;
            color: white !important;
            border: none !important;
            border-radius: 12px !important;
            padding: 10px 24px !important;
            font-size: 1rem !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 15px {theme["shadow_color"]} !important;
            transition: all 0.3s ease !important;
            width: 100%;
        }}
        
        .stButton>button:hover {{
            transform: translateY(-2px) !important;
            box-shadow: 0 6px 20px rgba(14, 165, 233, 0.3) !important;
            opacity: 0.95;
        }}
        
        .stButton>button:active {{
            transform: translateY(1px) !important;
        }}
        
        /* Interactive Tabs custom overrides */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 10px;
        }}
        
        .stTabs [data-baseweb="tab"] {{
            background-color: {theme["card_bg"]};
            border: 1px solid {theme["card_border"]};
            border-radius: 8px 8px 0 0;
            padding: 8px 20px;
            font-weight: 600;
            transition: all 0.2s ease;
        }}
        
        .stTabs [data-baseweb="tab"]:hover {{
            color: {theme["text_color"]};
            border-color: rgba(56, 189, 248, 0.5);
        }}
        
        .stTabs [aria-selected="true"] {{
            background: {theme["header_color"]} !important;
            color: white !important;
        }}
        </style>
    """, unsafe_allow_html=True)

# -------------------------------------------------------------
# Matplotlib History Chart Generator
# -------------------------------------------------------------
def plot_training_charts(history_data):
    """Draws publication-quality charts for model loss and accuracy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    is_dark = st.session_state.theme == 'dark'
    
    # Theme configuration
    bg_color = '#0f2035' if is_dark else '#f0f9ff'
    text_color = '#cbd5e1' if is_dark else '#0369a1'
    grid_color = '#38bdf826' if is_dark else '#0ea5e926'
    line_c1 = '#38bdf8'  # Sky Blue
    line_c2 = '#2dd4bf'  # Teal
    
    fig.patch.set_facecolor(bg_color)
    ax1.set_facecolor(bg_color)
    ax2.set_facecolor(bg_color)
    
    # 1. Loss Chart
    ax1.plot(history_data['epoch'], history_data['loss'], color=line_c1, linewidth=2.5, marker='o', label='Training Loss')
    if history_data.get('val_loss'):
        ax1.plot(history_data['epoch'], history_data['val_loss'], color=line_c2, linewidth=2, linestyle='--', marker='x', label='Validation Loss')
    
    ax1.set_title('Cross Entropy Loss Trace', fontsize=12, fontweight='bold', color=text_color)
    ax1.set_xlabel('Epochs', fontsize=10, color=text_color)
    ax1.set_ylabel('Loss Metric', fontsize=10, color=text_color)
    ax1.grid(True, color=grid_color, linestyle=':')
    ax1.legend(facecolor=bg_color, edgecolor=grid_color, labelcolor=text_color)
    ax1.tick_params(colors=text_color)
    
    # 2. Accuracy Chart
    ax2.plot(history_data['epoch'], [acc*100 for acc in history_data['accuracy']], color=line_c1, linewidth=2.5, marker='o', label='Training Accuracy')
    if history_data.get('val_accuracy'):
        ax2.plot(history_data['epoch'], [acc*100 for acc in history_data['val_accuracy']], color=line_c2, linewidth=2, linestyle='--', marker='x', label='Validation Accuracy')
        
    ax2.set_title('Language Accuracy Trend', fontsize=12, fontweight='bold', color=text_color)
    ax2.set_xlabel('Epochs', fontsize=10, color=text_color)
    ax2.set_ylabel('Accuracy (%)', fontsize=10, color=text_color)
    ax2.grid(True, color=grid_color, linestyle=':')
    ax2.legend(facecolor=bg_color, edgecolor=grid_color, labelcolor=text_color)
    ax2.tick_params(colors=text_color)
    
    plt.tight_layout()
    return fig

# -------------------------------------------------------------
# Main Application Flow
# -------------------------------------------------------------
def main():
    inject_custom_css()
    
    # Try loading resources (RNN model & Tokenizer)
    model = utils.load_rnn_model()
    tokenizer = utils.load_tokenizer()
    history = utils.load_training_history()
    
    is_model_trained = (model is not None and tokenizer is not None)
    
    # -------------------------------------------------------------
    # Sidebar Setup
    # -------------------------------------------------------------
    st.sidebar.markdown(f"""
        <div style='text-align: center; padding: 10px 0;'>
            <h1 style='margin:0; font-size: 2.2rem; color: {"#0284c7" if st.session_state.theme == "light" else "#38bdf8"};'>📖 StoryScape</h1>
            <p style='margin:0; font-size: 0.85rem; opacity: 0.7;'>Simple RNN One-to-Many story generator</p>
        </div>
    """, unsafe_allow_html=True)
    st.sidebar.markdown("---")
    
    # Generation settings
    st.sidebar.markdown("### ⚙️ Inference Settings")
    
    story_length = st.sidebar.slider(
        "Story Length (words)",
        min_value=15,
        max_value=150,
        value=60,
        step=5,
        help="Maximum count of words predicted sequentially by the model."
    )
    
    temperature = st.sidebar.slider(
        "Temperature (Creativity)",
        min_value=0.1,
        max_value=1.5,
        value=0.8,
        step=0.05,
        help="Higher values yield more surprise/creativity, lower values yield more repetitive/safe words."
    )
    
    seed_value = st.sidebar.number_input(
        "Reproducibility Seed",
        min_value=0,
        max_value=9999,
        value=42,
        step=1,
        help="Provide a fixed seed value for reproducible story outputs."
    )
    
    st.sidebar.markdown("---")
    
    # Theme configuration
    st.sidebar.markdown("### 🎨 Customization")
    theme_button_label = "🌙 Switch to Midnight Dark" if st.session_state.theme == 'light' else "☀️ Switch to Ice Light"
    if st.sidebar.button(theme_button_label, use_container_width=True):
        st.session_state.theme = 'dark' if st.session_state.theme == 'light' else 'light'
        st.rerun()
        
    st.sidebar.markdown("---")
    
    # Model Status Panel
    st.sidebar.markdown("### 🛡️ RNN Status")
    if is_model_trained:
        st.sidebar.success("✅ Simple RNN: Active Model Loaded")
        st.sidebar.info(f"Vocab coverage: {len(tokenizer.word_index)} words.")
    else:
        st.sidebar.warning("⚠️ Simple RNN: Inactive (Demo Mode)")
        st.sidebar.info("App will generate beautiful stories using the built-in theme template generator. Go to Tab 2 to train the model!")
        
    st.sidebar.markdown("<br><br><p style='text-align: center; font-size: 0.75rem; opacity: 0.5;'>StoryScape NLP Engine v1.0.0</p>", unsafe_allow_html=True)

    # -------------------------------------------------------------
    # Main Window Header
    # -------------------------------------------------------------
    st.markdown('<div class="gradient-title">StoryScape Generator</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle-desc">Experience Deep Learning text generation with a One-to-Many Simple Recurrent Neural Network.</div>', unsafe_allow_html=True)
    
    # Page Navigation Tabs
    tab_generate, tab_model, tab_history = st.tabs([
        "✍️ Story Generator Dashboard", 
        "📊 Model Dashboard & Training", 
        "📜 Saved Stories & Analytics"
    ])
    
    # -------------------------------------------------------------
    # Tab 1: Story Generator Dashboard
    # -------------------------------------------------------------
    with tab_generate:
        col_left, col_right = st.columns([1, 1.4])
        
        with col_left:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("1. Pick a Quick Starter Prompt")
            st.write("Click any category card below to pre-populate the generator's text prompt:")
            
            # Draw quick prompt buttons
            starter_choice = None
            for p in utils.STARTER_PROMPTS:
                if st.button(p["title"], key=f"btn_{p['text']}", use_container_width=True):
                    starter_choice = p["text"]
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("2. Craft Your Custom Prompt")
            
            # Determine prompt text
            default_prompt_text = "Once upon a time"
            if starter_choice:
                default_prompt_text = starter_choice
            
            prompt_input = st.text_input(
                "Enter starting phrase (e.g. 'A brave rabbit'):",
                value=default_prompt_text,
                placeholder="Once upon a time..."
            )
            
            generate_clicked = st.button("✨ Write My Story", key="btn_run_generation")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_right:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("📖 Story Canvas Output")
            
            canvas = st.empty()
            canvas.markdown("*Your generated story will paint itself here in real time...*")
            
            if generate_clicked:
                if not prompt_input.strip():
                    st.error("Please provide a prompt first!")
                else:
                    # Clear canvas and show thinking
                    canvas.markdown("💡 *RNN is preparing the narrative threads...*")
                    time.sleep(0.5)
                    
                    # Generate story text based on model status
                    if is_model_trained:
                        story_text = utils.generate_story_from_model(
                            model, tokenizer, prompt_input, 
                            max_words=story_length, 
                            temperature=temperature,
                            seed_val=seed_value
                        )
                        generation_type = "RNN Model Predictions"
                    else:
                        story_text = utils.generate_simulated_story(
                            prompt_input, 
                            max_words=story_length, 
                            temperature=temperature,
                            seed_val=seed_value
                        )
                        generation_type = "Template Simulation Engine"
                        
                    # Typewriter streaming effect
                    story_words = story_text.split()
                    shown_text = ""
                    for w in story_words:
                        shown_text += w + " "
                        canvas.markdown(f'<div class="story-text">{shown_text}▌</div>', unsafe_allow_html=True)
                        time.sleep(0.04)  # Smooth typewriter simulation
                        
                    # Final clean display without cursor
                    canvas.markdown(f'<div class="story-text">{story_text}</div>', unsafe_allow_html=True)
                    
                    # Store generated story in history
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    history_entry = {
                        'prompt': prompt_input,
                        'story': story_text,
                        'words_count': len(story_words),
                        'temperature': temperature,
                        'type': generation_type,
                        'time': timestamp
                    }
                    st.session_state.history.append(history_entry)
                    
                    # Download section
                    st.markdown("---")
                    st.download_button(
                        label="📥 Save Story to Device",
                        data=f"STORYSCAPE GENERATED STORY\nPrompt: {prompt_input}\nDate: {timestamp}\nMethod: {generation_type}\n\n{story_text}",
                        file_name=f"story_{int(time.time())}.txt",
                        mime="text/plain"
                    )
            st.markdown('</div>', unsafe_allow_html=True)

    # -------------------------------------------------------------
    # Tab 2: Model Dashboard & Training
    # -------------------------------------------------------------
    with tab_model:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🧠 Simple RNN Language Modeling Architecture")
        
        m_col1, m_col2 = st.columns([1, 1])
        with m_col1:
            st.markdown("""
            ### The One-to-Many Structure
            In this setup, we feed an **initial phrase (prompt)**, and the network recurrently yields a sequence of words. 
            Unlike sequence-to-sequence translation, language generation acts as a **One-to-Many** mapping where the initial state starts a sequence of auto-regressive transitions:
            
            ```
            [Input Prompt] -> ( Embedding )
                                 |
                                 v
                            ( Simple RNN )  <-- Recurrent loops update hidden states
                                 |
                                 v
                            ( Dense Softmax ) -> Predicts Word 1
                                 |
                                 +-----------------> Feed Word 1 as input -> Predicts Word 2 ...
            ```
            """)
        with m_col2:
            st.markdown("""
            ### Hyperparameters & Layers
            - **Embedding Layer:** Projects integer indexes into a 64-dimensional space.
            - **SimpleRNN Layer:** 128 hidden cells processing sequences with tanh activation.
            - **Dense Layer:** Computes probability distribution across vocabulary words using Softmax activation.
            - **Categorical Sampling:** Incorporates temperature parameters to stretch probabilities, yielding diverse vocabulary outcomes.
            """)
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📈 Model Training Logs & History Analytics")
        
        # Show stats
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Log Mode</div>
                    <div class="metric-value">{'SIMULATED' if history.get('is_mock') else 'ACTUAL'}</div>
                </div>
            """, unsafe_allow_html=True)
        with s_col2:
            val_loss_metric = f"{history['val_loss'][-1]:.3f}" if history.get('val_loss') else "N/A"
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Final Val Loss</div>
                    <div class="metric-value">{val_loss_metric}</div>
                </div>
            """, unsafe_allow_html=True)
        with s_col3:
            val_acc_metric = f"{history['val_accuracy'][-1]*100:.1f}%" if history.get('val_accuracy') else "N/A"
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Final Val Accuracy</div>
                    <div class="metric-value">{val_acc_metric}</div>
                </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        # Show history plot
        fig = plot_training_charts(history)
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Live Training Control Panel
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("⚡ Model Trainer Control Panel")
        st.write("Trigger training of the Simple RNN model right now using the fairy tales text dataset file.")
        
        t_col1, t_col2 = st.columns([1.5, 2.5])
        with t_col1:
            quick_mode_training = st.checkbox("Quick Mode Training (Faster, less accurate for testing)", value=True)
            train_epochs_input = st.number_input("Training Epochs", min_value=1, max_value=50, value=2 if quick_mode_training else 10)
            
            if st.button("🚀 Start Model Training Pipeline"):
                st.session_state.training_in_progress = True
                st.session_state.training_logs = "Initializing pipeline...\n"
                st.rerun()
        
        with t_col2:
            if st.session_state.training_in_progress:
                st.write("#### ⚙️ Pipeline Execution Output")
                log_placeholder = st.empty()
                
                # Execute pipeline using subprocess
                # Run train.py with arguments
                cmd = ["python", "train.py"]
                if quick_mode_training:
                    cmd.append("--quick")
                else:
                    cmd.extend(["--epochs", str(train_epochs_input)])
                
                log_placeholder.code(st.session_state.training_logs + "\nRunning training process...")
                
                try:
                    process = subprocess.Popen(
                        cmd, 
                        stdout=subprocess.PIPE, 
                        stderr=subprocess.STDOUT, 
                        text=True,
                        shell=True
                    )
                    
                    full_log = ""
                    # Stream output
                    while True:
                        output = process.stdout.readline()
                        if output == '' and process.poll() is not None:
                            break
                        if output:
                            full_log += output
                            log_placeholder.code(full_log)
                            
                    rc = process.poll()
                    if rc == 0:
                        st.success("🎉 Simple RNN model trained and saved successfully! Refreshing app resources...")
                        st.session_state.training_in_progress = False
                        # Force reload caching resources by clearing streamlit cache
                        st.cache_resource.clear()
                        time.sleep(2.0)
                        st.rerun()
                    else:
                        st.error(f"Training failed with return code: {rc}")
                        st.session_state.training_in_progress = False
                except Exception as ex:
                    st.error(f"Error executing command: {ex}")
                    st.session_state.training_in_progress = False
            else:
                st.info("Ensure `cleaned_merged_fairy_tales_without_eos.txt` is present in the workspace directory. In full mode training, processing time might scale according to local CPU capabilities.")
        st.markdown('</div>', unsafe_allow_html=True)

    # -------------------------------------------------------------
    # Tab 3: Saved Stories & Analytics
    # -------------------------------------------------------------
    with tab_history:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📜 Generation Sessions Log")
        
        if not st.session_state.history:
            st.info("No generated stories recorded in the current session. Hop onto the Generator tab and start writing!")
        else:
            # Table conversion
            df = pd.DataFrame(st.session_state.history)
            
            # Format columns
            df_display = df[['time', 'prompt', 'words_count', 'temperature', 'type']].copy()
            df_display.columns = ['Time', 'Prompt', 'Word Count', 'Temperature', 'Generation Mode']
            st.dataframe(df_display, use_container_width=True)
            
            # Search filter
            search_query = st.text_input("🔍 Filter stories by keyword:")
            
            for idx, item in enumerate(st.session_state.history):
                if search_query.lower() in item['prompt'].lower() or search_query.lower() in item['story'].lower():
                    with st.expander(f"🕰️ Prompt: '{item['prompt']}' ({item['time']})"):
                        st.markdown(f"**Generation mode:** `{item['type']}` | **Words:** `{item['words_count']}` | **Creativity Temp:** `{item['temperature']}`")
                        st.markdown(f'<div class="story-text" style="font-size:1.15rem;">{item["story"]}</div>', unsafe_allow_html=True)
                        
                        st.download_button(
                            label=f"📥 Download Report",
                            data=f"Prompt: {item['prompt']}\nStory: {item['story']}",
                            file_name=f"story_history_{idx}.txt",
                            key=f"dl_hist_{idx}"
                        )
            
            # Control actions
            if st.button("🗑️ Reset Application History Logs"):
                st.session_state.history = []
                st.success("History log reset successfully.")
                st.rerun()
                
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == '__main__':
    main()
