# 🎙️ IntelliMin & ARL Engine: Reinforcement Learning Meeting Automator

**IntelliMin & ARL Engine** is an advanced **Applied Reinforcement Learning (ARL)** and AI-powered multilingual voice-to-text meeting minutes automator built using **Streamlit**, **Tabular Q-Learning Agent (MDP)**, **SQLite Database**, **Scikit-Learn (TF-IDF + Naive Bayes)**, **Groq AI (Whisper-v3 ASR & Multi-LLM)**, **ReportLab**, **python-docx**, and **Plotly**.

---

## 📐 Simple Project Flowchart (With Reinforcement Learning Loop)

```mermaid
graph TD
    A[🎙️ Spoken Voice / Audio File Input] --> B[🧹 Preprocessing clean_text]
    B --> C[🔤 TF-IDF & Feature Extraction]
    C --> D[🤖 Q-Learning RL Agent MDP State Mapping]
    D --> E[🎯 Epsilon-Greedy Action Selection 6 Actions]
    E --> F[📄 Type A 5-Section Meeting Report]
    F --> G[💬 Online Human Feedback Loop +10 / -5]
    G --> H[🔄 TD Error & Q-Table Update]
```

---

## 🌟 Key Upgraded Features & Capabilities

1. 🎮 **Reinforcement Learning (Q-Learning MDP Agent)**:
   - Formulates sentence intent classification as a **Markov Decision Process (MDP)**.
   - Learns optimal action policy across **6 Action Intent Categories**:
     - `Decision`
     - `Action Item`
     - `Discussion`
     - `Question / Inquiry` (Extra Action)
     - `Risk / Issue` (Extra Action)
     - `Casual Off-Topic`
   - Supports online human feedback rewards (+10 / -5) to update Q-values live during app usage.

2. 📈 **Interactive RL Dashboard & Analytics**:
   - Panel 4 provides hyperparameter sliders (\(\alpha\), \(\gamma\), \(\epsilon\)), batch dataset RL training, cumulative reward curves, TD error decay graphs, and Plotly Q-table heatmaps across all 6 action categories.

3. 🤖 **Hybrid Supervised & Reinforcement Learning Engine**:
   - Combines Scikit-Learn Supervised Naive Bayes with Q-Learning RL agent predictions for accurate output.

4. 📄 **Type A Professional Meeting Report Standard**:
   - Generates strict 5-section meeting minutes (Document Metadata, Executive Summary, Discussion Points, Action Items & Next Steps, Future Planning).

5. 📥 **Native PDF & DOCX Date-Stamped Exports**:
   - Download generated reports as native **PDF (`.pdf`)** or **Word Document (`.docx`)** stamped with exact download timestamp.

6. 🎙️ **Groq Whisper ASR & Multi-Speaker Voice Processing**:
   - Live microphone voice recording and media file upload (`.mp3`, `.wav`, `.m4a`, `.mp4`, `.mkv`).
   - Translates transcripts and reports into 11 target languages.

---

## 📦 Requirements (Descriptions Within 5 Words)

- **`streamlit`**: Web application UI framework
- **`pandas`**: Data manipulation and tables
- **`numpy`**: Numerical computing array library
- **`scikit-learn`**: Machine learning algorithms library
- **`plotly`**: Interactive data visualization charts
- **`groq`**: Cloud AI LLM API
- **`reportlab`**: PDF document creation engine
- **`python-docx`**: Word document generation tool
- **`matplotlib`**: Plotting and graph visualization
- **`wordcloud`**: Word cloud graphic generation

---

## 📁 Clean 4-Panel Project Structure

```
Capstone-ARL/
├── app.py                                   # Streamlit Web App with 4 Panels
├── rl_engine.py                             # Tabular Q-Learning Agent (6 Actions MDP)
├── rl_qtable.json                           # Persistent Saved Q-Table Policy
├── style.css                                # Master UI Stylesheet
├── header.html                              # Separate Banner Header Template
├── IntelliMinutes_NLP_Project.ipynb         # Notebook 1: NLP & RL Classification
├── Audio_Speech_To_Text_Transcription.ipynb # Notebook 2: Audio Whisper STT Transcriber
├── meeting_dataset.csv                      # Training Dataset from archive (1).zip
├── intelliminutes.db                        # Persistent SQLite Database
├── requirements.txt                         # Dependencies with <= 5-Word Comments
└── README.md                                # Project Documentation
```

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Streamlit Web Application
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your web browser.

Open in website deployed project
```bash
https://intellimin-arl-engine-reinforcement-learning-meeting-automator.streamlit.app/
```


Test
Question / Inquiry
```bash
"What is our hard deadline for the first draft?"
```
Decision
```bash
"The team agreed to skip the daily sync on Fridays."
```
Action Item
```bash
"John to update the project timeline by tomorrow afternoon."
```
Discussion
```bash
"The client has not yet provided the necessary brand assets."
```
Risk / Issue
```bash
"The API documentation is incomplete, which might delay integration."
```
Casual Off-Topic
```bash
"I highly recommend that new coffee shop down the street."
```

