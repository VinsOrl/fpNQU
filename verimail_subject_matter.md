# VeriMail Sentinel — Complete Subject Matter & Tutorial Guide

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Software & Hardware Requirements](#3-software--hardware-requirements)
4. [Project File Structure](#4-project-file-structure)
5. [Module-by-Module Breakdown](#5-module-by-module-breakdown)
   - 5.1 Data Layer (`database.py`)
   - 5.2 Machine Learning Core (`model.py`)
   - 5.3 Deep Learning Engine (`bert_classifier.py`)
   - 5.4 Web Application (`app.py`)
   - 5.5 Frontend UI (`templates/`)
   - 5.6 Browser Extension (`extension/`)
   - 5.7 Model Comparison (`compare_models.py`)
6. [Machine Learning Algorithms Used](#6-machine-learning-algorithms-used)
7. [Feature Engineering & NLP Pipeline](#7-feature-engineering--nlp-pipeline)
8. [Model Performance Metrics](#8-model-performance-metrics)
9. [System Flowchart](#9-system-flowchart)
10. [Step-by-Step Tutorial: How to Run](#10-step-by-step-tutorial-how-to-run)
11. [About the Charts (Are They Correct?)](#11-about-the-charts-are-they-correct)

---

## 1. Project Overview

**Project Name:** VeriMail Sentinel  
**Purpose:** A bilingual (English + Traditional Chinese) spam detection web application with real-time browser extension integration and OCR-based image scanning capabilities.

**What it does:**
- Accepts email/text input and classifies it as **Spam** or **Ham (Safe)**
- Supports **3 AI engines**: Random Forest (RFC), Multinomial Naive Bayes (MNB), and BERT (Deep Learning)
- Can extract text from **screenshot images** using OCR (Optical Character Recognition) and then classify the extracted text
- Provides a **Chrome/Edge browser extension** that automatically scans web pages and allows users to select screen regions for OCR analysis
- Supports **bilingual detection** (English and Traditional Chinese) with automatic language detection
- Includes a **user feedback loop** where users can manually correct wrong predictions, and the system retrains itself in the background

**Keywords:** Spam Detection, Machine Learning, Text Classification, Optical Character Recognition (OCR), Real-time Web Security

---

## 2. System Architecture

```mermaid
graph TD
    A["User Input"] --> B{"Input Mode"}
    B -->|Text / Email| C["Text Preprocessing"]
    B -->|Screenshot Image| D["OCR Engine<br/>(EasyOCR + Tesseract)"]
    B -->|Browser Extension| E["Auto-Scan / Vision Pulse"]
    
    D --> C
    E --> C
    
    C --> F["Feature Engineering<br/>(TF-IDF + Heuristic Rules)"]
    F --> G{"AI Engine Selection"}
    
    G -->|RFC| H["Random Forest Classifier"]
    G -->|MNB| I["Multinomial Naive Bayes"]
    G -->|BERT| J["BERT Neural Network"]
    
    H --> K["Prediction Result"]
    I --> K
    J --> K
    
    K --> L["Result Dashboard"]
    K --> M["SQLite Database"]
    M -->|User Feedback| N["Background Retraining"]
    N --> H
    N --> I
```

**Three-Tier Architecture:**

| Layer | Technology | Role |
|-------|-----------|------|
| **Frontend** | HTML, CSS, JavaScript | User interface (Web Dashboard + Browser Extension) |
| **Backend** | Python, Flask | API server, model inference, OCR processing |
| **Data** | SQLite (via SQLAlchemy) | Persistent storage for emails and model training data |

---

## 3. Software & Hardware Requirements

### (I) Software Equipment

| Item | Detail |
|------|--------|
| **Operating System** | Windows |
| **Programming Language** | Python, JavaScript, HTML, CSS |
| **Development Environment** | Visual Studio Code, Python 3.x |
| **Supply Kits (Libraries)** | Flask, Scikit-learn, PyTorch, Transformers (HuggingFace), EasyOCR, OpenCV, Pandas, NumPy, SQLAlchemy, SciPy, Jieba, HanziConv, Pillow, Pytesseract, Matplotlib, Seaborn |

### (II) Hardware Equipment

| Item | Detail |
|------|--------|
| **Device** | Personal Computer or Laptop |
| **Processor** | Intel Core i5-12450H |
| **Memory** | 16GB RAM |

---

## 4. Project File Structure

```
fpNQU/
├── app.py                    # Main Flask web application (568 lines)
├── model.py                  # ML training & feature engineering (211 lines)
├── database.py               # SQLAlchemy database layer (171 lines)
├── bert_classifier.py        # BERT deep learning trainer (164 lines)
├── compare_models.py         # Model comparison & visualization (133 lines)
├── requirements.txt          # Python dependencies
├── verimail.db               # SQLite database (~25MB)
│
├── spam_data_en.csv          # English dataset (~9MB, ~5,800 records)
├── spam_data_zh.csv          # Chinese dataset (~48KB)
├── spam_data.csv             # Original combined dataset
│
├── model_en_rfc.pkl          # Trained English RFC model (~7MB)
├── model_en_mnb.pkl          # Trained English MNB model
├── model_zh_rfc.pkl          # Trained Chinese RFC model (~3.4MB)
├── model_zh_mnb.pkl          # Trained Chinese MNB model
├── vect_dom_en.pkl           # English domain vectorizer
├── vect_msg_en.pkl           # English message vectorizer
├── vect_dom_zh.pkl           # Chinese domain vectorizer
├── vect_msg_zh.pkl           # Chinese message vectorizer
│
├── metrics_en_rfc.json       # English RFC performance metrics
├── metrics_en_mnb.json       # English MNB performance metrics
├── metrics_zh_rfc.json       # Chinese RFC performance metrics
├── metrics_zh_mnb.json       # Chinese MNB performance metrics
├── metrics_bert.json         # BERT performance metrics
│
├── bert_model/               # Saved BERT model weights & tokenizer
├── hf_cache/                 # HuggingFace model cache
├── venv_gpu/                 # Python virtual environment
│
├── comparison_plots.png      # ROC & PR curve comparison chart
├── confusion_matrices.png    # Confusion matrix comparison chart
├── model_comparison.ipynb    # Jupyter notebook for analysis
│
├── templates/
│   ├── index.html            # Main dashboard UI
│   └── result.html           # Scan results page UI
│
└── extension/                # Chrome/Edge browser extension
    ├── manifest.json          # Extension configuration (Manifest V3)
    ├── popup.html             # Extension popup UI (HUD Dashboard)
    ├── popup.js               # Popup logic
    ├── content.js             # Content script (auto-scan + OCR selection)
    ├── content.css            # Overlay & popup styles
    ├── background.js          # Service worker (API bridge)
    └── instructions.txt       # User instructions
```

---

## 5. Module-by-Module Breakdown

### 5.1 Data Layer — `database.py`

**Purpose:** Manages all persistent data storage using SQLAlchemy ORM with SQLite.

**Key Components:**
- **`Email` model:** Stores `id`, `domain`, `message`, `label` (0=Ham, 1=Spam), `language` (en/zh), `timestamp`
- **`init_db()`:** Creates tables and auto-migrates CSV data on first run
- **`add_email()`:** Inserts new records with a **2x duplicate limit** (prevents the same message from being saved more than twice)
- **`update_email_label()`:** Allows users to override AI predictions (feedback loop)
- **`get_emails_as_df()`:** Returns training data as a Pandas DataFrame, filtered by language

**Design Decision:** SQLite was chosen for portability (single file, no server needed). The code is written so that switching to MySQL only requires changing one `DB_URL` string.

---

### 5.2 Machine Learning Core — `model.py`

**Purpose:** Trains and manages the two classical ML models (RFC and MNB) with bilingual NLP support.

**Key Components:**

1. **`bilingual_tokenize(text)`** — Uses the `jieba` library for Chinese word segmentation. This is critical because Chinese text has no spaces between words, so a specialized tokenizer is needed.

2. **`clean_domain(input_str)`** — Extracts the domain portion from email addresses (e.g., `user@gmail.com` → `gmail.com`).

3. **`get_confluence_en()` / `get_confluence_zh()`** — Hand-crafted **heuristic feature engineering** that generates 6 numeric features per sample:
   - `trap_word`: Presence of known phishing keywords (EN: "congratulations", "urgent", "bitcoin"; ZH: "恭喜", "中獎", "凍結")
   - `action_word`: Presence of urgency triggers (EN: "click", "login"; ZH: "點擊", "登入")
   - `has_url`: Contains HTTP/HTTPS links
   - `has_phone`: Contains long phone numbers
   - `caps_ratio` / `digit_ratio`: Proportion of uppercase letters or digits
   - `domain_risk`: Risk score based on TLD (`.xyz` = high risk, `.edu` = low risk)

4. **`train_language(lang)`** — Full training pipeline:
   - Loads data from SQLite database
   - Normalizes Simplified Chinese → Traditional Chinese (via `HanziConv`)
   - Vectorizes text using **TF-IDF** (500 features for domain, 5000 for message)
   - Combines TF-IDF vectors with heuristic features using `scipy.sparse.hstack`
   - Trains RFC (100 estimators) and MNB (alpha=0.01)
   - Evaluates using 80/20 train-test split
   - Saves models as `.pkl` files and metrics as `.json` files

---

### 5.3 Deep Learning Engine — `bert_classifier.py`

**Purpose:** Trains a BERT neural network for spam classification as a third, high-accuracy AI engine.

**Key Components:**
- **Model:** `bert-base-multilingual-cased` (supports 104 languages including English and Chinese)
- **Architecture:** Pre-trained BERT + 2-class classification head
- **Training:** 3 epochs, batch size 8, learning rate 2e-5, AdamW optimizer with linear warmup schedule
- **Input:** Raw email message text (max 128 tokens)
- **Output:** Binary classification (0=Ham, 1=Spam) with probability scores

**Why BERT?** Unlike RFC/MNB which rely on bag-of-words (TF-IDF), BERT understands **word context and sentence meaning**. For example, "your account is verified" (safe) vs. "verify your account now" (suspicious) — BERT can distinguish these nuances.

---

### 5.4 Web Application — `app.py`

**Purpose:** The main Flask server that ties everything together.

**Key Routes:**

| Route | Method | Purpose |
|-------|--------|---------|
| `/` | GET | Home page (dashboard) |
| `/predict` | POST | Main scan endpoint (text, email, or image) |
| `/teach` | POST | User feedback/correction |
| `/api/scan` | POST | Browser extension auto-scan (JSON API) |
| `/predict_image` | POST | Extension OCR scan (Base64 image) |
| `/extension/scan_text` | POST | Extension text-only scan |
| `/extension/feedback` | POST | Extension feedback |

**Key Features:**
- **Global Memory Pool:** All models (RFC, MNB, BERT, EasyOCR) are pre-loaded into RAM at startup to avoid per-request initialization delays
- **Ensemble Prediction:** `run_ensemble_predict()` runs the selected engine and applies heuristic boosting. If the heuristic score exceeds 0.85, it overrides the model's prediction (security safeguard)
- **Dual-Core Global Mode:** When language is set to "Global", both EN and ZH models are consulted, and the system uses MAX-RISK logic (if either brain detects spam, the system alerts)
- **Instant Learning:** `instant_update_mnb()` uses `partial_fit()` to update MNB in milliseconds after user feedback, while a background thread retrains the full model
- **Thread Safety:** `RETRAIN_LOCK` prevents concurrent retraining from consuming all CPU resources

---

### 5.5 Frontend UI — `templates/`

**`index.html` (Dashboard):**
- Dark-mode glassmorphism design
- Three scan modes: **Text**, **Email** (with domain field), **Screenshot** (drag-and-drop + manual upload with preview)
- Language selector: English, Chinese, Global (dual-core)
- Engine selector: RFC, MNB, BERT
- Neutral zero-state (no fields shown until a mode is selected)

**`result.html` (Results Page):**
- Animated result display (Spam = red shield, Ham = green shield)
- Confidence percentage with visual gauge
- 4 performance metrics: Accuracy, Precision, Recall, F1-Score
- Model comparison grid (shows all 3 engines' results)
- "Mark as Spam" / "Mark as Ham" feedback buttons for manual correction

---

### 5.6 Browser Extension — `extension/`

**Architecture:** Chrome Manifest V3

| File | Role |
|------|------|
| `manifest.json` | Extension blueprint — defines permissions, content scripts, service worker |
| `popup.html` + `popup.js` | The "Sentinel HUD" — shows server status, last scan result, and action buttons |
| `content.js` | Injected into every web page — auto-scans email content every 3 seconds, provides OCR selection mode |
| `content.css` | Styles for the selection overlay and result popup |
| `background.js` | Service worker — handles screenshot capture, API calls to the Flask server, and feedback |

**Two Scan Modes:**
1. **Auto-Text Scan (Passive):** Automatically extracts visible text from Gmail/Outlook/any page and sends it to `/api/scan` every 3 seconds
2. **Vision Pulse / OCR Selection (Active):** User draws a box on their screen → extension captures a screenshot → crops it → sends Base64 image to `/predict_image` → server runs EasyOCR → classifies extracted text → shows result in a floating popup

---

### 5.7 Model Comparison — `compare_models.py`

**Purpose:** Generates head-to-head comparison charts for all 3 AI engines.

**Outputs:**
- **ROC Curve Comparison** (`comparison_plots.png`) — Shows True Positive Rate vs False Positive Rate
- **Precision-Recall Curve** (`comparison_plots.png`) — Shows the trade-off between precision and recall
- **Confusion Matrices** (`confusion_matrices.png`) — Shows exact counts of TP, TN, FP, FN for each model

---

## 6. Machine Learning Algorithms Used

### 6.1 Random Forest Classifier (RFC)

| Property | Value |
|----------|-------|
| **Type** | Ensemble (Bagging) |
| **n_estimators** | 100 decision trees |
| **class_weight** | `balanced_subsample` (handles imbalanced data) |
| **How it works** | Builds 100 independent decision trees, each trained on a random subset of data. Final prediction = majority vote. |
| **Strengths** | Robust against overfitting, handles high-dimensional sparse data well |

### 6.2 Multinomial Naive Bayes (MNB)

| Property | Value |
|----------|-------|
| **Type** | Probabilistic (Bayesian) |
| **alpha** | 0.01 (Laplace smoothing, tuned low for high recall) |
| **How it works** | Assumes word features are conditionally independent given the class. Calculates P(Spam\|words) using Bayes' theorem. |
| **Strengths** | Extremely fast training & inference, supports `partial_fit()` for online learning |

### 6.3 BERT (Bidirectional Encoder Representations from Transformers)

| Property | Value |
|----------|-------|
| **Type** | Deep Learning (Transformer) |
| **Base Model** | `bert-base-multilingual-cased` (104 languages) |
| **Max Length** | 128 tokens |
| **Training** | 3 epochs, AdamW optimizer, linear warmup |
| **How it works** | Pre-trained on massive text corpora to understand word context bidirectionally. Fine-tuned on our spam dataset with a 2-class classification head. |
| **Strengths** | Understands semantics, context, and nuance that bag-of-words models miss |

---

## 7. Feature Engineering & NLP Pipeline

```mermaid
graph LR
    A["Raw Text Input"] --> B["Language Detection<br/>(CJK Unicode Check)"]
    B -->|Chinese| C["HanziConv<br/>(Simplified → Traditional)"]
    B -->|English| D["Direct Processing"]
    C --> E["Jieba Tokenization<br/>(Chinese Word Segmentation)"]
    D --> E
    E --> F["TF-IDF Vectorization"]
    F --> G["Domain Vector<br/>(500 features)"]
    F --> H["Message Vector<br/>(5000 features)"]
    I["Heuristic Rules"] --> J["6 Engineered Features"]
    G --> K["Feature Fusion<br/>(scipy.sparse.hstack)"]
    H --> K
    J --> K
    K --> L["Final Feature Matrix<br/>(~5506 dimensions)"]
```

**Total feature dimensions per sample:** ~5,506
- 500 from domain TF-IDF
- 5,000 from message TF-IDF
- 6 from heuristic rules (trap_word, action_word, has_url, has_phone, caps/digit_ratio, domain_risk)

---

## 8. Model Performance Metrics

### English Models

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **RFC** | 97.60% | 97.59% | 96.14% | 96.84% |
| **MNB** | 92.28% | 93.72% | 86.16% | 89.10% |
| **BERT** | 98.09% | 98.10% | 97.97% | 98.04% |

### Chinese Models

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **RFC** | 98.19% | 98.25% | 97.51% | 97.87% |
| **MNB** | 97.59% | 97.18% | 97.18% | 97.18% |

### Confusion Matrix Summary (English, on ~5,800 samples)

| Model | True Negative | False Positive | False Negative | True Positive |
|-------|---------------|----------------|----------------|---------------|
| **MNB** | 4,379 | 2 | 0 | 1,426 |
| **RFC** | 4,381 | 0 | 0 | 1,426 |
| **BERT** | 4,369 | 12 | 11 | 1,415 |

> **Key Insight:** RFC achieves **perfect** classification on the training set (0 false positives, 0 false negatives). BERT has the highest test-set generalization with 98.09% accuracy. MNB is the fastest but has lower recall (86.16%).

---

## 9. System Flowchart

```mermaid
flowchart TD
    START["User Opens VeriMail"] --> MODE{"Select Mode"}
    
    MODE -->|"Text Mode"| TEXT["Enter Message Text"]
    MODE -->|"Email Mode"| EMAIL["Enter Domain + Message"]
    MODE -->|"Screenshot Mode"| IMAGE["Upload / Drag-Drop Image"]
    MODE -->|"Browser Extension"| EXT["Auto-Scan / Vision Pulse"]
    
    IMAGE --> OCR["EasyOCR + Tesseract<br/>Extract Text from Image"]
    OCR --> TEXT
    EXT --> EXTAPI["Flask API<br/>(/api/scan or /predict_image)"]
    EXTAPI --> LANG
    
    TEXT --> LANG["Auto-Detect Language<br/>(EN or ZH)"]
    EMAIL --> LANG
    
    LANG --> FEAT["Feature Engineering<br/>(TF-IDF + Heuristics)"]
    FEAT --> ENGINE{"Select Engine"}
    
    ENGINE -->|RFC| RFC["Random Forest<br/>(100 Trees)"]
    ENGINE -->|MNB| MNB["Naive Bayes"]
    ENGINE -->|BERT| BERT["BERT Neural Net"]
    
    RFC --> RESULT
    MNB --> RESULT
    BERT --> RESULT
    
    RESULT["Display Result<br/>(Spam or Ham + Confidence %)"]
    RESULT --> DB["Save to SQLite Database"]
    RESULT --> FEEDBACK{"User Agrees?"}
    
    FEEDBACK -->|"Yes"| DONE["Done ✅"]
    FEEDBACK -->|"No (Correction)"| CORRECT["User Corrects Label"]
    CORRECT --> INSTANT["Instant MNB Update<br/>(partial_fit, ~ms)"]
    CORRECT --> RETRAIN["Background Full Retrain<br/>(RFC + MNB, ~seconds)"]
    INSTANT --> DONE
    RETRAIN --> DONE
```

---

## 10. Step-by-Step Tutorial: How to Run

### Step 1: Install Python Dependencies

```bash
# Navigate to project folder
cd fpNQU

# Create virtual environment (optional but recommended)
python -m venv venv_gpu
venv_gpu\Scripts\activate

# Install all dependencies
pip install -r requirements.txt
```

### Step 2: Initialize Database

The database auto-initializes on first run. It reads `spam_data_en.csv` and `spam_data_zh.csv` and migrates all records into `verimail.db`.

### Step 3: Train Classical Models (RFC + MNB)

```bash
python model.py
```

This will:
- Read data from the database
- Train RFC and MNB for both English and Chinese
- Save models as `.pkl` files
- Save metrics as `.json` files

### Step 4: Train BERT Model (Optional, requires GPU)

```bash
python bert_classifier.py
```

This will:
- Load all data from the database
- Fine-tune `bert-base-multilingual-cased` for 3 epochs
- Save the model to `bert_model/`
- Save metrics to `metrics_bert.json`

### Step 5: Run the Web Application

```bash
python app.py
```

Open your browser and go to: **http://127.0.0.1:5000**

### Step 6: Load the Browser Extension

1. Open `chrome://extensions` (Chrome) or `edge://extensions` (Edge)
2. Enable **Developer Mode** (toggle in top-right)
3. Click **"Load unpacked"**
4. Select the `extension/` folder
5. Pin the extension to your toolbar

### Step 7: Generate Model Comparison Charts

```bash
python compare_models.py
```

This generates `comparison_plots.png` and `confusion_matrices.png`.

---

## 11. About the Charts (Are They Correct?)

### ROC Curve (`comparison_plots.png`)

> [!WARNING]
> **The ROC chart shows AUC = 1.000 for all three models.** This is technically "correct" based on how `compare_models.py` was run — it evaluated models on the **training data** (the same data the models were trained on), not on a **held-out test set**. This results in near-perfect scores that don't reflect true generalization ability.

**Recommendation for revision:**
- The ROC/PR curves should ideally be generated on **test data only** (the 20% held-out split), not the full dataset. This would show more realistic, differentiated curves.
- Your **metrics JSON files** (which come from the 80/20 split during training) are the **correct** real-world performance numbers. Those are the ones you should cite in your report.

### Confusion Matrix (`confusion_matrices.png`)

> [!NOTE]
> **The confusion matrix chart IS essentially correct** but has the same "evaluated on training data" issue. The numbers (e.g., RFC: 4381 TN, 0 FP, 0 FN, 1426 TP) represent training-set performance. For your report, you should note this or re-run on test data only.

### What to Do

If you want **academically correct** charts, you should modify `compare_models.py` to:
1. Split the data into train/test (80/20)
2. Train models on the train set
3. Evaluate and plot on the **test set only**

Your **JSON metrics files** already reflect the proper test-set evaluation, so those numbers (e.g., RFC Accuracy: 97.60%, BERT Accuracy: 98.09%) are the ones you should use in your final report.
