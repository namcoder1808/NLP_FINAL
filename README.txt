README — Vietnamese Legal Question Answering System (RAG + Fine-tuning)
Course: Introduction to Natural Language Processing

================================================================================
OVERVIEW
--------------------------------------------------------------------------------
This project consists of 2 notebooks running on 2 different platforms:

[1] data.ipynb → run on Google Colab
    Purpose: Data preprocessing, CSV generation, and QA dataset creation

[2] source.ipynb → run on Kaggle
    Purpose: Build FAISS, Fine-tune QLoRA, Evaluation of 4 configurations, Demo

The notebooks must be executed IN ORDER:
data.ipynb first, then source.ipynb.
The output of data.ipynb is the input for source.ipynb.

================================================================================
STEP 1 — RUN data.ipynb ON GOOGLE COLAB
================================================================================

REQUIRED ENVIRONMENT
- Google Colab (Free or Pro)
- Runtime: GPU (T4 recommended) — because Step 3 uses Qwen2.5-1.5B-Instruct 4-bit
- RAM: Minimum 12 GB
- Free storage: ~5 GB on Google Drive or session storage

INSTALLATION (Cell 1 — automatic)
The notebook automatically installs:
datasets, transformers, accelerate, bitsandbytes, tqdm, pandas

WORKFLOW INSIDE THE NOTEBOOK

Step 1 — Text Cleaning (Cell 3)
- Load HuggingFace dataset: th1nhng0/vietnamese-legal-documents
  (~518,255 Vietnamese legal documents from 1924–2026)
- Processing: strip HTML, normalize characters, quality filtering
  (MIN_CHARS=100, MAX_CHARS=8000, remove duplicates)
- NO domain keyword filtering — keep all Vietnamese legal documents
OUTPUT: vn_law_sach.csv

Step 2 — Three-layer Semantic Chunking (Cell 5)
- Split documents by legal structure: Article / Clause / Paragraph
- Parameters:
    MIN_CHUNK    = 150 characters
    MAX_CHUNK    = 900 characters
    OVERLAP_CHAR = 120 characters (~2 Vietnamese sentences for context retention)
OUTPUT: vn_law_chunks.csv

Step 3 — QA Dataset Generation (Cell 7–8)
- Use Qwen2.5-1.5B-Instruct (4-bit) to automatically generate QA pairs
- Each chunk generates 2 QA pairs
  (TARGET_PAIRS=1000, MAX_CHUNKS=500)
- Filter chunks using TRAFFIC_KW (22 traffic-related keywords)
- Output format: Alpaca (instruction / input / output)
OUTPUT: vn_law_qa.jsonl (~1,000 QA pairs)

Final Statistics Cell (Cell 9)
- Print statistics:
  number of documents, chunks, QA pairs, average lengths

OUTPUT FILES OF data.ipynb
Saved in the Colab session directory (or Google Drive if mounted):

- vn_law_sach.csv      — cleaned legal documents
- vn_law_chunks.csv    — chunked documents
- vn_law_qa.jsonl      — QA dataset (~1,000 pairs, Alpaca format)

AFTER EXECUTION:
Download these 3 files or upload them to a Kaggle Dataset.

================================================================================
STEP 2 — PREPARE KAGGLE DATASET
================================================================================

1. Log in to Kaggle → https://www.kaggle.com/datasets
2. Create a new dataset (or update an existing one):
   Dataset name: luat-giao-thong
   (slug: <username>/luat-giao-thong)

3. Upload the following files:

- vn_law_sach.csv
- vn_law_chunks.csv
- vn_law_qa.jsonl
- test_manual_50.jsonl

4. Publish the dataset (Public or Private)

HOW TO WRITE test_manual_50.jsonl

The file contains 50 manually written questions divided into 5 topics
(10 questions per topic):

- Speed & safe distance
- Driver’s license
- Alcohol & drugs
- Traffic lights & road signs
- Accidents & responsibilities

Format for each line (JSON Lines):

{"topic":"speed","instruction":"<question>","output":"<reference answer>"}

IMPORTANT NOTES
- The "output" field MUST be fully completed based on legal documents
- If "output" is empty, the Evaluation section will not run
- If this file does not exist, source.ipynb automatically creates
  a 50-question template with empty outputs at:
  /kaggle/working/test_manual_50.jsonl

================================================================================
STEP 3 — RUN source.ipynb ON KAGGLE
================================================================================

REQUIRED ENVIRONMENT
- Kaggle Notebook (Free)
- Accelerator: GPU T4 x2 or P100
- Internet: ENABLED
- Total runtime: ~3–4 hours (T4), ~5–6 hours (CPU)

ADD DATASET TO NOTEBOOK
Notebook → Add data → Your Datasets → select "luat-giao-thong"

Mounted path:
/kaggle/input/luat-giao-thong/

source.ipynb automatically locates files using find_file()
— no need to modify paths.

INSTALLATION (Cell 1 — automatic)
The notebook automatically installs:
transformers, peft, bitsandbytes, accelerate, trl,
sentence-transformers, faiss-cpu, datasets,
scikit-learn, sacrebleu, rouge_score, bert_score

DETAILED WORKFLOW

PART A: Data Loading + EDA
- Load chunks
- Perform EDA
- Filter chunks by length and traffic keywords

PART B: Build FAISS Vector Store
- Embedding model: keepitreal/vietnamese-sbert
- Build FAISS IndexFlatIP
- Save embeddings and metadata

PART C: QLoRA Fine-tuning
- Load QA dataset
- Format Alpaca prompts
- Load Qwen/Qwen2.5-1.5B-Instruct (4-bit)
- Configure LoRA and SFTTrainer
- Train and save adapter checkpoints
- Plot learning curves

PART D: RAG Inference Sanity Test
- Load trained adapter + FAISS index
- Test 3 sample questions

PART E: Manual 50-question Test Set
- Search for test_manual_50.jsonl
- Create template if not found

PART F: Four Configurations A/B/C/D
Configuration A: Original LLM, NO RAG
Configuration B: Original LLM, WITH RAG
Configuration C: Fine-tuned LLM, NO RAG
Configuration D: Fine-tuned LLM, WITH RAG

Predictions are saved as:
predictions_A.jsonl
predictions_B.jsonl
predictions_C.jsonl
predictions_D.jsonl

PART G: Evaluation & Visualization
Metrics:
- BLEU
- ROUGE-1 / ROUGE-2 / ROUGE-L
- BERTScore F1
- Recall@5

Generated visualizations:
- Bar chart
- Heatmap
- Radar chart
- Error analysis

================================================================================
OUTPUT DIRECTORY STRUCTURE
================================================================================

/kaggle/working/
├── vector_store/
├── checkpoints/
├── plots/
├── training_log.csv
├── predictions_A.jsonl
├── predictions_B.jsonl
├── predictions_C.jsonl
├── predictions_D.jsonl
├── metrics_A.jsonl
├── metrics_B.jsonl
├── metrics_C.jsonl
├── metrics_D.jsonl
└── nlp_luatgiaothong_results_<timestamp>.zip

================================================================================
LOCAL DEMO (app_backend.py + app_frontend.html)
================================================================================

REQUIREMENTS
- Python >= 3.9
- RAM: 8–12 GB (CPU) or VRAM 4–6 GB (NVIDIA GPU)

INSTALLATION
pip install -r requirements.txt

RUN
python app_backend.py

Then open:
http://localhost:8000

DEMO FEATURES
- Select 1 of 4 configurations
- Adjust retrieve top-k
- View RAG sources
- 6 sample questions
- Enter to send, Shift+Enter for newline

================================================================================
ESTIMATED RUNTIME
================================================================================

data.ipynb (Colab T4)
- Data cleaning: ~15–20 minutes
- Chunking: ~10–15 minutes
- QA generation: ~30–45 minutes
- TOTAL: ~1–1.5 hours

source.ipynb (Kaggle T4)
- Data + FAISS: ~20–30 minutes
- Fine-tuning: ~45–60 minutes
- 4 configurations: ~2–3 hours
- Metrics + plots: ~20–30 minutes
- TOTAL: ~4–5 hours

================================================================================
IMPORTANT NOTES
================================================================================

1. Follow the correct order:
   data.ipynb → upload data to Kaggle → source.ipynb

2. test_manual_50.jsonl must contain completed "output" fields
   before running Part F.

3. Kaggle sessions expire after 9 hours.
   It is recommended to run Parts F–G continuously.

4. embeddings_cache.npy (~400–800 MB) is stored in
   /kaggle/working/
   and will be lost in a new session unless added to the dataset.

5. To push the adapter to HuggingFace Hub (optional):
   Fill CFG.hf_repo_id and HF_TOKEN in Cell 15.
