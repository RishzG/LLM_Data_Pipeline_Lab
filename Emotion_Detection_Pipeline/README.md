# 🎭 Emotion Detection Data Pipeline

## Building Empathetic AI — Teaching Machines to Understand Human Emotions

---

##  Overview

This lab implements a **production-ready data pipeline for emotion classification**, applying the core concepts learned from the [LLM_Data_Pipeline](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/LLM_Data_Pipeline) lab. We transform raw text into batched tensors ready for training an emotion detection model.

 In a world where AI increasingly interacts with humans, understanding emotion is crucial. From mental health chatbots that detect distress, to customer service systems that recognize frustration, to content moderation tools that identify harmful sentiment  emotion detection is the foundation of empathetic AI.

---

##  What We Learned from the Original Lab

The [LLM_Data_Pipeline](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/LLM_Data_Pipeline) lab taught us essential patterns for building data pipelines:

| Concept | Original Lab | Applied Here |
|---------|--------------|--------------|
| **Dataset Loading** | `load_dataset("wikitext", ...)` | `load_dataset("dair-ai/emotion", ...)` |
| **Tokenization** | GPT-2 tokenizer for language modeling | DistilBERT tokenizer for classification |
| **Batched Processing** | `.map(tokenize_fn, batched=True)` | Same pattern, but with truncation/padding |
| **DataLoader + Collate** | Custom collate for LM (labels = input_ids) | Custom collate for classification (labels from dataset) |
| **Streaming Mode** | `streaming=True` for memory efficiency | Same implementation for scalable emotion detection |
| **IterableDataset** | `StreamingLMIterableDataset` wrapper | `EmotionStreamingDataset` wrapper |
| **Multi-Process Loading** | Manual sharding with modulo indexing | Similar implementation for parallel emotion processing |

---

##  Key Adaptations for Emotion Classification

### 1. From Language Modeling to Classification

The fundamental difference lies in how we prepare data for each task:

**Original LLM Pipeline (Language Modeling):**
- **Goal:** Train model to predict the next token (self-supervised)
- **Data:** Continuous text (WikiText articles)
- **Process:** Concatenate ALL text → chunk into 128-token blocks
- **Labels:** `labels = input_ids` (model learns to predict next token)
- **Why chunking?** LMs need long continuous sequences to learn context across sentence boundaries

```
WikiText: "The king went to..." + "...the castle. He saw..." + "...a dragon."
         → Concatenate → [tok1, tok2, ..., tok500] 
         → Chunk into [128][128][128]...
         → Each chunk: labels = input_ids (self-supervised)
```

**Our Emotion Pipeline (Classification):**
- **Goal:** Classify each text into 1 of 6 emotion categories (supervised)
- **Data:** Independent tweets/messages (each already has a label)
- **Process:** Each text stays separate → pad/truncate to 128 tokens
- **Labels:** Come from dataset (`label` column: 0-5 for emotions)
- **Why NO chunking?** Each tweet is a complete unit with its own emotion; concatenating would mix different emotions

```
Emotion Dataset:
  "I feel so happy today!" [JOY]   → Tokenize+Pad → [128 tokens] → Label: 1
  "This makes me angry"   [ANGER] → Tokenize+Pad → [128 tokens] → Label: 3
  → Each example stays independent (supervised classification)
```

**Key Insight:** Both are LLM data pipelines (preparing data for transformer models), but the *task* determines preprocessing strategy.

### 2. From GPT-2 to DistilBERT

**Original:** Causal language model tokenizer (no pad token by default)

**Adapted:** Encoder model tokenizer (has pad token, better for classification)

### 3. Added Monitoring with Weights & Biases

The original lab had no monitoring. We added W&B to track:
- Emotion distribution per batch
- Throughput (examples/second)
- Pipeline health metrics

---

##  Lab Structure

```
Emotion_Detection_Pipeline/
 Lab1_Emotion_Basic.ipynb      # Basic pipeline (learn the fundamentals)
 Lab2_Emotion_Streaming.ipynb  # Streaming + W&B monitoring (scale up)
 streaming_emotion.py          # Multi-process production script
 requirements.txt              # Dependencies
 README.md                     # This file
```

---

##  Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

**Important:** For GPU training, install PyTorch with CUDA:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Run Lab1 (Complete Pipeline + Training)
Open `Lab1_Emotion_Basic.ipynb` and run all cells to learn:
- **Part 1:** Classification pipeline (pad/truncate approach)
- **Part 2:** LLM-style pipeline (concatenate → chunk with `group_texts`)
- **Part 3:** Train DistilGPT2 and generate emotional text

### 3. Run Lab2 (Streaming + Monitoring)
Open `Lab2_Emotion_Streaming.ipynb` to learn:
- Streaming data loading for memory efficiency
- Real-time W&B dashboard monitoring
- Production-ready patterns

### 4. Run Multi-Process Script
```bash
python streaming_emotion.py
```
Demonstrates parallel data loading with 4 workers.

---

##  Dataset: dair-ai/emotion

| Emotion | Label | Count | Real-World Application |
|---------|-------|-------|------------------------|
|  Sadness | 0 | ~5,000 | Mental health monitoring |
|  Joy | 1 | ~6,000 | Customer satisfaction |
|  Love | 2 | ~1,300 | Relationship analysis |
|  Anger | 3 | ~2,000 | Content moderation |
|  Fear | 4 | ~1,000 | Crisis detection |
|  Surprise | 5 | ~600 | Trend analysis |

---

##  This lab summary:

This lab directly builds on [LLM_Data_Pipeline](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/LLM_Data_Pipeline):

| File name | Key Changes |
|----------------|-------------|
| `Lab1_Emotion_Basic.ipynb` | **Part 1:** Classification pipeline (DistilBERT tokenizer, pad/truncate) <br> **Part 2:** LLM pipeline with `group_texts` chunking <br> **Part 3:** Train DistilGPT2 + text generation |
| `Lab2_Emotion_Streaming.ipynb` | Added W&B monitoring, streaming with emotion dataset |
| `streaming_emotion.py` | Multi-process data loading with manual sharding |

---

##  Technologies Used

- **Hugging Face Datasets** — Dataset loading and streaming
- **Hugging Face Transformers** — DistilBERT tokenizer + DistilGPT2 for generation
- **PyTorch** — DataLoader, IterableDataset, GPU training
- **Weights & Biases** — Experiment tracking and monitoring

---

##  References

- Original Lab: [LLM_Data_Pipeline](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/LLM_Data_Pipeline)
- Dataset: [dair-ai/emotion on Hugging Face](https://huggingface.co/datasets/dair-ai/emotion)
- Classification Model: [distilbert-base-uncased](https://huggingface.co/distilbert-base-uncased)
- Generation Model: [distilgpt2](https://huggingface.co/distilgpt2)

---

*Building empathetic AI, one emotion at a time.* 
