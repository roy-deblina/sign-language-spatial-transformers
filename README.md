# Transformer-Based Sign Language Recognition: Spatial Modeling Pipeline

This repository hosts the **Transformer-Based Spatial Modeling & Feature Extraction Engine** (Stage 3) of a comprehensive, multi-stage Sign Language Recognition (SLR) research workflow. 

The objective of this pipeline is to evaluate how global self-attention mechanisms capture fine-grained hand morphology compared to traditional CNN baselines, and to serve as an optimized spatial feature cache for upstream temporal sequence models.

## 🛠️ My Role & Contributions
Within this project, I owned the design, optimization, and evaluation of the transformer-family spatial modeling architectures, which include:
- **Vision Transformer (ViT-B/16) Implementation:** Re-engineered the classification head for 29-class ASL Alphabet recognition, managing both comprehensive full fine-tuning and parameter-efficient training regimes.
- **Convolutional Vision Transformer (CvT-13) Integration:** Implemented the hybrid architecture via Hugging Face/timm, leveraging convolutional token embeddings and convolutional projections to combine local spatial inductive biases with global self-attention.
- **Frozen-Backbone Feature Caching Engine:** Programmed an in-memory optimization loop (`nn.Identity()` decoupled routing) to pass sequence profiles through frozen trunks once, caching dense spatial embedding arrays directly to disk—reducing downstream epoch latency by orders of magnitude.
- **Sequential Feature Engineering Pipeline:** Built the uniform temporal video feature extraction framework that downsamples variable dynamic clips into 16-frame tensor blocks, saving serialized embedding sequences (`.pt`) for sequence models.

## 📁 Contained Work & Notebooks
- `stage3_deblina_asl_static_transformers_vit_v1.html`: Implementation, caching structures, and evaluation runs for the baseline ViT-B/16 model.
- `stage3_deblina_asl_static_transformers_cvt_v1.html`: Hybrid convolutional-transformer architecture deployment, attention map configurations, and metrics export.
- `stage3_deblina_wlasl_feature_extraction_v1.html`: Frame realignment, deterministic evaluation routing, and serialization of compressed video tensors for dynamic modeling.

## 📊 Experimental Results (Static ASL Alphabet)
| Architecture | Test Accuracy | Macro Precision | Macro F1 | Active Trainable Parameters |
| :--- | :---: | :---: | :---: | :---: |
| **ViT-B/16** | 98.73% | 98.77% | 98.77% | 22,301 (Frozen Trunk) |
| **CvT-13** | 96.80% | 96.90% | 96.89% | 11,165 (Frozen Trunk) |

## ⚙️ Core Pipeline Constraints & Dependencies
- **Data Integrity:** Operates downstream of official stratified splits (`asl_train.csv`, `asl_val.csv`, `asl_test.csv`) to eliminate target leakage and ensure absolute benchmark fairness.
- **Input Pipeline Consolidation:** Ingests raw profiles dynamically via a centralized data loader utility (`src.data.dataloaders`), keeping image profiles unified at 224x224 RGB dimensions with standard ImageNet normalization curves.# sign-language-spatial-transformers
Transformer-based spatial modeling for sign language recognition using ViT-B/16 and hybrid CvT-13 on the ASL Alphabet dataset. Evaluates global self-attention vs. convolutional inductive biases. Features downstream feature extraction and frozen-backbone caching to materialize sequence embeddings for temporal WLASL modeling.
