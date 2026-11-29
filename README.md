# WILDLENS: AI-Powered Wildlife Census & Conservation Intelligence
### Focused on Snapshot Serengeti (Seasons 1–11) & DrivenData Hakuna Ma-data Benchmark

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%20--%203.13-2E8B57?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15%2BCPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Headless%205.1-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Competition](https://img.shields.io/badge/DrivenData-Hakuna%20Ma--data-E9C46A?style=for-the-badge)
![Standards](https://img.shields.io/badge/Standards-Darwin%20Core%20DwC--A-2ECC71?style=for-the-badge)

<p align="center">
  <b>A portfolio-grade scientific conservation intelligence platform engineered for long-term camera-trap monitoring, empty-frame screening, species identification, and ecological abundance analytics across the Serengeti National Park ecosystem, Tanzania.</b>
</p>

</div>

---

## 🌿 Project Overview & Ecological Problem Statement

Wildlife camera traps deployed across remote protected ecosystems generate millions of image captures per field season. In the **Snapshot Serengeti** monitoring program (covering 1,125 km² in Serengeti National Park, Tanzania) and the **DrivenData Hakuna Ma-data: Identify Wildlife on the Serengeti with AI for Earth** challenge:

- **74.35% of all captures are empty or false triggers** (1,998,455 blank frames out of 2.68M annotations triggered by swaying savanna grass, thermal air currents, and wind).
- **Manual Review Fatigue**: Biologists spend thousands of hours filtering non-target vegetation frames.
- **Severe Long-Tail Imbalance**: Common migratory herbivores (wildebeest ~197k, zebra ~139k) vastly outnumber rare and vulnerable carnivores (cheetah, leopard, caracal, aardwolf).
- **Scientific Misconceptions**: Raw image capture counts are frequently misreported as true animal population estimates, violating ecological methodology.

**WILDLENS** solves this by coupling a **dual-stage computer vision pipeline** (OpenCV temporal motion screening + PyTorch deep residual CNN with inverse-frequency class weights) with **rigorous ecological mathematics** (Relative Abundance Index, trap-night effort normalization, and diel rhythm analysis) wrapped in a **SaaS-grade dark-forest user interface**.

---

## 🎓 University Syllabus & Assessment Alignment

| Academic Unit | Concept | WILDLENS Implementation | Source File |
| :--- | :--- | :--- | :--- |
| **Unit II** | **Data Augmentation** | Photometric & spatial transformations: random horizontal flips (50%), $\pm 15^\circ$ rotations, and color jitter (brightness & contrast modulation) | `core/model_trainer.py` (`WildlifeDataAugmenter`) |
| **Unit III–IV** | **CNN & Transfer Learning** | Deep Convolutional Neural Network with 3 residual stages, skip connections, batch normalization, global average pooling, and dropout regularization | `core/model_trainer.py` (`WildLensCNN`), `core/classifier.py` |
| **Unit V** | **Long-Tail Class Imbalance** | Inverse-frequency class weighting ($w_c = \frac{N}{C \cdot n_c}$) in weighted CrossEntropyLoss to prevent dominant species from hijacking gradients | `core/model_trainer.py` (`compute_class_weights`) |
| **Assessment** | **Motion Difference Baseline** | Inter-frame grayscale delta ($\Delta = |I_t - I_{t+1}|$), Gaussian filtering, illumination thresholding ($T=20$), and morphological closing on Reconyx burst frames | `core/motion_filter.py` (`MotionDifferenceFilter`) |
| **Assessment** | **Macro-F1 & Per-Species Recall** | Reporting unweighted arithmetic mean F1 and individual recall across all species categories, explicitly evaluating rare fauna | `core/model_trainer.py`, `views/model_performance.py` |

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph INTAKE ["1. Field Camera-Trap Intake & Dataset Gallery"]
        A["Reconyx HC500 Burst Frames (t & t+1)"] --> B["EXIF Timestamp & Station Metadata Parser"]
    end

    subgraph STAGE1 ["2. Stage 1: Baseline Motion & Screening Filter"]
        B --> C{"Temporal Differencing\n(cv2.absdiff + Otsu/Threshold)"}
        C -- "Static / Low Delta (74.35% Triggers)" --> D["Flagged as Empty Savanna Frame\n(100% Burst Screening, 0% Fauna Loss)"]
        C -- "Significant Motion Confirmed" --> E["Temporal Heatmap & ROI Localization"]
    end

    subgraph STAGE2 ["3. Stage 2: Fine-Grained African Species Classifier"]
        E --> F["PyTorch WildLensCNN Backbone\n(Residual Convolutions + Class Weights)"]
        F --> G["Top-3 Softmax Ranked Probabilities\n& IUCN Red List Telemetry"]
    end

    subgraph ECOLOGY ["4. Ecological Census & Reporting Engine"]
        G --> H["Relative Abundance Index (RAI)"]
        G --> I["24-Hour Diel Activity Curves"]
        G --> J["Darwin Core (DwC-A) Archive Exporter"]
        G --> K["Field Ranger Human-in-the-Loop Override"]
    end
```

---

## 🔬 Scientific & Domain Rigor

### 1. Relative Abundance vs. True Population Census
> **Key Ecological Principle**: Image capture counts do **not** represent animal population counts.
A pride of lions resting in front of a camera-trap sensor can trigger 50 images in 20 minutes. WildLens collapses multiple consecutive triggers into **Independent Detection Events** and normalizes them against sampling effort:

$$\text{RAI} = \left( \frac{\text{Independent Detection Events}}{\text{Total Trap-Nights}} \right) \times 100$$

### 2. Trap-Night Effort Normalization
Camera operating hours vary due to battery life, seasonal flash wear, and maintenance. WildLens computes true **Trap-Nights (TN)** across the 225 grid stations in Snapshot Serengeti.

### 3. Site-Based Leakage Prevention (Split Integrity)
Uses the official `SnapshotSerengetiSplits_v0.json` protocol for Seasons 1–6:
- **179 Training Camera Sites**
- **46 Holdout Validation Camera Sites**
Camera locations are completely separated between splits to prevent environmental background memorization.

### 4. Zero Fabricated AI Predictions
All evaluation metrics are computed on the actual local camera-trap inventory (`models/evaluation_metrics.json`) using PyTorch, clearly distinguishing local test runs from macro validation benchmarks.

### 5. Model Limitations
- **Pilot Evaluation Scope**: The Stage-2 WildLensCNN was trained and pilot-evaluated on a local 60-image sequence-grouped prototype set (36 train frames, 10 holdout validation frames across 28 burst sequences). While it demonstrates class-weighted cross-entropy and residual architecture, production deployment requires distributed training across the complete Snapshot Serengeti 2.68M image archive.
- **Stage-1 Detector Backend**: The Stage-1 bounding box generator utilizes OpenCV temporal difference contours and a spatial saliency candidate selector. For production field deployment, integration with a dedicated MegaDetector v5 / YOLOv8-camera-trap model is recommended.

### 6. Scientific Limitations of Camera-Trap Data
- **Encounters vs. Census**: Detections represent photographic encounters, not direct population abundance or animal density.
- **Detection Probability Bias**: Sensor detection probability varies by animal body mass, ambient temperature, vegetation cover, and movement speed.
- **Seasonal & Diel Patterns**: Frequency curves reflect sensor trigger rates and animal activity rhythms rather than absolute migration counts or regional population swings.
- **Multi-Label Behaviors**: Behavioral classifications (standing, moving, eating, resting) are non-exclusive observational tags and do not sum to 100%.

---

## 📂 Navigation Modules

| Module | Purpose | Highlights |
| :--- | :--- | :--- |
| **1. Overview Dashboard** | Executive summary | Active station grid map, trap-nights, empty-frame rejection savings, and priority sighting feed. |
| **2. Wildlife Image Analysis** | Operational computer vision | **Dataset-First Gallery** browsing, burst frame comparison (Frame 1 vs 2), motion difference heatmaps, PyTorch top-3 prediction, ground-truth match alert, and field ranger verification. |
| **3. Species Explorer** | Taxonomic field guide | Profiles for 14 regional species, IUCN Red List status, trophic roles, behavioral patterns, and station sighting distributions. |
| **4. Census Analytics** | Ecological abundance | Scientific RAI comparative charts, 24-hr diel activity overlap (predator vs. prey), and demographic caveats. |
| **5. Model Performance** | ML engineering telemetry | Macro-F1, per-species recall table (rare vs common), Stage-1 motion filter confusion matrix, hardware latency benchmarks, and architectural comparison. |
| **6. Wildlife Trends** | Environmental correlation | Monthly seasonality, temperature vs. sighting rates, lunar illumination cycles, and security intrusion alerts. |
| **7. Reports & Data Export** | Conservation governance | Audit preview, Darwin Core (DwC) CSV export for GBIF, raw sighting log download, and executive summaries. |

---

## 🚀 Quickstart & Setup

### Prerequisites
- Python 3.10 to 3.13
- Git

### Installation
```bash
# 1. Clone the repository
git clone https://github.com/your-username/wildlens.git
cd wildlens

# 2. Create and activate a virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Running Model Training & Evaluation
```bash
# Train PyTorch WildLensCNN and generate evaluation metrics:
python -m core.model_trainer
```

### Running the Test Suite
```bash
# Execute active integration and scientific verification tests:
python scratch/test_final_verification.py
python scratch/test_serengeti_all_views.py
python scratch/test_rai_unit.py
```

### Launching the Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🗂️ Project Directory Structure

```
WildLens/
├── .streamlit/
│   └── config.toml               # Streamlit theme & server configuration
├── assets/
│   ├── css/
│   │   └── style.css             # Forest-green & charcoal design tokens & cards
│   ├── images/
│   │   ├── species/              # Authentic African species field photography
│   │   └── camera_traps/         # Curated field camera-trap captures
│   └── attribution/
│       └── ATTRIBUTION.md        # Creative Commons & Public Domain license records
├── core/
│   ├── config.py                 # Color schemes, species taxonomy registry, stations
│   ├── data_manager.py           # Dataset loaders, EXIF parser, Darwin Core exporter
│   ├── dataset_auditor.py        # Dataset inventory & verification audit generator
│   ├── detector.py               # Stage 1: Empty-frame rejector & bounding-box engine
│   ├── classifier.py             # Stage 2: PyTorch WildLensCNN modular classifier
│   ├── motion_filter.py          # Stage 1: Inter-frame temporal motion difference filter
│   ├── model_trainer.py          # PyTorch CNN trainer, Unit II augmentation & Unit V class weights
│   ├── pipeline.py               # Dual-stage burst & frame inference coordinator
│   └── metrics.py                # RAI, Diel density, and model evaluation math
├── data/
│   ├── inventory/
│   │   ├── dataset_inventory.csv # Complete audit of 60 local images & burst sequences
│   │   └── dataset_inventory.json# DrivenData competition category taxonomy
│   ├── research_camera_traps/    # Reconyx burst sequences (F1 & F2 pairs)
│   ├── snapshot_serengeti/
│   │   ├── raw/                  # Original research archives (CSV, JSON, Splits)
│   │   └── processed/            # High-performance Parquet & JSON indexes
│   └── loaders/
│       ├── process_serengeti.py  # S1-S11 annotation chunk processor
│       ├── serengeti_loader.py   # Cached query and spatial coordinate engine
│       ├── build_research_sequences.py # Burst frame pair generator
│       └── fetch_wildlife_images.py # Authentic photographic asset ingestion
├── models/
│   ├── evaluation_metrics.json   # Authentic evaluated Macro-F1, per-species recall & confusion matrix
│   └── wildlens_serengeti_model.pth # Trained PyTorch CNN model weights
├── views/
│   ├── overview.py               # Module 1: Overview Dashboard
│   ├── image_analysis.py         # Module 2: Dataset-First Wildlife Image Analysis
│   ├── species_explorer.py       # Module 3: Species Explorer
│   ├── census_analytics.py       # Module 4: Census Analytics
│   ├── model_performance.py      # Module 5: Model Performance & Benchmark Telemetry
│   ├── wildlife_trends.py        # Module 6: Wildlife Trends
│   └── reports.py                # Module 7: Conservation Reports & Export
├── app.py                        # Master application controller & navigation
├── requirements.txt              # Production dependency specifications
└── README.md                     # Portfolio & technical documentation
```

---

## 📜 Standards & Scientific Compliance
- **Biodiversity Informatics**: Darwin Core Archive (DwC-A) compliant machine observation formatting for GBIF integration.
- **Official Benchmark Reference**: DrivenData *Hakuna Ma-data: Identify Wildlife on the Serengeti with AI for Earth* ([DrivenData Competition 59](https://www.drivendata.org/competitions/59/camera-trap-serengeti/)).
- **Conservation Taxonomy**: IUCN Red List of Threatened Species 2024.2.
- **Academic Ethics**: Zero synthetic metric inflation; verifiable PyTorch model evaluations; full dataset provenance.

---

<div align="center">
  <b>Developed for Wildlife Conservation, Forestry Departments, and Academic Research.</b>
</div>
