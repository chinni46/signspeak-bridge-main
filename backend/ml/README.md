# Multi-Language Sign Language Recognition System

## Architecture Overview

This system implements a **one-language-per-model** design that supports ASL, ISL, BSL, and future sign languages in a scalable, maintainable architecture.

## 🏗️ Design Principles

- **Language Isolation**: Each language has its own dedicated model and dataset
- **Alphabet-Only Labels**: Class labels are A-Z only, no language prefixes
- **Scalable Structure**: Easy to add new languages without code duplication
- **Shared Architecture**: Uses the same CNN architecture across all languages
- **Deterministic Splits**: Reproducible train/val/test splits per language

## 📁 Folder Structure

```
backend/ml/
├── datasets/
│   ├── asl/
│   │   ├── A/
│   │   │   ├── img1.jpg
│   │   │   └── img2.jpg
│   │   ├── B/
│   │   └── ...
│   ├── isl/
│   │   ├── A/
│   │   ├── B/
│   │   └── ...
│   └── bsl/
│       ├── A/
│       ├── B/
│       └── ...
├── models/
│   ├── asl/
│   │   ├── model.h5
│   │   ├── labels.json
│   │   └── splits.json
│   ├── isl/
│   │   ├── model.h5
│   │   ├── labels.json
│   │   └── splits.json
│   └── bsl/
│       ├── model.h5
│       ├── labels.json
│       └── splits.json
├── train.py
├── evaluate.py
├── model.py
└── README.md
```

## 🚀 Usage

### Training

Train a model for a specific language:

```bash
# Train ASL model
python train.py --language asl

# Train ISL model  
python train.py --language isl

# Train BSL model
python train.py --language bsl
```

### Evaluation

Evaluate a trained model:

```bash
# Evaluate ASL model
python evaluate.py --language asl

# Evaluate ISL model
python evaluate.py --language isl

# Evaluate BSL model
python evaluate.py --language bsl
```

## 📊 Model Architecture

The system uses a shared CNN architecture defined in `model.py`:

- **Input**: 96x96x3 RGB images
- **Backbone**: Separable convolution blocks for CPU efficiency
- **Head**: Global average pooling + dropout + dense classifier
- **Output**: Softmax over alphabet classes (A-Z)

## 🏷️ Label Format

**Critical**: Labels are alphabet-only (A-Z), no language prefixes:

- ✅ Correct: `A`, `B`, `C`, ..., `Z`
- ❌ Incorrect: `ASL_A`, `ISL_B`, `BSL_C`

This design choice enables:
- Clean model interfaces
- Easy language switching
- Future admin dashboard integration
- Consistent prediction APIs

## 🔧 Technical Implementation

### Training Pipeline (`train.py`)

1. **Language Selection**: Accepts `--language` argument
2. **Dynamic Loading**: Loads dataset from `datasets/{language}/`
3. **Label Validation**: Ensures A-Z only labels
4. **Model Training**: Uses shared CNN architecture
5. **Language-Specific Output**: Saves to `models/{language}/`

### Evaluation Pipeline (`evaluate.py`)

1. **Model Loading**: Loads correct model based on language
2. **Metadata Reading**: Reads language-specific labels and splits
3. **Performance Metrics**: Accuracy, confusion matrix, classification report
4. **Language-Aware Output**: Displays language-specific results

## 🎯 Key Benefits

1. **Scalability**: Add new languages by creating dataset folders
2. **Maintainability**: No code duplication across languages
3. **Performance**: Independent models prevent cross-language interference
4. **Flexibility**: Easy to retrain individual languages
5. **Integration Ready**: Clean interfaces for future dashboard integration

## 🔮 Future Extensibility

The architecture supports:

- **New Languages**: Add `datasets/{new_lang}/` and train with `--language new_lang`
- **Admin Dashboard**: Easy integration via language-specific model loading
- **Model Versioning**: Language folders support multiple model versions
- **A/B Testing**: Compare models within language folders
- **Custom Architectures**: Per-language architecture customization if needed

## 🚨 Important Notes

- **Dataset Organization**: Must follow `datasets/{language}/{letter}/` structure
- **Label Format**: Only single letters A-Z, no prefixes
- **Model Isolation**: Each language is completely independent
- **Reproducibility**: Deterministic splits ensure consistent evaluation
