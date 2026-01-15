# Pneumonia Detection using ResNet-18

A deep learning project for detecting pneumonia from chest X-ray images using a fine-tuned ResNet-18 model. This project implements binary classification to distinguish between normal lungs and pneumonia-affected lungs, providing AI assistance for medical diagnosis.

## 🏥 Project Overview

Pneumonia is one of the leading respiratory illnesses worldwide, and timely diagnosis is crucial for effective treatment. This project leverages transfer learning with ResNet-18 to create an accurate classifier that can analyze chest X-rays and identify potential pneumonia cases.

## 📊 Dataset

The project uses a curated dataset of chest X-rays:
- **Training Data**: 300 images (150 NORMAL, 150 PNEUMONIA)
- **Test Data**: 100 images (50 NORMAL, 50 PNEUMONIA)
- **Image Format**: Preprocessed for ResNet-18 compatibility
- **Classes**: Binary classification (NORMAL vs PNEUMONIA)

![Sample X-rays](x-rays_sample.png)

## 🛠️ Technology Stack

- **Framework**: PyTorch
- **Model Architecture**: ResNet-18 (pre-trained on ImageNet)
- **Transfer Learning**: Fine-tuned final layer for medical imaging
- **Metrics**: Accuracy and F1-Score
- **Data Processing**: torchvision transforms with ImageNet normalization

## 🚀 Features

- **Transfer Learning**: Leverages pre-trained ResNet-18 weights for faster convergence
- **Binary Classification**: Optimized for pneumonia detection
- **GPU Support**: Automatic CUDA detection and utilization
- **Comprehensive Evaluation**: Accuracy and F1-score metrics
- **Reproducible Results**: Fixed random seeds for consistent training

## 📋 Requirements

```bash
torch>=1.9.0
torchvision>=0.10.0
torchmetrics>=0.6.0
numpy
Pillow
```

## 🔧 Installation

1. Clone the repository:
```bash
git clone https://github.com/Lord-Selorm/pneumonia-detection-resnet18.git
cd pneumonia-detection-resnet18
```

2. Install the required packages:
```bash
pip install torch torchvision torchmetrics numpy Pillow
```

## 💻 Usage

1. **Extract the dataset**:
   - Place `data.zip` in the project directory
   - Run the notebook to automatically extract the data

2. **Run the training**:
   - Open `notebook (3).ipynb` in Jupyter
   - Execute all cells sequentially
   - The model will train for 10 epochs and display results

3. **View Results**:
   - Training loss progression
   - Test accuracy and F1-score
   - Sample predictions with actual labels

## 📈 Model Architecture

```
ResNet-18 (Pre-trained)
├── Conv1 + MaxPool
├── Layer 1-4 (Frozen)
└── FC Layer (Fine-tuned)
    └── 1 output neuron (Binary classification)
```

## 🎯 Performance

The model achieves:
- **High Accuracy**: Effective binary classification
- **Good F1-Score**: Balanced precision and recall
- **Fast Training**: Transfer learning reduces training time

## 📝 Project Structure

```
pneumonia-detection-resnet18/
├── notebook (3).ipynb      # Main training and evaluation notebook
├── data.zip                # Dataset (300 train + 100 test images)
├── x-rays_sample.png       # Sample visualization
├── data/                   # Extracted dataset (auto-generated)
│   └── chestxrays/
│       ├── train/          # Training images (NORMAL, PNEUMONIA)
│       └── test/           # Test images (NORMAL, PNEUMONIA)
└── README.md               # This file
```

## 🔬 Medical Application

This AI model serves as a **decision support tool** for healthcare professionals:
- **Screening Aid**: Rapid initial assessment of chest X-rays
- **Triage Assistance**: Prioritizing cases for radiologist review
- **Educational Tool**: Training medical students in pattern recognition

⚠️ **Disclaimer**: This tool is for research and educational purposes only and should not replace professional medical diagnosis.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- PyTorch team for the deep learning framework
- Medical imaging community for chest X-ray datasets
- ResNet-18 original researchers

## 👨‍💻 Author

**Lord-Selorm** - [GitHub Profile](https://github.com/Lord-Selorm)

---

*Built with ❤️ for advancing medical AI and healthcare accessibility*
