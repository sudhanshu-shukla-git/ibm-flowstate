# Time Series Forecasting with FlowState

A comprehensive Jupyter notebook demonstrating **FlowState**, a state-space model for time series forecasting with sampling-rate invariance, using IBM's Granite-TSFM toolkit.

## 📋 Overview

This repository contains a complete guide to using FlowState for time series forecasting, including:
- ✅ Step-by-step installation instructions for multiple platforms
- ✅ Basic forecasting with `ibm-granite/granite-timeseries-flowstate-r1`
- ✅ Research model usage with `ibm-research/flowstate`
- ✅ Memory management for GPU/MPS devices
- ✅ Model comparison and evaluation
- ✅ Troubleshooting common issues

## 🎯 Quick Start

### Prerequisites
- **Python 3.13.7** (required for granite-tsfm compatibility)
- **pip** package manager
- GPU/Apple Silicon optional (CPU fallback supported)

### Platform-Specific Setup

> **⚠️ Important**: For best compatibility with FlowState, **clone and install from the granite-tsfm repository** rather than using pre-built wheels. Follow the setup instructions below for your platform.

#### macOS/Linux
```bash
# Create virtual environment
/opt/homebrew/bin/python3.13 -m venv .venv --prompt "(flowstate)"

# Activate environment
source .venv/bin/activate

# Install dependencies
cd granite-tsfm
pip install -e .
pip install matplotlib
```

#### Windows
```cmd
# Create virtual environment (install Python 3.13 first from python.org)
python -m venv .venv --prompt (flowstate)

# Activate environment
.venv\Scripts\activate

# Upgrade pip (recommended)
python -m pip install --upgrade pip

# Clone the granite-tsfm repository
git clone https://github.com/ibm-granite/granite-tsfm.git

# Install dependencies from the cloned repository
cd granite-tsfm
pip install -e .
pip install matplotlib
```

#### Databricks
```python
# Step 1: Clone the granite-tsfm repository
%sh cd /Workspace && git clone https://github.com/ibm-granite/granite-tsfm.git

# Step 2: Install from the cloned repository
%pip install -e /Workspace/granite-tsfm --quiet
%pip install matplotlib ipywidgets --quiet
dbutils.library.restartPython()

# Alternative (if above doesn't work):\n# Upload this notebook to Databricks workspace\n# Then in a cell, run:\n# %pip install granite-tsfm --quiet\n# %pip install matplotlib ipywidgets --quiet\n# dbutils.library.restartPython()\n```\n\n### Why Clone the Repository?\n\nInstalling from the cloned repository in editable mode (`pip install -e .`) ensures:\n- ✅ **Latest code**: Access to latest bug fixes and features\n- ✅ **Consistency**: Same setup across all platforms (macOS, Windows, Databricks)\n- ✅ **Compatibility**: Avoids version mismatches between wheels and dependencies\n- ✅ **Development**: Easy to modify or debug the source code if needed\n\n**Direct package installation** (`pip install granite-tsfm`) works but may have version conflicts or miss recent updates.\n\n## 📚 Notebook Contents

### Part 1: Foundation Setup
- Environment configuration
- Device detection (CUDA/MPS/CPU)
- Model initialization
- Batch size optimization for memory safety

### Part 2: Basic Forecasting
- Loading sample data from HuggingFace
- Making predictions with `ibm-granite` model
- Visualization of forecast results
- Understanding forecast output format

### Part 3: Memory Management
- Troubleshooting MPS/GPU out-of-memory errors
- Batch processing strategies
- Memory optimization techniques
- Device selection guidelines

### Part 4: Research Model
- Loading `ibm-research/flowstate` (non-commercial)
- Advanced forecasting with research checkpoint
- Output shape handling for different model versions
- Comparison with production models

### Part 5: Model Evaluation
- Side-by-side model comparison
- Quantitative metrics (MSE, MAE, correlation)
- Visualization of competing forecasts
- Performance analysis

## 🚀 Features Demonstrated

### Models
| Model | Status | Use Case | License |
|-------|--------|----------|---------|
| `ibm-granite/granite-timeseries-flowstate-r1` | Production | Commercial use | Apache 2.0 |
| `ibm-research/flowstate` | Research | Benchmarking | Non-commercial |

### Key Capabilities
- ✅ Time series forecasting at various horizons
- ✅ Probabilistic forecasts (quantile outputs)
- ✅ Sampling-rate invariant predictions
- ✅ Support for multivariate time series
- ✅ GPU/MPS acceleration
- ✅ Memory-efficient batch processing

## 🛠️ Device Support

### Automatic Detection
The notebook automatically selects the best available device:
```
CUDA (NVIDIA GPU) > MPS (Apple Silicon) > CPU
```

### Manual Override
```python
device = "cpu"  # Force CPU usage
device = "mps"  # Force Apple Silicon
device = "cuda" # Force NVIDIA GPU
```

## 📊 Data Format

### Input
- **Shape**: `(context_length, batch_size, num_channels)` or `(batch_size, context_length, num_channels)`
- **Type**: `torch.Tensor`
- **Device**: Same as model device

### Output
- **prediction_outputs**: Point forecasts (mean predictions)
- **quantile_outputs**: Probabilistic forecasts (9 quantiles from 0.1 to 0.9)
- **Shape**: `(batch_size, quantiles, forecast_length, channels)` or `(batch_size, forecast_length, channels)`

## 🐛 Troubleshooting

### "Torch not compiled with CUDA enabled"
**Solution**: Use CPU or MPS (automatic fallback enabled)
```python
device = "cpu"
```

### MPS out of memory error
**Solution**: Reduce batch size or context length
```python
batch_size = 2  # Was 4
num_samples = 2  # Was 4
```

### Model download fails
**Solution**: Check HuggingFace token and internet connection
```bash
huggingface-cli login  # Set your HuggingFace token
```

### "tuple index out of range"
**Solution**: Output shape differs between model versions. Check printed shape in cell output.

## 📖 Usage Example

```python
import torch
from tsfm_public import FlowStateForPrediction

# Load model
model = FlowStateForPrediction.from_pretrained(
    "ibm-granite/granite-timeseries-flowstate-r1"
).to("cpu")

# Create sample data
context = torch.randn(100, 10, 1)  # (context_length, batch_size, channels)

# Make forecast
forecast = model(
    context,
    prediction_length=48,
    batch_first=False,
    scale_factor=1.0
)

# Extract median forecast
median_forecast = forecast.quantile_outputs[:, 4, :, :]
```

## 📚 References

- **Paper**: [FlowState: Sampling Rate Invariant Time Series Forecasting](https://arxiv.org/abs/2508.05287)
  - Authors: L. Graf, T. Ortner, S. Woźniak, A. Pantazi
  - Date: August 7, 2025

- **Model Hub**: [IBM Granite TSFM](https://huggingface.co/ibm-granite)
  
- **Documentation**: [granite-tsfm GitHub](https://github.com/ibm-granite/granite-tsfm)

## 🏆 Requirements

```
granite-tsfm==0.3.6+
transformers>=4.57.6,<5
torch>=2.10,<2.11
python>=3.11,<3.14
matplotlib>=3.0
huggingface-hub>=0.36
```

## 💾 Installation Debugging

### Verify Installation
```python
from tsfm_public import FlowStateForPrediction
print("✓ Installation successful!")
```

### Check Device Availability
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"MPS available: {torch.mps.is_available()}")
print(f"Device: {'cuda' if torch.cuda.is_available() else 'mps' if torch.mps.is_available() else 'cpu'}")
```

## 📝 Notebook Structure

| Section | Cells | Purpose |
|---------|-------|---------|
| Setup Instructions | 1-3 | Installation guides for different platforms |
| Environment Setup | 4-10 | Imports, device detection, configuration |
| Granite Model | 11-20 | Basic forecasting with production model |
| Memory Management | 21-23 | Memory optimization strategies |
| Research Model | 24-28 | Advanced research model usage |
| Comparison | 29-32 | Model comparison and evaluation |

## 🔐 License & Attribution

- **Notebook**: MIT License
- **FlowState Model**: Check IBM Granite license
- **ibm-granite Models**: Apache 2.0 (commercial use allowed)
- **ibm-research Models**: Research use only (non-commercial)

## 🤝 Contributing

To improve this notebook:
1. Test on your platform
2. Report issues with device/memory
3. Share example use cases
4. Suggest documentation improvements

## 📧 Support

For issues specific to:
- **FlowState Model**: See [IBM Granite GitHub Issues](https://github.com/ibm-granite/granite-tsfm/issues)
- **HuggingFace Models**: See model cards on [HuggingFace Hub](https://huggingface.co/ibm-granite)
- **This Notebook**: Create an issue in this repository

## 🎓 Learning Resources

1. **Start Here**: Run cells 1-10 for basic setup
2. **First Forecast**: Run cells 11-20 for your first prediction
3. **Optimization**: Run cells 21-23 if experiencing memory issues
4. **Advanced**: Run cells 24-32 for research model comparison

## ⚡ Performance Tips

| Scenario | Optimization |
|----------|--------------|
| **MPS (Mac)** | Reduce batch_size to 2-4 |
| **CPU Only** | Use prediction_length ≤ 48 |
| **CUDA GPU** | Increase batch_size for speed |
| **Low Memory** | Process data in chunks |
| **Fast Inference** | Use prediction_length ≤ 96 |

## 🔄 Version History

- **v1.0** (March 31, 2026): Initial release
  - Support for both granite and research models
  - Multi-platform setup instructions
  - Comprehensive troubleshooting guide
  - Memory optimization examples

## 🎯 Next Steps

1. ✅ Clone this repository
2. ✅ Follow platform-specific setup
3. ✅ Run cells sequentially (1-32)
4. ✅ Experiment with your own data
5. ✅ Compare model predictions
6. ✅ Optimize for your hardware

---

**Last Updated**: March 31, 2026  
**Tested On**: Python 3.13.7, macOS/Windows/Databricks  
**Status**: ✅ Production Ready
