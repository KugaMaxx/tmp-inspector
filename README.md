# An AR System for On-Site Fire Safety Inspection

Fire Augmented Inspection with Reasoning Expertise system (FAIRE) is xxx.

## 🚀 Quick Start

### Installation

Clone the repository to your local machine:

```bash
# Clone the repository
git clone <repository-url>
```

### Out-of-the-box Usage

Copy or move the `app` folder to xxx

Please refer to [unity samples](https://github.com/oculus-samples/Unity-PassthroughCameraApiSamples).

## 🔭 Advanced Exploration

For who want to explore the system in depth, please follow the steps below.

### Setup Environment

Install the required dependencies with a virtual environment:

```bash
# Create a virtual environment with conda:
conda create -n <env_name> python=3.12

# Activate the virtual environment:
conda activate <env_name>

# Install dependencies
pip install -r requirements.txt
```

**Note 1:** Please also make sure to install the [PyTorch](https://pytorch.org/get-started/locally/) (≥2.0)
 with compatible [CUDA](https://developer.nvidia.com/cuda-downloads) (≥13.0) for your system.

### Module Examples

In our proposed system, we develop several modules to facilitate the inspection
 process. Please find the instructions for each corresponding module below.

- **[Automated Dataset Synthesis Pipeline](modules/image_gen/)**  
    Use LoRA to fine-tune a Qwen-Image-2.1 model for generating synthetic images and corresponding labels for constructing a specific object detection dataset.

- **[Clause-Aware Retrieval-Augmented Generation](modules/agentic_rag/)**  
    Build a RAG system designed for effectively indexing codes and regulations, then generate responses based on the multi-hop retrieved information.

- **[Multi-Object Detection Model Training](modules/object_det)**  
    Learn how to train a YOLOv11 model for fire safety inspection task, and export the model to ONNX format for AR headset deployment.

## 📚 BibTeX

If you find this repository useful in your research, please cite our work:
```bibtex
@article{ding2027faire,
  title = {xxx},
  author={Ding, Saizhe and xxx},
}
```

## 🙏 Acknowledgement

We would like to thank [Tianyu FAN](mailto:tian-yu.fan@connect.polyu.hk) for his 
 valuable insights and support in this project.