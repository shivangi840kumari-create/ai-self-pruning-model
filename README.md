# ai-self-pruning-model
# Self-Pruning Neural Network

## Overview

This project implements a **Self-Pruning Neural Network** using PyTorch. The model is designed to automatically identify and remove less important weights during the training process using a learnable gating mechanism and sparsity regularization.

Traditional neural networks often contain redundant parameters, which increase computational cost and memory usage. This project addresses that problem by enabling the network to dynamically prune its own connections while maintaining classification performance.

The model is trained on the **CIFAR-10 dataset**, and experiments are conducted using different sparsity regularization strengths (lambda values) to analyze the trade-off between model accuracy and network sparsity.

---

## Problem Statement

Large neural networks require significant memory and computational resources, making deployment difficult on resource-constrained systems. Conventional pruning methods are typically applied after training, which adds additional processing steps.

The objective of this project is to design and implement a neural network that can automatically prune unnecessary connections during training using a sparsity-driven optimization approach.

---

## Objectives

* Implement a custom neural network layer with pruning capability
* Introduce a learnable gate mechanism for weight importance
* Apply L1 sparsity regularization to encourage pruning
* Train and evaluate the model on the CIFAR-10 dataset
* Measure sparsity level and classification accuracy
* Analyze the impact of different lambda values on performance

---

## Key Features

* Custom **PrunableLinear** layer implementation
* Sigmoid-based gating mechanism
* Dynamic weight pruning during training
* L1 sparsity regularization loss
* Accuracy and sparsity evaluation
* Comparison of multiple lambda values
* Visualization of gate value distribution

---

## Technologies Used

* Python
* PyTorch
* NumPy
* Matplotlib
* Torchvision

---

## Model Architecture

Input Image (32×32×3)
→ Flatten Layer
→ Prunable Linear Layer (512 neurons)
→ ReLU Activation
→ Prunable Linear Layer (256 neurons)
→ ReLU Activation
→ Output Layer (10 classes)

---

## Loss Function

Total Loss is calculated as:

Total Loss = Classification Loss + λ × Sparsity Loss

Where:

* Classification Loss ensures prediction accuracy
* Sparsity Loss encourages pruning of unnecessary weights
* Lambda (λ) controls the pruning strength

---

## Dataset

**CIFAR-10**

The dataset contains:

* 60,000 color images
* 10 object classes
* 32×32 image size

Classes include:

* Airplane
* Automobile
* Bird
* Cat
* Deer
* Dog
* Frog
* Horse
* Ship
* Truck

## Project Structure

self-pruning-neural-network/

* self_pruning_network.py
* README.md
* requirements.txt
* results.png
* report.md

---

## How to Run the Project

Install dependencies:

pip install torch torchvision matplotlib numpy

Run the script:

python self_pruning_network.py

---

## Evaluation Metrics

The model is evaluated using:

* Classification Accuracy
* Sparsity Level (% of pruned weights)
* Gate Value Distribution

---

## Applications

* Model compression
* Edge device deployment
* Efficient deep learning systems
* Resource-constrained AI systems
* Neural network optimization

---

## Author

Your Name
B.Tech Student – Computer Science / AI / Data Science

GitHub: Your GitHub Link

---

## Future Improvements

* Implement Convolutional Neural Network (CNN) version
* Add GPU optimization
* Integrate model checkpointing
* Deploy using FastAPI
* Apply pruning to larger datasets
