# Convolutional Neural Network for Digit Recognition

A convolutional neural network (CNN) implemented to recognize handwritten digits from the MNIST dataset. The model learns to classify images of digits (0–9) by extracting spatial features using convolutional layers.

## Overview

This project trains a CNN to perform image classification on the MNIST handwritten digit dataset. The network processes grayscale images of digits and predicts the correct label using learned feature representations from convolutional and fully connected layers.

## Features

- Image classification using a convolutional neural network  
- Training and evaluation on the MNIST dataset  
- Feature extraction through convolution and pooling layers  
- Digit classification for numbers 0–9  

## Example

```python
train_loader, test_loader = getDataloaders(visualize=True)
model = SimpleCNN()
train(model, train_loader, test_loader)
```

Acknowledgement

This project was developed as part of a university assignment for **CS 435 - Applied Deep Learning** at Oregon State University.
