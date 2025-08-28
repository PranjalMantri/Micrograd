# Micrograd

Micrograd is a minimalistic, educational deep learning framework written in pure Python. It implements automatic differentiation (autograd) and a simple neural network library from scratch, making it an excellent resource for learning the inner workings of modern machine learning libraries.

## Features

- **Autograd Engine**: Backpropagation and gradient computation for scalar-valued functions.
- **Neural Network Module**: Easily build and train neural networks using a simple API.
- **No Dependencies**: Micrograd is dependency-free and runs on any Python 3.x environment.
- **Readable & Compact Code**: The entire engine and neural network code fits in just a few files, making it easy to understand and extend.
- **Educational Examples**: Includes demo scripts to showcase training and inference.

## Project Structure

```
Micrograd/
├── micrograd/
│   ├── engine.py      # Core autograd engine
│   ├── nn.py          # Neural network layers and models
├── examples/
│   └── demo.py        # Example usage and training demo
└── README.md
```

## Getting Started

1. **Clone the repository**
2. **Run the demo**:

```bash
python -m examples.demo
```

This command will execute the demo script, showcasing how to build and train a neural network using Micrograd.

## Why Micrograd?

- **Learn by Doing**: Perfect for students, educators, and anyone curious about how deep learning frameworks work under the hood.
- **Extensible**: Use as a base to experiment with new ideas in autograd and neural network design.
- **Impressive Simplicity**: The entire framework is less than 300 lines of code, yet powerful enough to train neural networks.
