from micrograd.engine import Value
from micrograd.nn import MLP

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]
ys = [1.0, -1.0, -1.0, 1.0]
ys = [Value(y) for y in ys]

# Input layer - 3 neurons
# 2 Hidden layers - 4 neurons each
# Output layer - 1 neuron

model = MLP(3, [4, 4, 1])

print("Initial predictions:")
for x in xs:
    print(model(x))


epochs = 20
lr = 0.05

for epoch in range(1, epochs + 1):
    # forward pass
    ypred = [model(x) for x in xs]
    loss = sum(((ygt - yout) ** 2 for ygt, yout in zip(ys, ypred)), Value(0.0))

    # backward pass
    # set grad to 0 because we increment it every time so we dont want accumulation
    for p in model.parameters():
        p.grad = 0.0
    loss.backward()

    # update weights
    for p in model.parameters():
        p.data -= lr * p.grad

    print(f"Epoch {epoch:02d} | Loss: {loss.data:.4f}")

print("\nFinal predictions:")
for x, y_true in zip(xs, ys):
    y_pred = model(x)
    print(f"Input: {x} | Pred: {y_pred.data:.4f} | Target: {y_true.data}")
