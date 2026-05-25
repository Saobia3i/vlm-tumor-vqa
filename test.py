import torch
import wandb

# W&B init
wandb.init(project="vlm-tumor", name="linear-regression-test")

w = torch.tensor([0.0], requires_grad=True)
optimizer = torch.optim.SGD([w], lr=0.01)

for i in range(200):
    x    = torch.tensor([2.0])
    pred = w * x
    loss = (pred - 10.0) ** 2

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # এই line টাই W&B এ data পাঠায়
    wandb.log({"loss": loss.item(), "w": w.item(), "step": i})

    if i % 50 == 0:
        print(f"Step {i} | w={w.item():.4f} | loss={loss.item():.4f}")

wandb.finish()
print(f"Learned w: {w.item():.4f}")