import torch


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader, 
    criterion: torch.nn.Module, 
    optimizer: torch.optim.Optimizer, 
    device: torch.device
) -> tuple[float, int, int]:
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()

        outputs = model(input_ids)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()
        
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total += batch_size

        predicted = torch.argmax(outputs, dim=1)

        correct += (predicted == labels).sum().item()

    return total_loss, correct, total
