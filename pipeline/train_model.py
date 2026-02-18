import time
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm

from pipeline.load_dataset import ShapeDataset
from pipeline.model_builder import DynamicCNN


def train_model_dynamic(
    data_source_path: str,
    model_save_path: str,
    arch_spec: dict,
    run_name: str | None = None,
    checkpoint_path: Optional[str] = None,
    checkpoint_interval: int = 5,
    epoch_callback: Optional[Callable[[dict], None]] = None,
    checkpoint_prefix: str = "checkpoint",
) -> float:
    """
    Train DynamicCNN using a structured specification.
    Expect a dict with keys: dataset, train_params, cnn_arch, fcnn_arch.
    Still accepts flat keys for compatibility.
    """
    dataset_cfg = arch_spec.get("dataset", {})
    train_params = arch_spec.get("train_params", {})

    def _get(section: dict, key: str, default):
        return section.get(key, arch_spec.get(key, default))

    img_size = _get(dataset_cfg, "image_size", 30)
    num_classes = _get(dataset_cfg, "num_classes", 6)
    num_images = _get(dataset_cfg, "num_images", 0)  # For logging only
    batch_size = _get(train_params, "batch_size", 64)
    epochs = _get(train_params, "num_epochs", 10)
    learning_rate = _get(train_params, "learning_rate", 0.001)

    start_time = time.time()
    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")
    print(f"Using device: {device} (GPU)" if cuda_available else "Using device: cpu (CUDA not available)")

    run_label = run_name or "run"
    print(f"Starting training for '{run_label}'")
    print(
        f"Dataset config: images={num_images or 'unknown'}, image_size={img_size}, "
        f"classes={num_classes}, color_mode={dataset_cfg.get('color_mode', 'unknown')}"
    )
    print(
        f"Training config: epochs={epochs}, batch_size={batch_size}, "
        f"learning_rate={learning_rate}, checkpoint_interval={checkpoint_interval}"
    )
    print(f"Architecture: CNN={arch_spec.get('cnn_arch', {})} | FC={arch_spec.get('fcnn_arch', {})}")

    # --- 1. Data loading ---
    print(f"Loading data from: {data_source_path}")
    img_zip_path = Path(data_source_path) / "images.zip"
    label_zip_path = Path(data_source_path) / "labels.zip"

    if not img_zip_path.exists() or not label_zip_path.exists():
        print(f"Error: images.zip or labels.zip not found at {data_source_path}")
        return 0.0

    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    dataset = ShapeDataset(img_zip_path, label_zip_path, transform=transform)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    pin_memory = cuda_available
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin_memory
    )

    print(f"Dataset loaded: {len(dataset)} images ({train_size} train, {val_size} val).")

    # --- 2. Build model ---
    model = DynamicCNN(arch_spec=arch_spec, img_size=img_size, num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    start_epoch = 0
    best_val_acc = 0.0
    best_model_path = Path(model_save_path) / "best_model.pth"
    last_checkpoint_path = Path(model_save_path) / f"{checkpoint_prefix}_last.pth"

    def _checkpoint_payload(epoch_value: int) -> dict:
        return {
            "epoch": epoch_value,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
            "arch_spec": arch_spec,
            "img_size": img_size,
            "num_classes": num_classes,
            "num_images": num_images,
        }

    # --- 3. Resume (if checkpoint_path is provided) ---
    if checkpoint_path:
        print(f"Resuming training from: {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            best_val_acc = checkpoint.get("best_val_acc", 0.0)
            scheduler.load_state_dict(checkpoint.get("scheduler_state_dict", scheduler.state_dict()))
            print(f"Checkpoint loaded. Resuming from epoch {start_epoch}.")
        except Exception as exc:  # pylint: disable=broad-except
            print(f"Error loading checkpoint: {exc}. Starting from scratch.")
            start_epoch = 0

    # --- 4. Training loop with tqdm ---
    epoch_bar = tqdm(range(start_epoch, epochs), desc="Training")

    for epoch in epoch_bar:
        interval_path = None
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        scheduler.step()

        avg_train_loss = train_loss / train_total
        train_acc = 100 * train_correct / train_total
        avg_val_loss = val_loss / val_total
        val_acc = 100 * val_correct / val_total

        metrics = {
            "Train Loss": f"{avg_train_loss:.4f}",
            "Train Acc": f"{train_acc:.2f}%",
            "Val Loss": f"{avg_val_loss:.4f}",
            "Val Acc": f"{val_acc:.2f}%",
        }
        epoch_bar.set_postfix(metrics)

        # --- 5. Save checkpoints ---
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            tqdm.write(f"New best validation accuracy: {best_val_acc:.2f}%. Saving to {best_model_path}")
            torch.save(_checkpoint_payload(epoch), best_model_path)

        if checkpoint_interval and (epoch + 1) % checkpoint_interval == 0:
            interval_path = Path(model_save_path) / f"{checkpoint_prefix}_epoch_{epoch + 1}.pth"
            torch.save(_checkpoint_payload(epoch), interval_path)

        # Always save the last checkpoint for quick resume
        torch.save(_checkpoint_payload(epoch), last_checkpoint_path)

        if epoch_callback:
            epoch_callback(
                {
                    "epoch": epoch,
                    "epochs_total": epochs,
                    "val_acc": val_acc,
                    "best_val_acc": best_val_acc,
                    "last_checkpoint": str(last_checkpoint_path),
                    "interval_checkpoint": str(interval_path) if interval_path else "",
                }
            )

    epoch_bar.close()

    # --- 6. Save final model ---
    final_model_path = Path(model_save_path) / "model.pth"
    print(f"Training finished. Saving final model to {final_model_path}")
    torch.save(_checkpoint_payload(epochs - 1), final_model_path)

    total_duration = time.time() - start_time
    print(f"Total training time: {total_duration/60:.2f} minutes.")
    return best_val_acc
