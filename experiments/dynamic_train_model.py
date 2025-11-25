import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
import os
import time
from pathlib import Path
from tqdm import tqdm # Importando o tqdm

# Seus módulos importados
from experiments.load_dataset import ShapeDataset
from experiments.dynamic_model_builder import DynamicCNN

def train_model_dynamic(
    data_source_path: str,    # De onde carregar os dados
    model_save_path: str,     # Onde salvar o modelo/sumário
    batch_size: int,
    epochs: int,
    learning_rate: float,
    arch_spec: dict,
    img_size: int,
    num_classes: int,
    num_images: int,      # Apenas para o sumário, não usado no treino
    checkpoint_path: str = None # Para resumir
):
    """
    Treina o modelo DynamicCNN.
    Agora usa caminhos separados para carregar dados e salvar o modelo.
    Inclui uma barra de progresso tqdm para as épocas.
    """
    
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    # --- 1. Carregamento de Dados ---
    print(f"Carregando dados de: {data_source_path}")
    img_zip_path = Path(data_source_path) / "images.zip"
    label_zip_path = Path(data_source_path) / "labels.zip"

    if not img_zip_path.exists() or not label_zip_path.exists():
        print(f"Erro: Não foi possível encontrar images.zip ou labels.zip em {data_source_path}")
        return 0.0

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    dataset = ShapeDataset(img_zip_path, label_zip_path, transform=transform)
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    print(f"Dataset carregado: {len(dataset)} imagens ({train_size} treino, {val_size} validação).")

    # --- 2. Construção do Modelo ---
    model = DynamicCNN(arch_spec=arch_spec, img_size=img_size, num_classes=num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    # Adicionando um scheduler como no seu código de exemplo
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    start_epoch = 0
    best_val_acc = 0.0

    # --- 3. Resumir (se checkpoint_path for fornecido) ---
    if checkpoint_path:
        print(f"Resumindo treinamento de: {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_acc = checkpoint.get('best_val_acc', 0.0)
            scheduler.load_state_dict(checkpoint.get('scheduler_state_dict', scheduler.state_dict())) # Carrega scheduler
            print(f"Modelo carregado. Resumindo da época {start_epoch}.")
        except Exception as e:
            print(f"Erro ao carregar checkpoint: {e}. Começando do zero.")
            start_epoch = 0

    # --- 4. Loop de Treinamento com tqdm ---
    
    # Envolve o range de épocas com o tqdm
    epoch_bar = tqdm(range(start_epoch, epochs), desc="Treinamento")
    
    for epoch in epoch_bar:
        
        # Treino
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
            
            train_loss += loss.item() * images.size(0) # Média ponderada pela batch
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        # Validação
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * images.size(0) # Média ponderada
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        # Atualiza o scheduler
        scheduler.step()

        # Calcula métricas
        avg_train_loss = train_loss / train_total
        train_acc = 100 * train_correct / train_total
        avg_val_loss = val_loss / val_total
        val_acc = 100 * val_correct / val_total
        
        # Atualiza a barra de progresso com as métricas
        metrics = {
            'Loss Treino': f"{avg_train_loss:.4f}",
            'Acc Treino': f"{train_acc:.2f}%",
            'Loss Val': f"{avg_val_loss:.4f}",
            'Acc Val': f"{val_acc:.2f}%"
        }
        epoch_bar.set_postfix(metrics)

        # --- 5. Salvar Checkpoint (Melhor Modelo) ---
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = Path(model_save_path) / "best_model.pth"
            # Usa tqdm.write para não quebrar a barra de progresso
            tqdm.write(f"Nova melhor acurácia: {best_val_acc:.2f}%. Salvando em {best_model_path}")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(), # Salva o scheduler
                'best_val_acc': best_val_acc,
                'arch_spec': arch_spec,
                'img_size': img_size,
                'num_classes': num_classes,
            }, best_model_path)

    # Fecha a barra de progresso ao final
    epoch_bar.close()

    # --- 6. Salvar Modelo Final ---
    final_model_path = Path(model_save_path) / "model.pth"
    print(f"Treinamento concluído. Salvando modelo final em {final_model_path}")
    # Salva o checkpoint final (similar ao best_model)
    torch.save({
        'epoch': epochs - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_acc': best_val_acc, # Salva a melhor acurácia obtida
        'arch_spec': arch_spec,
        'img_size': img_size,
        'num_classes': num_classes,
    }, final_model_path)
    
    total_duration = time.time() - start_time
    print(f"Tempo total de treinamento: {total_duration/60:.2f} minutos.")
    return best_val_acc