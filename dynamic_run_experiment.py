import os
import time
import datetime
import argparse
import json
import shutil # Added for copying files
from pathlib import Path # Added for easier path handling

# main functions used
from experiments.generate_dataset import generate_data
from experiments.dynamic_train_model import train_model_dynamic
from experiments.architecture_sampler import generate_random_architecture_spec


# --- IMPORTANT ---
# A new architecture is sampled EVERY time you run this script.
architecture_spec = generate_random_architecture_spec()
NUM_IMAGES = architecture_spec.get('num_images', 20000)
IMAGE_SIZE = architecture_spec.get('image_size', 40)
NUM_CLASSES = architecture_spec.get('num_classes', 6)
NUM_EPOCHS = architecture_spec.get('num_epochs', 30)
BATCH_SIZE = architecture_spec.get('batch_size', 64)
LEARNING_RATE = architecture_spec.get('learning_rate', 0.001)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Executa um ciclo de geração de dados e trainamento do modelo.")

    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Caminho do arquivo .pth para continuar o treinamento (resume).'
    )

    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help='Caminho para uma pasta de dataset existente para usar no treinamento. Substitui a geração de dados.'
    )

    args = parser.parse_args()

    experiment_start_time = time.time()
    data_source_path: Path
    model_save_path: Path
    
    # --- 1. Determine Dataset Path ---
    if args.dataset and not args.resume:
        # --- NEW LOGIC TO PREVENT OVERWRITING ---
        print(f"USING EXISTING DATASET: {args.dataset}")
        original_dataset_path = Path(args.dataset)
        data_source_path = Path(args.dataset)
        
        if not data_source_path.exists() or not (data_source_path / "images.zip").exists():
            print(f"Error: Dataset folder not found or 'images.zip' missing in {data_source_path}")
            exit()
            
        # Create a new unique folder for this training run
        timestamp = datetime.datetime.now().strftime("%d%m%y_%H%M")
        model_folder_name = f"model_{timestamp}"
        model_save_path = data_source_path / model_folder_name
        model_save_path.mkdir(parents=True, exist_ok=True)
        
        print(f"New model will be saved in: {model_save_path}")

        try:
            shutil.copy(data_source_path / "class_map.json", model_save_path)
            print("Copied class_map.json.")
        except FileNotFoundError:
            print("Warning: 'class_map.json' not found. Creating new one.")
            class_map = {
                0: "ellipse", 1: "rectangle", 2: "rhombus",
                3: "star", 4: "triangle", 5: "crescent"
            }
            with open(model_save_path / "class_map.json", 'w') as f:
                json.dump(class_map, f, indent=2)

        
    elif args.resume:
        print(f"RESUMING TRAINING, will use dataset from model folder: {args.resume}")
        model_save_path = Path(args.resume).parent
        data_source_path = model_save_path.parent 
        if not (data_source_path / "images.zip").exists():
             # Se não, talvez os dados estejam na mesma pasta (layout antigo)
             print(f"Warning: 'images.zip' not in parent {data_source_path}. Checking {model_save_path}...")
             if (model_save_path / "images.zip").exists():
                 data_source_path = model_save_path
             else:
                 print(f"Error: Cannot find 'images.zip' in {model_save_path} or {data_source_path}. Aborting.")
                 exit()
        
        print(f"Resuming model in: {model_save_path}")
        print(f"Using data from: {data_source_path}")

    else:
        # --- Gerando novo dataset e treinando ---
        print(f"GENERATING NEW DATASET for new model training")
        data_source_path_str = generate_data(
            num_images=NUM_IMAGES,
            img_size=IMAGE_SIZE
        )
        data_source_path = Path(data_source_path_str)
        model_save_path = data_source_path # Salva o modelo na mesma pasta
        print(f"New dataset and model will be in: {model_save_path}")

    # --- 2. Determine Training Parameters (Epochs, LR) ---
    if args.resume:
        print(f"Resuming training. Setting LR={0.0001} and EPOCHS={50}")
        LEARNING_RATE = 0.0001
        NUM_EPOCHS = 50
    else:
        print(f"Starting new training. Using defaults: LR={LEARNING_RATE}, EPOCHS={NUM_EPOCHS}")

    # --- 3. Run Training ---
    print(f"Starting training...")
    final_val_accuracy = train_model_dynamic(
        data_source_path=str(data_source_path),   # Caminho para os dados
        model_save_path=str(model_save_path),     # Caminho para salvar o modelo
        batch_size=BATCH_SIZE,
        epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        arch_spec=architecture_spec,
        img_size=IMAGE_SIZE,
        num_classes=NUM_CLASSES,
        num_images=NUM_IMAGES,
        checkpoint_path = args.resume
    )
    experiment_end_time = time.time()
    total_duration_seconds = experiment_end_time - experiment_start_time
    
    minutes = total_duration_seconds // 60
    seconds = total_duration_seconds % 60
    duration_str = f"{int(minutes)} minute(s) e {seconds:.2f} second(s)"

    # path to save summary.txt in the NEW folder
    summary_file_path = model_save_path / 'summary.txt'
    
    arch_summary = json.dumps(architecture_spec, indent=2)
    
    # --- Simplified Summary Saving ---
    # When resuming, we just append.
    # For all new runs (including --dataset), we create a new summary.txt.
    if args.resume:
        print("Appending training results to existing summary.txt...")
        summary_content = f"""
\n--- Resumed Training Run ---
Execution time: {datetime.datetime.now().strftime("%d-%m-%Y %H:%M:%S")}
Total time: {duration_str}
Parameters:
- Epochs' number {NUM_EPOCHS}
- Learning Rate: {LEARNING_RATE}
- Final Accurancy: {final_val_accuracy:.2f}%
"""
        write_mode = 'a' # Append
    else:
        # Create a new summary.txt
        print(f"Creating new summary.txt at {summary_file_path}")
        summary_content = f"""
Summary
-------------------------
Execution time: {datetime.datetime.now().strftime("%d-%m-%Y %H:%M:%S")}
Total time: {duration_str}

Architecture:
{arch_summary}

Parameters:
- Images number: {NUM_IMAGES}
- Image size: {IMAGE_SIZE}x{IMAGE_SIZE}

- Class' number: {NUM_CLASSES}
- Epochs' number {NUM_EPOCHS}
- Batch Size: {BATCH_SIZE}
- Learning Rate: {LEARNING_RATE}

- Final Accurancy: {final_val_accuracy:.2f}%
"""
        write_mode = 'w' # Overwrite/Create

    # write in summary.txt
    with open(summary_file_path, write_mode, encoding='utf-8') as f:
        f.write(summary_content)

    print("\n" + "="*50)
    print("Finished")
    print(f"New model and summary saved in: {model_save_path}")
    print(f"Runtime: {duration_str}")
    print("="*50)

