import torch
import zipfile
import io
from PIL import Image
from torch.utils.data import Dataset

class ShapeDataset(Dataset):
    def __init__(self, img_zip_path, label_zip_path, transform=None):
        # 1. NÃO abra os arquivos aqui. Apenas armazene os caminhos.
        self.img_zip_path_str = img_zip_path
        self.label_zip_path_str = label_zip_path
        
        self.transform = transform
        
        # 2. Leia a lista de arquivos UMA VEZ (isso é seguro)
        with zipfile.ZipFile(self.img_zip_path_str, 'r') as temp_zip:
            self.file_names = sorted(
                [name for name in temp_zip.namelist() if name.endswith(".png")]
            )
            
        # 3. Deixe os "ponteiros" (handles) como Nulos.
        # Cada worker irá inicializar o seu.
        self.img_path = None
        self.labels_path = None

    def __len__(self):
        return len(self.file_names)

    def _init_zip(self):
        # 4. Esta função será chamada pela primeira vez por CADA worker
        # garantindo que cada um tenha seu próprio ponteiro.
        self.img_path = zipfile.ZipFile(self.img_zip_path_str, 'r')
        self.labels_path = zipfile.ZipFile(self.label_zip_path_str, 'r')

    def __getitem__(self, idx):
        # 5. Verifique se este worker já abriu os arquivos.
        if self.img_path is None or self.labels_path is None:
            self._init_zip()

        # O resto do código é o mesmo, mas agora é seguro
        img_name = self.file_names[idx]
        
        # O 'self.img_path' e 'self.labels_path' agora são
        # únicos para este processo de worker.
        img_bytes = self.img_path.read(img_name)
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label_name = img_name.replace(".png", ".txt")
        label_content = self.labels_path.read(label_name).decode("utf-8")
        label = int(label_content.strip())

        return image, torch.tensor(label, dtype=torch.long)