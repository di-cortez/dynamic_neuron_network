import random

NUM_IMAGES = 20_000             # images total created
IMAGE_SIZE = 40                # image size
NUM_CLASSES = 6     # number os different classes (rectangle, elipse, triangle, etc.)
NUM_EPOCHS = 28
BATCH_SIZE = 64
LEARNING_RATE = 0.001
# --- DEFINE YOUR EXPERIMENT SEARCH SPACE HERE ---
# This is the "vector of options" you described.
SEARCH_SPACE = {
    # CNN Blocks
    'num_images': [20000],
    'img_size': [40],
    'num_classes': [6],
    'num_epochs': [28],
    'batch_size': [64],
    'learning_rate': [0.001],
    'cnn_depth': [2],
    'base_width': [16, 32, 64, 128],
    'kernel_size': [3],
    'normalization': ['none', 'batchnorm'],
    'pooling': ['max', 'avg'], # Added 'none'
    'residuals': [False],

    # FC Head
    'fc_layers': [3],
    'fc_hidden_sizes_options': [64, 128, 256, 512],
    'dropout': [0.29, 0.34, 0.39]
}
# -------------------------------------------------


def generate_random_architecture_spec() -> dict:
    """
    Randomly samples from the SEARCH_SPACE to generate a single
    architecture specification dictionary.
    """
    spec = {}

    # --- Sample simple CNN parameters ---
    spec['cnn_depth'] = random.choice(SEARCH_SPACE['cnn_depth'])
    spec['base_width'] = random.choice(SEARCH_SPACE['base_width'])
    spec['kernel_size'] = random.choice(SEARCH_SPACE['kernel_size'])
    spec['normalization'] = random.choice(SEARCH_SPACE['normalization'])
    spec['pooling'] = random.choice(SEARCH_SPACE['pooling'])
    spec['dropout'] = random.choice(SEARCH_SPACE['dropout'])

    # --- Sample Residuals (with logic) ---
    # As per your spec, only enable if depth is >= 3
    if spec['cnn_depth'] < 3:
        spec['residuals'] = False
    else:
        spec['residuals'] = random.choice(SEARCH_SPACE['residuals'])

    # --- Sample complex FC parameters ---
    
    # 1. First, pick the *number* of FC layers
    spec['fc_layers'] = random.choice(SEARCH_SPACE['fc_layers'])
    
    # 2. Get the *list of options* for each layer's size
    hidden_size_options = SEARCH_SPACE['fc_hidden_sizes_options']

    # 3. Build the vector of hidden sizes by looping
    spec['fc_hidden_sizes'] = []
    for _ in range(spec['fc_layers']):
        # For each layer, pick a random size from the options
        chosen_size = random.choice(hidden_size_options)
        spec['fc_hidden_sizes'].append(chosen_size)

    return spec

if __name__ == "__main__":
    # Example of how to use it
    print("--- Generated Random Architecture ---")
    random_spec = generate_random_architecture_spec()
    import json
    print(json.dumps(random_spec, indent=2))
