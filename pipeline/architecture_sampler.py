import random

NUM_IMAGES = 20_000             # images total created
IMAGE_SIZE = 40                # image size
NUM_CLASSES = 6     # number os different classes (rectangle, elipse, triangle, etc.)
NUM_EPOCHS = 28
BATCH_SIZE = 64
LEARNING_RATE = 0.001

# --- DEFINE YOUR EXPERIMENT SEARCH SPACE HERE ---
# Organized into logical groups for clearer downstream handling.
SEARCH_SPACE = {
    'dataset': {
        'num_images': [20000],
        'image_size': [30],
        'num_classes': [6],
    },
    'train_params': {
        'num_epochs': [30],
        'batch_size': [64],
        'learning_rate': [0.001],
    },
    'cnn_arch': {
        'cnn_depth': [2],
        'base_width': [16, 32, 64, 128],
        'kernel_size': [3],
        'normalization': ['none', 'batchnorm'],
        'pooling': ['max', 'avg'],
    },
    'fcnn_arch': {
        'fc_layers': [3],
        'fc_hidden_sizes_options': [64, 128, 256, 512],
        'dropout': [0.29, 0.34, 0.39],
    },
}
# -------------------------------------------------


def generate_random_architecture_spec() -> dict:
    """
    Randomly samples from the SEARCH_SPACE to generate a single
    architecture specification dictionary, grouped into
    dataset, train_params, cnn_arch, and fcnn_arch.
    """
    spec = {
        'dataset': {},
        'train_params': {},
        'cnn_arch': {},
        'fcnn_arch': {}
    }

    # --- Dataset ---
    spec['dataset']['num_images'] = random.choice(SEARCH_SPACE['dataset']['num_images'])
    spec['dataset']['image_size'] = random.choice(SEARCH_SPACE['dataset']['image_size'])
    spec['dataset']['num_classes'] = random.choice(SEARCH_SPACE['dataset']['num_classes'])

    # --- Training params ---
    spec['train_params']['num_epochs'] = random.choice(SEARCH_SPACE['train_params']['num_epochs'])
    spec['train_params']['batch_size'] = random.choice(SEARCH_SPACE['train_params']['batch_size'])
    spec['train_params']['learning_rate'] = random.choice(SEARCH_SPACE['train_params']['learning_rate'])

    # --- CNN parameters ---
    spec['cnn_arch']['cnn_depth'] = random.choice(SEARCH_SPACE['cnn_arch']['cnn_depth'])
    spec['cnn_arch']['base_width'] = random.choice(SEARCH_SPACE['cnn_arch']['base_width'])
    spec['cnn_arch']['kernel_size'] = random.choice(SEARCH_SPACE['cnn_arch']['kernel_size'])
    spec['cnn_arch']['normalization'] = random.choice(SEARCH_SPACE['cnn_arch']['normalization'])
    spec['cnn_arch']['pooling'] = random.choice(SEARCH_SPACE['cnn_arch']['pooling'])

    # --- FC parameters ---
    spec['fcnn_arch']['fc_layers'] = random.choice(SEARCH_SPACE['fcnn_arch']['fc_layers'])
    spec['fcnn_arch']['dropout'] = random.choice(SEARCH_SPACE['fcnn_arch']['dropout'])

    hidden_size_options = SEARCH_SPACE['fcnn_arch']['fc_hidden_sizes_options']
    spec['fcnn_arch']['fc_hidden_sizes'] = []
    for _ in range(spec['fcnn_arch']['fc_layers']):
        chosen_size = random.choice(hidden_size_options)
        spec['fcnn_arch']['fc_hidden_sizes'].append(chosen_size)

    return spec

if __name__ == "__main__":
    # Example of how to use it
    print("--- Generated Random Architecture ---")
    random_spec = generate_random_architecture_spec()
    import json
    print(json.dumps(random_spec, indent=2))
