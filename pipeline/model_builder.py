import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

class DynamicCNN(nn.Module):
    """
    A CNN model that is dynamically built based on an architecture specification.
    
    Now includes a 'layer_registry' for the explorer (v4)
    """
    def __init__(self, arch_spec: dict, img_size: int, num_classes: int):
        super().__init__()
        self.arch_spec = arch_spec
        self.img_size = img_size
        self.num_classes = num_classes
        self.cnn_config = arch_spec.get('cnn_arch', arch_spec)  # fallback to flat spec
        self.fcnn_config = arch_spec.get('fcnn_arch', arch_spec) # fallback to flat spec
        
        # Dictionaries for the explorer
        self.activations = {} 
        self.layer_registry = {} # New: Maps simple names to layer modules

        # --- Get parameters from spec ---
        self.cnn_depth = self.cnn_config.get('cnn_depth', 3)
        self.use_batchnorm = self.cnn_config.get('normalization', 'none') == 'batchnorm'
        self.pool_type = self.cnn_config.get('pooling', 'max')
        self.pool_stride = 2 if self.pool_type in ['max', 'avg'] else 1

        # --- Build Modules ---
        self.cnn_layers = nn.ModuleDict()
        self._build_cnn_features()

        self.fc_input_features = self._calculate_fc_input_features()

        self.fc_layers = nn.ModuleDict()
        self._build_fc_head()

    def _get_cnn(self, key: str, default):
        """Fetch CNN arch config with backward-compatible fallback."""
        return self.cnn_config.get(key, self.arch_spec.get(key, default))

    def _get_fc(self, key: str, default):
        """Fetch FC arch config with backward-compatible fallback."""
        return self.fcnn_config.get(key, self.arch_spec.get(key, default))

    def _build_cnn_features(self):
        """
        Creates the stack of convolutional layers and populates the layer_registry.
        """
        in_channels = 3
        current_width = self._get_cnn('base_width', 64)
        kernel_size = self._get_cnn('kernel_size', 3)
        padding = 0
        
        for i in range(1, self.cnn_depth + 1):
            out_channels = current_width
            
            # --- Main Conv Layer ---
            conv_name = f'conv{i}'
            self.cnn_layers[conv_name] = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=not self.use_batchnorm 
            )
            self.layer_registry[conv_name] = self.cnn_layers[conv_name] # Add to registry

            # --- BatchNorm Layer ---
            if self.use_batchnorm:
                bn_name = f'bn{i}'
                self.cnn_layers[bn_name] = nn.BatchNorm2d(num_features=out_channels)
                self.layer_registry[bn_name] = self.cnn_layers[bn_name] # Add to registry

            # --- Pooling Layer ---
            if self.pool_type == 'max':
                pool_name = f'pool{i}'
                self.cnn_layers[pool_name] = nn.MaxPool2d(kernel_size=2)
                self.layer_registry[pool_name] = self.cnn_layers[pool_name] # Add to registry
            elif self.pool_type == 'avg':
                pool_name = f'pool{i}'
                self.cnn_layers[pool_name] = nn.AvgPool2d(kernel_size=2)
                self.layer_registry[pool_name] = self.cnn_layers[pool_name] # Add to registry

            in_channels = out_channels
            current_width *= 2

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        A custom forward pass for the feature extractor.
        """
        for i in range(1, self.cnn_depth + 1):
            x_input = x 
            
            # --- Main Block (Conv -> BN) ---
            conv_name = f'conv{i}'
            x = self.cnn_layers[conv_name](x)
            self.activations[conv_name] = x

            if self.use_batchnorm:
                bn_name = f'bn{i}'
                x = self.cnn_layers[bn_name](x)
                self.activations[bn_name] = x
            
            # --- Pooling ---
            if self.pool_type in ['max', 'avg']:
                pool_name = f'pool{i}'
                x = self.cnn_layers[pool_name](x)
                self.activations[pool_name] = x

            # --- Activation ---
            relu_name = f'relu{i}' # Note: This is just a key, not a module
            x = F.relu(x)
            self.activations[relu_name] = x
        
        return x

    def _calculate_fc_input_features(self) -> int:
        """ Performs a dummy forward pass to get the flattened size. """
        with torch.no_grad():
            self.eval() 
            dummy_input = torch.randn(1, 3, self.img_size, self.img_size)
            features = self._forward_features(dummy_input)
            n_features = features.view(1, -1).size(1)
            self.train() 
        return n_features

    def _build_fc_head(self):
        """ Creates the stack of fully-connected layers and populates the registry. """
        fc_layers_count = self._get_fc('fc_layers', 2)
        dropout_rate = self._get_fc('dropout', 0.0)
        fc_hidden_sizes = self.fcnn_config.get('fc_hidden_sizes', self.arch_spec.get('fc_hidden_sizes'))

        if not fc_hidden_sizes:
            print("Warning: 'fc_hidden_sizes' not in spec, using default.")
            fc_hidden_sizes = [128] * fc_layers_count

        if len(fc_hidden_sizes) != fc_layers_count:
            raise ValueError(
                f"FC parameters mismatch: fc_layers is {fc_layers_count} but "
                f"fc_hidden_sizes list has {len(fc_hidden_sizes)} elements."
            )

        in_features = self.fc_input_features

        for i in range(fc_layers_count):
            out_features = fc_hidden_sizes[i]
            fc_name = f'fc{i+1}'
            self.fc_layers[fc_name] = nn.Linear(in_features, out_features)
            self.layer_registry[fc_name] = self.fc_layers[fc_name] # Add to registry

            relu_name = f'relu_fc{i+1}'
            self.fc_layers[relu_name] = nn.ReLU()
            self.layer_registry[relu_name] = self.fc_layers[relu_name] # Add to registry

            if dropout_rate > 0:
                dropout_name = f'dropout{i+1}'
                self.fc_layers[dropout_name] = nn.Dropout(p=dropout_rate)
                self.layer_registry[dropout_name] = self.fc_layers[dropout_name] # Add to registry
            
            in_features = out_features

        final_fc_name = 'fc_output'
        self.fc_layers[final_fc_name] = nn.Linear(in_features, self.num_classes)
        self.layer_registry[final_fc_name] = self.fc_layers[final_fc_name] # Add to registry

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ Performs the full forward pass, populating self.activations. """
        self.activations.clear()

        x = self._forward_features(x)
        
        x = x.view(x.size(0), -1)
        self.activations['flatten'] = x
        
        for layer_name, layer in self.fc_layers.items():
            x = layer(x)
            # Use the registry key for activations to be consistent
            registry_key = self.layer_registry.get(layer_name, layer_name)
            self.activations[layer_name] = x

        return x
