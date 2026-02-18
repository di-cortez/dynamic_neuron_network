"""Quick GPU visibility check for the current Python environment."""

import torch


def main() -> None:
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA build:", torch.version.cuda)
    print("Device count:", torch.cuda.device_count())
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        print("Primary device name:", torch.cuda.get_device_name(0))
    print("\nTorch config:")
    print(torch.__config__.show())


if __name__ == "__main__":
    main()
