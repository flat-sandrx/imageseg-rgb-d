"""Pre-download torchvision ImageNet weights into TORCH_HOME (run on a frontend: jobs are offline).

    TORCH_HOME=~/imageseg/torch_cache python scripts/fetch_weights.py [resnet18 resnet34 resnet50]
"""

import sys

from torchvision.models import get_model_weights

for name in sys.argv[1:] or ["resnet18", "resnet34", "resnet50"]:
    get_model_weights(name).DEFAULT.get_state_dict(progress=True)
    print("cached", name)
