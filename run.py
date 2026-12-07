"""Course evaluation entrypoint for Sorting and MapReader."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_NO_USAGE_STATS"] = "1"

from harness.eval import main  # noqa: E402

if __name__ == "__main__":
    main()
