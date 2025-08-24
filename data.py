from datasets import load_dataset
def load_sst2():
    dataset = load_dataset("glue", "sst2")
    # asks library for GLUE benchmark and sst2 dataset
    return dataset