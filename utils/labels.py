# utils/labels.py

def load_labels(path):
    with open(path, 'r') as f:
        return [line.strip() for line in f]  # List comprehension
