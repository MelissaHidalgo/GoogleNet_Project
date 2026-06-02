# utils/labels.py

def load_labels(path):
    """
    Load class labels from a text file.
    Each line in the file represents a label.
    Args:
        path (str): Path to the labels file.
    Returns:
        list: List of labels as strings.
    """
    with open(path, 'r') as f:
        return [line.strip() for line in f]  # List comprehension
