import pandas as pd
from sklearn.datasets import fetch_20newsgroups

def load_data(filepath=None, n_samples=2000):
    """
    Loads text data. 
    1. Tries to load from CSV (e.g., NIPS papers).
    2. If no CSV, downloads '20 Newsgroups' (scientific topics only) as a demo.
    """
    if filepath:
        print(f"Loading data from {filepath}...")
        try:
            df = pd.read_csv(filepath)
            # NIPS dataset usually has a 'paper_text' or 'abstract' column
            # We assume the column containing text is named 'text' or rename it here
            if 'paper_text' in df.columns:
                text_data = df['paper_text']
            elif 'abstract' in df.columns:
                text_data = df['abstract']
            else:
                raise ValueError("CSV must have 'paper_text' or 'abstract' column")
            
            # Subsample if dataset is too large for quick testing
            if len(text_data) > n_samples:
                text_data = text_data.sample(n_samples, random_state=42)
            
            return text_data.tolist()
        except FileNotFoundError:
            print("CSV not found. Switching to Demo Mode...")

    print("Loading Demo Data (20 Newsgroups - Science Topics)...")
    # Categories: Space, Medicine, Electronics
    categories = ['sci.space', 'sci.med', 'sci.electronics']
    dataset = fetch_20newsgroups(subset='train', categories=categories, 
                                 shuffle=True, random_state=42, 
                                 remove=('headers', 'footers', 'quotes'))
    return dataset.data[:n_samples]