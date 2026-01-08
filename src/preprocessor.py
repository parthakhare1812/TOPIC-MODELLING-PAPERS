from sklearn.feature_extraction.text import CountVectorizer

def preprocess_text(text_data, max_features=1000):
    """
    Converts raw text into a Document-Term Matrix.
    
    Args:
    - text_data: List of strings.
    - max_features: The size of the vocabulary (only keep top N frequent words).
    
    Returns:
    - dtm: The document-term matrix (sparse).
    - vectorizer: The fitted vectorizer object (needed to get word names later).
    """
    print("Preprocessing text (Vectorizing)...")
    
    # max_df=0.95: Ignore words that appear in >95% of documents (too common)
    # min_df=2: Ignore words that appear in <2 documents (too rare)
    # stop_words='english': Remove standard English stop words
    tf_vectorizer = CountVectorizer(max_df=0.95, min_df=2,
                                    max_features=max_features,
                                    stop_words='english')
    
    dtm = tf_vectorizer.fit_transform(text_data)
    
    print(f"Vectorization complete. Matrix shape: {dtm.shape}")
    return dtm, tf_vectorizer