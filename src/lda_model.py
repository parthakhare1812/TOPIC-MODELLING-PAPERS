from sklearn.decomposition import LatentDirichletAllocation

def run_lda(dtm, n_topics=5):
    """
    Fits the LDA model on the document-term matrix.
    """
    print(f"Running LDA with {n_topics} topics...")
    
    # learning_method='online': Faster for large datasets
    lda = LatentDirichletAllocation(n_components=n_topics, 
                                    max_iter=10,
                                    learning_method='online',
                                    learning_offset=50.,
                                    random_state=42)
    
    lda.fit(dtm)
    print("LDA Training complete.")
    return lda

def display_topics(model, feature_names, n_top_words=10):
    """
    Prints the top words for each topic.
    """
    topics = {}
    for topic_idx, topic in enumerate(model.components_):
        # topic is a list of word weights. We sort them to get the heaviest weights.
        top_features_ind = topic.argsort()[:-n_top_words - 1:-1]
        top_features = [feature_names[i] for i in top_features_ind]
        
        topic_name = f"Topic {topic_idx + 1}"
        topics[topic_name] = top_features
        
        print(f"\n{topic_name}:")
        print(", ".join(top_features))
        
    return topics