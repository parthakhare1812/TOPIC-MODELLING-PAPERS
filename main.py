import sys
import os

# Ensure src module is in path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.dataloader import load_data
from src.preprocessor import preprocess_text
from src.lda_model import run_lda, display_topics
from src.visualizer import plot_topic_wordclouds

def main():
    # 1. Load Data
    # To use the NIPS dataset, download 'papers.csv' and put it in 'data/' folder
    # Then change None to "data/papers.csv"
    text_data = load_data(filepath=None, n_samples=2000)

    # 2. Preprocess
    dtm, vectorizer = preprocess_text(text_data, max_features=1000)

    # 3. Run LDA
    # You can adjust n_topics based on your needs
    lda_model = run_lda(dtm, n_topics=5)

    # 4. Extract and Print Topics
    feature_names = vectorizer.get_feature_names_out()
    topics = display_topics(lda_model, feature_names, n_top_words=15)

    # 5. Visualize
    plot_topic_wordclouds(topics)

if __name__ == "__main__":
    main()