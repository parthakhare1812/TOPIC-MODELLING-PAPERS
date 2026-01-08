import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os
import math

def plot_topic_wordclouds(topics, output_dir="output"):
    """
    Generates and saves a grid of word clouds for the found topics.
    """
    print("Generating Word Clouds...")
    n_topics = len(topics)
    n_cols = 3
    n_rows = math.ceil(n_topics / n_cols)
    
    plt.figure(figsize=(20, 5 * n_rows))
    
    for i, (topic_name, words) in enumerate(topics.items()):
        # Create a frequency dictionary for the wordcloud
        # (Since we just have a list of top words, we give them equal weight here,
        # or implies descending weight)
        text = " ".join(words)
        
        wc = WordCloud(background_color='white', width=800, height=400).generate(text)
        
        plt.subplot(n_rows, n_cols, i + 1)
        plt.imshow(wc, interpolation='bilinear')
        plt.title(topic_name, fontsize=15)
        plt.axis("off")
        
    plt.tight_layout()
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    save_path = os.path.join(output_dir, "topic_wordclouds.png")
    plt.savefig(save_path)
    print(f"Word clouds saved to {save_path}")
    plt.show()