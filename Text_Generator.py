"""
Day 7 Project: n-gram Language Models and Text Generation
Features: Bigram/Trigram Models, Laplace Smoothing, Perplexity Evaluation
"""

import nltk
from nltk.corpus import brown
from collections import defaultdict, Counter
import math
import random

def build_ngram_model(corpus, n):
    model = defaultdict(Counter)
    vocab = set()
    for sentence in corpus:
        tokens = ["<s>"] * (n-1) + sentence + ["</s>"]
        for i in range(len(tokens) - n + 1):
            context = tuple(tokens[i : i+n-1])
            next_word = tokens[i+n-1]
            model[context][next_word] += 1
            vocab.add(next_word)
    return model, len(vocab)

def probability(model, context, word, vocab_size, alpha=1):
    # Laplace-smoothed probability P(word | context)
    context = tuple(context)
    total = sum(model[context].values()) + alpha * vocab_size
    count = model[context].get(word, 0) + alpha
    return count / total

def perplexity(model, test_corpus, n, vocab_size, alpha=1):
    log_prob = 0
    total_words = 0
    for sentence in test_corpus:
        tokens = ["<s>"] * (n-1) + sentence + ["</s>"]
        for i in range(n-1, len(tokens)):
            context = tuple(tokens[i-(n-1):i])
            word = tokens[i]
            prob = probability(model, context, word, vocab_size, alpha)
            log_prob += math.log(prob)
            total_words += 1
    return math.exp(-log_prob / total_words)

def generate_text(model, n, max_words=30):
    context = ["<s>"] * (n-1)
    result = []
    for _ in range(max_words):
        ctx = tuple(context[-(n-1):])
        if ctx not in model or not model[ctx]:
            break
        
        # Weighted random choice based on occurrence counts
        words = list(model[ctx].keys())
        weights = list(model[ctx].values())
        next_word = random.choices(words, weights=weights)[0]
        
        if next_word == "</s>":
            break
            
        result.append(next_word)
        context.append(next_word)
        
    return " ".join(result)

def main():
    print("Downloading Brown corpus for training...")
    nltk.download('brown', quiet=True)
    
    # Load news category sentences and convert to lowercase
    sentences = [[word.lower() for word in sent] for sent in brown.sents(categories='news')]
    
    # Train/test split (90% train, 10% test)
    split_idx = int(len(sentences) * 0.9)
    train_corpus = sentences[:split_idx]
    test_corpus = sentences[split_idx:]
    
    print(f"Training on {len(train_corpus)} sentences...")

    # --- Bigram Model ---
    print("\n=== Building Bigram Model (n=2) ===")
    bigram_model, vocab_size_2 = build_ngram_model(train_corpus, n=2)
    
    print("Generated Bigram Text:")
    for _ in range(3):
        print("-", generate_text(bigram_model, n=2).capitalize() + ".")
    
    perp_2 = perplexity(bigram_model, test_corpus, n=2, vocab_size=vocab_size_2)
    print(f"Bigram Perplexity: {perp_2:.2f}")

    # --- Trigram Model ---
    print("\n=== Building Trigram Model (n=3) ===")
    trigram_model, vocab_size_3 = build_ngram_model(train_corpus, n=3)
    
    print("Generated Trigram Text:")
    for _ in range(3):
        print("-", generate_text(trigram_model, n=3).capitalize() + ".")
        
    perp_3 = perplexity(trigram_model, test_corpus, n=3, vocab_size=vocab_size_3)
    print(f"Trigram Perplexity: {perp_3:.2f}")

if __name__ == "__main__":
    main()