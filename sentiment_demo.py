import pandas as pd
import re
import nltk
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer

# Firebase
import firebase_admin
from firebase_admin import credentials, firestore
import json
import uuid
from datetime import datetime

# 🔹 Initialize Firebase
cred = credentials.Certificate("serviceAccountKey.json")  
firebase_admin.initialize_app(cred)  
db = firestore.client()

# 🔹 Use existing NLTK resources (already downloaded)
STOPWORDS = set(stopwords.words("english"))
sia = SentimentIntensityAnalyzer()

# 🔹 File paths for persistent storage
MODEL_FILE = "trained_model.pkl"
VECTORIZER_FILE = "trained_vectorizer.pkl"
DATASET_FILE = "updated_dataset.pkl"
LABELS_FILE = "updated_labels.pkl"
FESTIVAL_DATASET_FILE = "festival_dataset.pkl"
LEARNED_WORDS_FILE = "learned_words.pkl"  # NEW: Store learned words separately

# 🔹 FESTIVAL-SPECIFIC KEYWORDS (Pre-defined vocabulary)
FESTIVAL_KEYWORDS = {
    # Festival Names (single words)
    "diwali", "holi", "eid", "christmas", "thanksgiving", "halloween", 
    "easter", "ramadan", "hanukkah", "navratri", "pongal", "onam", 
    "baisakhi", "lohri", "makarsankranti", "janmashtami", "rakhi", 
    "eidulfitr", "ganesh", "chaturthi", "habba",
    
    # Multi-word festival names
    "durga puja", "ganesh chaturthi", "ganesh habba",
    
    # Festival Activities & Elements
    "celebration", "festive", "festival", "celebration", "ceremony",
    "ritual", "tradition", "cultural", "traditional", "custom",
    
    # Decorations & Symbols
    "lights", "decorations", "rangoli", "diya", "lantern", "fireworks",
    "sparklers", "crackers", "colors", "gulal", "holi colors",
    
    # Food & Sweets
    "sweets", "mithai", "feast", "banquet", "delicacies", "traditional food",
    "festive meals", "special dishes", "sweet", "dessert", "turkey", "cake",
    
    # Clothing & Accessories
    "traditional attire", "costume", "dress", "outfit", "clothes",
    
    # Religious & Spiritual
    "prayers", "blessings", "divine", "spiritual", "worship", "puja",
    "offering", "prayer", "temple", "church", "mosque", "worship",
    
    # Family & Community
    "family", "gathering", "reunion", "togetherness", "community",
    "friends", "relatives", "family time", "celebration",
    
    # Music & Dance
    "music", "dance", "songs", "carols", "bhajans", "dancing", "singing",
    
    # Gifts & Exchange
    "gifts", "presents", "exchange", "giving", "receiving",
    
    # Positive Festival Emotions
    "joyful", "happy", "merry", "jubilant", "festivity", "revelry",
    "carnival", "fiesta", "fun", "enjoyment", "excitement"
}

# NEW: Global dictionary to track learned words
learned_words_dict = {}

def load_learned_words():
    """Load previously learned words from disk"""
    global learned_words_dict
    if os.path.exists(LEARNED_WORDS_FILE):
        with open(LEARNED_WORDS_FILE, 'rb') as f:
            learned_words_dict = pickle.load(f)
        print(f"📚 Loaded {len(learned_words_dict)} previously learned words")
    else:
        learned_words_dict = {}
        print("📚 No previously learned words found")

def save_learned_words():
    """Save learned words to disk"""
    with open(LEARNED_WORDS_FILE, 'wb') as f:
        pickle.dump(learned_words_dict, f)
    print(f"💾 Saved {len(learned_words_dict)} learned words to disk")

def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)       # remove URLs
    text = re.sub(r"@\S+", "", text)          # remove mentions
    text = re.sub(r"#\S+", "", text)          # remove hashtags
    text = re.sub(r"[^a-z\s]", "", text)      # keep letters only
    return text

def load_sentiment140_dataset(path):
    """Load the base Sentiment140 dataset"""
    print("📥 Loading Sentiment140 base dataset...")
    df = pd.read_csv(path, encoding="latin-1", header=None)
    df = df[[0, 5]]
    df.columns = ["polarity", "text"]

    df = df[df.polarity != 2]
    df.polarity = df.polarity.map({0: "negative", 4: "positive"})

    df['text'] = df['text'].apply(preprocess)

    return df['text'].tolist(), df['polarity'].tolist()

def load_festival_dataset():
    """Load festival-specific dataset for fine-tuning"""
    if os.path.exists(FESTIVAL_DATASET_FILE):
        print("📥 Loading festival-specific dataset...")
        with open(FESTIVAL_DATASET_FILE, 'rb') as f:
            festival_data = pickle.load(f)
        return festival_data['texts'], festival_data['labels']
    return [], []

def save_festival_dataset(texts, labels):
    """Save festival-specific dataset"""
    festival_data = {
        'texts': texts,
        'labels': labels,
        'last_updated': datetime.utcnow()
    }
    with open(FESTIVAL_DATASET_FILE, 'wb') as f:
        pickle.dump(festival_data, f)

def load_saved_model():
    """Load previously saved model and data if exists"""
    if (os.path.exists(MODEL_FILE) and os.path.exists(VECTORIZER_FILE) and 
        os.path.exists(DATASET_FILE) and os.path.exists(LABELS_FILE)):
        print("🔄 Loading saved model and data...")
        with open(MODEL_FILE, 'rb') as f:
            model = pickle.load(f)
        with open(VECTORIZER_FILE, 'rb') as f:
            vectorizer = pickle.load(f)
        with open(DATASET_FILE, 'rb') as f:
            dataset = pickle.load(f)
        with open(LABELS_FILE, 'rb') as f:
            labels = pickle.load(f)
        return model, vectorizer, dataset, labels
    return None, None, None, None

def save_model(model, vectorizer, dataset, labels):
    """Save the updated model and data to disk"""
    print("💾 Saving model updates...")
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    with open(VECTORIZER_FILE, 'wb') as f:
        pickle.dump(vectorizer, f)
    with open(DATASET_FILE, 'wb') as f:
        pickle.dump(dataset, f)
    with open(LABELS_FILE, 'wb') as f:
        pickle.dump(labels, f)
    print("✅ Model saved successfully!")

def train_model_with_festival_data(base_dataset, base_labels, festival_texts, festival_labels):
    """Train model with base dataset + festival-specific data"""
    print("🛠 Training model with base + festival data...")
    
    # Combine base and festival data
    combined_texts = base_dataset + festival_texts
    
    # Add festival keywords as positive examples to ensure they're in vocabulary
    for keyword in FESTIVAL_KEYWORDS:
        # Handle multi-word keywords by adding them as individual training examples
        if " " in keyword:
            # For multi-word phrases, add them as separate training examples
            if keyword not in combined_texts:
                combined_texts.append(keyword)
                base_labels.append("positive")
        else:
            # For single words, add them individually
            if keyword not in combined_texts:
                combined_texts.append(keyword)
                base_labels.append("positive")
    
    combined_labels = base_labels + festival_labels
    
    print(f"📊 Training data: {len(base_dataset)} base + {len(festival_texts)} festival + {len(FESTIVAL_KEYWORDS)} keywords = {len(combined_texts)} total")
    
    # CHANGED: Use CountVectorizer instead of TF-IDF to better handle learned words
    vectorizer = CountVectorizer(max_features=20000, ngram_range=(1, 2), min_df=1)
    X = vectorizer.fit_transform(combined_texts)
    model = MultinomialNB()
    model.fit(X, combined_labels)
    
    return model, vectorizer, combined_texts, combined_labels

def initialize_festival_vocabulary(dataset, labels):
    """Add festival keywords to the initial dataset"""
    print("🎪 Initializing festival vocabulary...")
    
    keywords_added = 0
    for keyword in FESTIVAL_KEYWORDS:
        if keyword not in dataset:
            dataset.append(keyword)
            labels.append("positive")  # Festival keywords are generally positive
            keywords_added += 1
    
    print(f"✅ Added {keywords_added} festival keywords to vocabulary")
    return dataset, labels

def learn_new_words_batch(unknown_words, labels_list, dataset, labels):
    """Teach model multiple new words at once and save to disk"""
    # NEW: Add to learned words dictionary
    global learned_words_dict
    for word, label in zip(unknown_words, labels_list):
        learned_words_dict[word] = label
        print(f"✅ Learned new word: '{word}' → {label}")
    
    # Add to dataset for model training
    dataset.extend(unknown_words)
    labels.extend(labels_list)
    
    # CHANGED: Use CountVectorizer to ensure learned words are included
    vectorizer = CountVectorizer(max_features=20000, ngram_range=(1, 2), min_df=1)
    X = vectorizer.fit_transform(dataset)
    
    model = MultinomialNB()
    model.fit(X, labels)
    
    # NEW: Save learned words to disk
    save_learned_words()
    
    return model, vectorizer, dataset, labels

def learn_from_context(unknown_words, known_words_sentiment, overall_sentiment):
    learned_words = {}
    
    for word in unknown_words:
        # Check if it's a festival keyword (shouldn't happen with initialization)
        if word in FESTIVAL_KEYWORDS:
            learned_words[word] = "positive"
            continue
            
        # NEW: Check if word was previously learned
        if word in learned_words_dict:
            learned_words[word] = learned_words_dict[word]
            print(f"🔍 Using previously learned sentiment for '{word}': {learned_words_dict[word]}")
            continue
            
        positive_context = 0
        negative_context = 0
        
        for context_word, sentiment in known_words_sentiment.items():
            if sentiment == "positive":
                positive_context += 1
            elif sentiment == "negative":
                negative_context += 1
        
        if positive_context > negative_context:
            label = "positive"
        elif negative_context > positive_context:
            label = "negative"
        else:
            label = overall_sentiment.lower()
        
        learned_words[word] = label
    
    return learned_words

def analyze_feedback(feedback, model, vectorizer):
    words = feedback.split()
    sentiment_result = {"positive": [], "negative": [], "unknown": []}
    known_words_sentiment = {}

    # First, check for multi-word festival terms
    feedback_lower = feedback.lower()
    detected_multiword_terms = []
    
    for keyword in FESTIVAL_KEYWORDS:
        if " " in keyword and keyword in feedback_lower:
            detected_multiword_terms.append(keyword)
            # Mark all words in the multi-word term as positive
            for word in keyword.split():
                if word not in sentiment_result["positive"]:
                    sentiment_result["positive"].append(word)
                    known_words_sentiment[word] = "positive"

    # Then process individual words
    for word in words:
        clean_word = word.lower()
        
        # Skip if already processed as part of multi-word term
        if clean_word in [w for term in detected_multiword_terms for w in term.split()]:
            continue
            
        # Check if it's a single-word festival keyword
        if clean_word in FESTIVAL_KEYWORDS:
            sentiment_result["positive"].append(clean_word)
            known_words_sentiment[clean_word] = "positive"
        # NEW: Check if word was previously learned
        elif clean_word in learned_words_dict:
            sentiment = learned_words_dict[clean_word]
            sentiment_result[sentiment].append(clean_word)
            known_words_sentiment[clean_word] = sentiment
            print(f"🔍 Recognized learned word: '{clean_word}' → {sentiment}")
        elif clean_word not in vectorizer.vocabulary_:
            sentiment_result["unknown"].append(clean_word)
        else:
            X = vectorizer.transform([clean_word])
            pred = model.predict(X)[0]
            sentiment_result[pred].append(clean_word)
            known_words_sentiment[clean_word] = pred

    pos_count = len(sentiment_result["positive"])
    neg_count = len(sentiment_result["negative"])

    # 🔥 FIXED: Enhanced sentiment calculation with festival priority
    has_festival_keywords = len(detected_multiword_terms) > 0 or any(word in FESTIVAL_KEYWORDS for word in words)
    
    if has_festival_keywords:
        # Festival context: presence of festival keywords suggests positive sentiment
        print(f"🎪 Festival context detected - boosting positive sentiment")
        if pos_count >= neg_count:  # Equal or more positive words
            overall = "positive"
        else:
            # Even with more negative words, if festival context exists, use VADER
            vader_score = sia.polarity_scores(feedback)["compound"]
            if vader_score >= -0.05:  # Slightly relaxed threshold for festival content
                overall = "positive"
            else:
                overall = "negative"
    else:
        # Original logic for non-festival content
        if sentiment_result["unknown"]:
            vader_score = sia.polarity_scores(feedback)["compound"]
            if vader_score >= 0.05:
                overall = "positive"
            elif vader_score <= -0.05:
                overall = "negative"
            else:
                overall = "neutral"
        else:
            if pos_count > neg_count:
                overall = "positive"
            elif neg_count > pos_count:
                overall = "negative"
            else:
                overall = "neutral"

    return sentiment_result, overall, known_words_sentiment, detected_multiword_terms

def is_festival_related(feedback, result, multiword_terms):
    """Check if feedback contains festival-related keywords"""
    festival_words_in_feedback = []
    
    # Add multi-word terms first
    festival_words_in_feedback.extend(multiword_terms)
    
    # Then check individual words
    for word in feedback.lower().split():
        if word in FESTIVAL_KEYWORDS and word not in festival_words_in_feedback:
            festival_words_in_feedback.append(word)
    
    # Also check known positive words for festival terms
    for word in result["positive"]:
        if word in FESTIVAL_KEYWORDS and word not in festival_words_in_feedback:
            festival_words_in_feedback.append(word)
    
    return len(festival_words_in_feedback) > 0, festival_words_in_feedback

# ================= FESTIVAL-SPECIFIC FINE-TUNING =================
def extract_keywords(words):
    return [w for w in words if w not in STOPWORDS and len(w) > 3]

def add_to_festival_dataset(feedback, overall, festival, region, result):
    """Add positive festival feedback to the fine-tuning dataset"""
    # Load existing festival dataset
    festival_texts, festival_labels = load_festival_dataset()
    
    # Add this feedback as a training example
    festival_texts.append(feedback.lower())
    festival_labels.append(overall)  # Use the predicted sentiment as label
    
    # Save updated festival dataset
    save_festival_dataset(festival_texts, festival_labels)
    
    # Also store in Firebase for regional insights
    keywords = extract_keywords(result["positive"])
    
    insight = {
        "festival": festival,
        "region": region,
        "keywords": keywords,
        "feedback_raw": feedback,
        "sentiment": overall,
        "timestamp": datetime.utcnow()
    }

    print("\n🎉 Adding to Festival Fine-tuning Dataset")
    print(f"📌 Festival Insight: {festival} in {region}")
    print(f"🔑 Keywords: {keywords}")

    # Store into Firebase Firestore
    db.collection("festival_feedback").add(insight)
    print("🔥 Data stored in Firestore and festival dataset!")
    
    return len(festival_texts)

def retrain_with_festival_data(base_dataset, base_labels):
    """Retrain model with base data + accumulated festival data"""
    festival_texts, festival_labels = load_festival_dataset()
    
    if festival_texts:
        print(f"🔄 Retraining with {len(festival_texts)} festival examples...")
        return train_model_with_festival_data(base_dataset, base_labels, festival_texts, festival_labels)
    else:
        print("ℹ️ No festival data yet, using base model only")
        return train_model(base_dataset, base_labels)

# =============================================================

if __name__ == "__main__":
    # NEW: Load learned words at startup
    load_learned_words()
    
    # Try to load saved model first
    model, vectorizer, dataset, labels = load_saved_model()
    
    if model is None:
        print("🆕 No saved model found. Training from scratch...")
        # Load base dataset
        dataset_path = "training.1600000.processed.noemoticon.csv"
        base_texts, base_labels = load_sentiment140_dataset(dataset_path)
        
        # Add festival keywords to base dataset
        base_texts, base_labels = initialize_festival_vocabulary(base_texts, base_labels)
        
        # Train with base + any existing festival data
        model, vectorizer, dataset, labels = retrain_with_festival_data(base_texts, base_labels)
        
        # Save the initial model
        save_model(model, vectorizer, dataset, labels)
    else:
        print(f"✅ Loaded saved model with {len(dataset)} training examples")
        print(f"📊 Vocabulary size: {len(vectorizer.vocabulary_)} words")
        print(f"🎪 Festival keywords in vocabulary: {len([w for w in FESTIVAL_KEYWORDS if w in vectorizer.vocabulary_])}")
        print(f"📚 Previously learned words: {len(learned_words_dict)}")
        
        # Check if we have new festival data to incorporate
        festival_texts, festival_labels = load_festival_dataset()
        current_festival_count = len([l for l in labels if l in ['positive', 'negative']]) - 1600000
        if len(festival_texts) > current_festival_count:
            print("🔄 New festival data found, retraining...")
            base_texts, base_labels = load_sentiment140_dataset("training.1600000.processed.noemoticon.csv")
            model, vectorizer, dataset, labels = retrain_with_festival_data(base_texts, base_labels)
            save_model(model, vectorizer, dataset, labels)

    print("🚀 Festival-Aware Sentiment Analysis")
    print("💡 Base: Sentiment140 | Fine-tuning: Festival-specific feedback")
    print(f"🎪 Pre-loaded {len(FESTIVAL_KEYWORDS)} festival keywords")
    print(f"📚 Previously learned: {len(learned_words_dict)} words")

    while True:
        feedback = input("\n👉 Enter your feedback (type 'exit' to quit): ")
        if feedback.lower() == "exit":
            break

        result, overall, known_words_sentiment, multiword_terms = analyze_feedback(feedback, model, vectorizer)
        
        # Check if feedback is festival-related
        is_festival, festival_words = is_festival_related(feedback, result, multiword_terms)

        print("\n✅ Feedback:", feedback)
        print("🔎 Word-level Sentiment:", result)
        print("🌍 Overall Sentiment:", overall.capitalize())
        
        if multiword_terms:
            print(f"🎪 Multi-word festival terms: {multiword_terms}")
        if is_festival:
            print(f"🎪 Festival-related words detected: {festival_words}")

        unknown_words = result["unknown"]
        if unknown_words:
            print("\n🧠 Learning from context...")
            learned_words = learn_from_context(unknown_words, known_words_sentiment, overall)
            
            words_to_learn = list(learned_words.keys())
            labels_to_assign = list(learned_words.values())
            
            model, vectorizer, dataset, labels = learn_new_words_batch(
                words_to_learn, labels_to_assign, dataset, labels
            )
            
            print(f"📚 Learned {len(learned_words)} new words automatically!")
            save_model(model, vectorizer, dataset, labels)

        # Festival-specific processing
        if overall == "positive":
            if is_festival:
                # Auto-detect festival name from keywords
                auto_festival = festival_words[0] if festival_words else "unknown"
                festival = input(f"🏮 Enter festival name (auto-detected: {auto_festival}): ") or auto_festival
                region = input("📍 Enter region: ")
                festival_count = add_to_festival_dataset(feedback, overall, festival, region, result)
                print(f"🎯 Total festival examples: {festival_count}")
            else:
                print("⚠️ Positive feedback but not festival-related. Skipping festival processing.")
        else:
            print("⚠️ Skipping festival processing (feedback not positive).")

    print("\n🎯 Session completed! Model improves with each festival feedback.")