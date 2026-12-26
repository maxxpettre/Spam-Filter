import math
import os
import re
from collections import Counter

from corpus import Corpus
from trainingcorpus import TrainingCorpus


class MyFilter2:
    def __init__(self):
        # Count how many spam and ham emails contain each word
        self.spam_word_counts = Counter()
        self.ham_word_counts = Counter()
        self.vocabulary = set()

        # Total number of training emails in each class
        self.spam_email_count = 0
        self.ham_email_count = 0

        # Filter settings
        self.mu = 200
        self.spam_threshold = 1.0
        self.is_trained = False

    def extract_words(self, email_text):
        # Collect unique words and simple spam features from one email
        words = set()

        # Split email into headers and body at the first empty line
        parts = re.split(r"\r?\n\r?\n", email_text, maxsplit=1)
        headers = parts[0]
        body = parts[1] if len(parts) > 1 else ""

        # Get words from the Subject line and mark them with "SUBJ_"
        for line in headers.splitlines():
            if line.lower().startswith("subject:"):
                subject = line[8:].lower()
                for word in re.findall(r"[a-zA-Z]{3,}", subject):
                    words.add("SUBJ_" + word)

        # Check for links and HTML in the email body
        body_lower = body.lower()
        if "http://" in body_lower or "https://" in body_lower or "www." in body_lower:
            words.add("HAS_LINK")
        if "<html" in body_lower or "<a href" in body_lower:
            words.add("HAS_HTML")

        # Remove HTML tags and get regular words (at least 3 letters)
        clean_body = re.sub(r"<[^>]+>", " ", body_lower)
        body_words = re.findall(r"[a-zA-Z]{3,}", clean_body)
        words.update(body_words)

        return words

    def train(self, train_corpus_dir):
        corpus = TrainingCorpus(train_corpus_dir)

        # Reset old data before training
        self.spam_word_counts = Counter()
        self.ham_word_counts = Counter()
        self.spam_email_count = 0
        self.ham_email_count = 0

        # Count words in all spam emails
        for filename, body in corpus.spams():
            self.spam_email_count += 1
            words = self.extract_words(body)
            self.spam_word_counts.update(words)

        # Count words in all ham (OK) emails
        for filename, body in corpus.hams():
            self.ham_email_count += 1
            words = self.extract_words(body)
            self.ham_word_counts.update(words)

        # Keep only words that appear in at least 2 emails
        all_words = set(self.spam_word_counts.keys()) | set(self.ham_word_counts.keys())
        self.vocabulary = set()
        for word in all_words:
            total_appearances = self.spam_word_counts[word] + self.ham_word_counts[word]
            if total_appearances >= 2:
                self.vocabulary.add(word)

        self.is_trained = (self.spam_email_count > 0 and self.ham_email_count > 0)

    def classify_email(self, email_text):
        # If the filter was not trained, return OK by default
        if not self.is_trained:
            return "OK"

        total_emails = self.spam_email_count + self.ham_email_count
        spam_score = math.log(self.spam_email_count / total_emails)
        ham_score = math.log(self.ham_email_count / total_emails)

        words = self.extract_words(email_text)

        for word in words:
            # Ignore unknown words
            if word not in self.vocabulary:
                continue

            # Background probability of the word across all emails
            total_word_count = self.spam_word_counts[word] + self.ham_word_counts[word]
            background_prob = total_word_count / total_emails

            # Dirichlet smoothing
            spam_prob = (self.spam_word_counts[word] + self.mu * background_prob) / (
                self.spam_email_count + self.mu
            )
            ham_prob = (self.ham_word_counts[word] + self.mu * background_prob) / (
                self.ham_email_count + self.mu
            )

            spam_score += math.log(spam_prob)
            ham_score += math.log(ham_prob)

        # Mark as SPAM only if spam_score is much higher than ham_score
        if (spam_score - ham_score) > self.spam_threshold:
            return "SPAM"
        return "OK"

    def test(self, test_corpus_dir):
        corpus = Corpus(test_corpus_dir)
        prediction_file = os.path.join(test_corpus_dir, "!prediction.txt")

        with open(prediction_file, "w", encoding="utf-8") as file:
            for filename, body in corpus.emails():
                result = self.classify_email(body)
                file.write(f"{filename} {result}\n")