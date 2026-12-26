import os
from corpus import Corpus
from utils import read_classification_from_file


class TrainingCorpus(Corpus):
    def __init__(self, corpus_dir):
        super().__init__(corpus_dir)
        truth_path = os.path.join(corpus_dir, "!truth.txt")
        self.truths = read_classification_from_file(truth_path)

    def get_class(self, filename):
        return self.truths[filename]

    def is_spam(self, filename):
        return self.get_class(filename) == "SPAM"

    def is_ham(self, filename):
        return self.get_class(filename) == "OK"

    def spams(self):
        for filename, body in self.emails():
            if self.is_spam(filename):
                yield filename, body

    def hams(self):
        for filename, body in self.emails():
            if self.is_ham(filename):
                yield filename, body