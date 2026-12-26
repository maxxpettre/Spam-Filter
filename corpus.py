import os


class Corpus:
    def __init__(self, corpus_dir):
        self.corpus_dir = corpus_dir

    def emails(self):
        for fname in sorted(os.listdir(self.corpus_dir)):
            if fname.startswith("!"):
                continue
            filepath = os.path.join(self.corpus_dir, fname)
            if not os.path.isfile(filepath):
                continue
            with open(filepath, "r", encoding="utf-8") as f:
                yield fname, f.read()