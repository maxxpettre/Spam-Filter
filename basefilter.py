import os

class BaseFilter:
    def train(self, corpus_dir):
        pass
    def classify_file(self, filepath):
        raise NotImplemented("Subclass must have classify file")
    def test(self, corpus_dir):
        pred_path = os.path.join(corpus_dir, "!prediction.txt")
        lines = []

        for file in sorted(os.listdir(corpus_dir)):
            if file.startswith("!"):
                continue
            filepath = os.path.join(corpus_dir, file)
            if not os.path.isfile(filepath):
                continue
            label = self.classify_file(filepath)
            lines.append(f"{file} {label}\n")
        with open(pred_dict, "w", encoding = "utf-8") as f:
            f.writelines(lines)