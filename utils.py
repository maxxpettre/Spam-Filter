

def read_classification_from_file(filepath):
    result = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line == "":
                continue
            parts = line.split()
            result[parts[0]] = parts[1]
    return result
