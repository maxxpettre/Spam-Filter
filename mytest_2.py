import os
from filter import MyFilter
import time
from filter2 import MyFilter2
from confmat import BinaryConfusionMatrix
from utils import read_classification_from_file
from quality import compute_quality_for_corpus

from quality import quality_score


def check_pair(train_dir, test_dir, name):
    flt = name()
    flt.train(train_dir)
    flt.test(test_dir)

    pred_file = os.path.join(test_dir, "!prediction.txt")
    truth_file = os.path.join(test_dir, "!truth.txt")

    try:
        truth_dict = read_classification_from_file(truth_file)
        pred_dict = read_classification_from_file(pred_file)

        cm = BinaryConfusionMatrix(pos_tag="SPAM", neg_tag="OK")
        cm.compute_from_dicts(truth_dict, pred_dict)
        c = cm.as_dict()

        score = quality_score(c["tp"], c["tn"], c["fp"], c["fn"])

        print(f"=== {train_dir} -> {test_dir} ===")
        print(f"Quality: {score:.4f}")
        print(f"TP (спам пойман):      {c['tp']}")
        print(f"TN (OK пропущен):      {c['tn']}")
        print(f"FP (OK -> SPAM, x10!): {c['fp']}")
        print(f"FN (спам пропущен):    {c['fn']}\n")
    finally:
        if os.path.exists(pred_file):
            os.remove(pred_file)


def check_pair_2(train_dir, test_dir, name):
    flt = name()

    t0 = time.time()
    flt.train(train_dir)
    t1 = time.time()
    flt.test(test_dir)
    t2 = time.time()

    try:
        score = compute_quality_for_corpus(test_dir)
        print(f"{train_dir} -> {test_dir}: quality = {score:.4f} "
              f"(train: {t1 - t0:.2f}s, test: {t2 - t1:.2f}s)")
    finally:
        pred_file = os.path.join(test_dir, "!prediction.txt")
        if os.path.exists(pred_file):
            os.remove(pred_file)


def check_without_train_2(test_dir):
    flt = MyFilter()
    flt.test(test_dir)
    pred_file = os.path.join(test_dir, "!prediction.txt")
    assert os.path.exists(pred_file), "!prediction.txt не создался!"
    os.remove(pred_file)
    print("Тест без train(): OK")

if __name__ == "__main__":
    
    print("First")
    check_pair("1", "2", MyFilter)
    check_pair("2", "1", MyFilter)
    print("Second")
    check_pair("1", "2", MyFilter2)
    check_pair("2", "1", MyFilter2)
    

    print("First")
    check_pair_2("1", "2", MyFilter)
    check_pair_2("2", "1", MyFilter)
    print("Second")
    check_pair_2("1", "2", MyFilter2)
    check_pair_2("2", "1", MyFilter2)
