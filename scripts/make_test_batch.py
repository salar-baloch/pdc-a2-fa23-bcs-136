"""Make a test batch from YOUR train.txt:  python scripts/make_test_batch.py train.txt data/batch_01.csv [--wrong]
--wrong shuffles labels so the new model should get REJECTED (use it to test the reject path)."""
import sys, random, csv
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
rows = [(i, i.split("/")[0]) for i in random.Random().sample(ids, 1000)]
if "--wrong" in sys.argv:
    labs = [l for _, l in rows]; random.shuffle(labs); rows = [(i, l) for (i, _), l in zip(rows, labs)]
w = csv.writer(open(sys.argv[2], "w", newline="")); w.writerow(["image_id", "label"]); w.writerows(rows)
