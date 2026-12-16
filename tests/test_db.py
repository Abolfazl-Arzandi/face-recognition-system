"""تست منطق دیتابیس: کد ثابت می‌ماند، نفر جدید کد جدید می‌گیرد، بعد از reload هم پایدار است."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from face_system import FaceDatabase  # noqa: E402

rng = np.random.default_rng(42)


def rand_emb():
    v = rng.normal(size=128)
    return v / np.linalg.norm(v)


def main():
    tmp = os.path.join(tempfile.mkdtemp(), "faces.json")
    db = FaceDatabase(tmp)
    assert db.persons == []

    a = rand_emb()
    b = rand_emb()
    pa = db.add_person(a)
    assert pa["code"] == "P-001", pa

    # همان نفر با کمی نویز -> همان کد
    a_noisy = a + rng.normal(scale=0.02, size=128)
    found, dist = db.match(a_noisy, tolerance=0.55)
    assert found is not None and found["code"] == "P-001", (found, dist)

    # نفر کاملاً متفاوت -> کد جدید
    found2, dist2 = db.match(b, tolerance=0.55)
    assert found2 is None, (found2, dist2)
    pb = db.add_person(b)
    assert pb["code"] == "P-002", pb

    # ذخیره و بارگذاری مجدد -> کدها سر جایشان
    db.save()
    db2 = FaceDatabase(tmp)
    assert [p["code"] for p in db2.persons] == ["P-001", "P-002"]
    found3, _ = db2.match(a_noisy, tolerance=0.55)
    assert found3["code"] == "P-001"
    pc = db2.add_person(rand_emb())
    assert pc["code"] == "P-003", pc  # next_id درست ادامه پیدا می‌کند

    # --- حذف و ادغام (دسترسی به دیتابیس) -----------------------------------
    assert db2.delete_person("P-003") is True
    assert [p["code"] for p in db2.persons] == ["P-001", "P-002"]
    assert db2.delete_person("P-999") is False            # کد ناموجود
    assert db2.merge_persons("P-001", "P-002") is True
    assert [p["code"] for p in db2.persons] == ["P-001"]
    keep = db2.get("P-001")
    assert keep["visits"] == 2, keep                      # ۱ + ۱ از نفر ادغام‌شده
    assert len(keep["embeddings"]) >= 2, keep             # نمونه‌های هر دو نفر ماند
    db3 = FaceDatabase(tmp)                                # بعد از reload هم حذف‌ها پایدارند
    assert [p["code"] for p in db3.persons] == ["P-001"]
    pd_ = db3.add_person(rand_emb())
    assert pd_["code"] == "P-004", pd_                     # next_id بعد از حذف عقب نمی‌رود

    print("OK: همه تست‌های دیتابیس پاس شدند (کد ثابت، حذف، ادغام، reload).")


if __name__ == "__main__":
    main()
