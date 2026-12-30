"""Assignment 4: face authentication with FaceNet512 and cosine distance."""
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from deepface import DeepFace

PHOTO_DIR = Path("known_faces")        # known_faces/<name>/<n>.jpg
DB_FILE = Path("embeddings.npz")       # stored embeddings
TEST_FILE = Path("test_results.csv")   # threshold test data
LOG_FILE = Path("auth_log.csv")        # access attempts
THRESHOLD = 0.30                       # grant if cosine distance <= this
SAMPLES = 5


def get_embeddings(image):
    """Return one normalized embedding for each detected face."""
    try:
        results = DeepFace.represent(
            img_path=image, model_name="Facenet512",
            detector_backend="yunet", enforce_detection=True, align=True)
    except ValueError as error:
        if "could not be detected" in str(error).lower():
            return []
        raise
    vectors = [np.array(r["embedding"], dtype=np.float32) for r in results]
    return [v / np.linalg.norm(v) for v in vectors]


def build_database():
    """Generate embeddings for all saved photos and store them."""
    names, vectors = [], []
    for path in sorted(PHOTO_DIR.glob("*/*.jpg")):
        image = cv2.imread(str(path))
        found = get_embeddings(image) if image is not None else []
        if len(found) == 1:
            names.append(path.parent.name)
            vectors.append(found[0])
        else:
            print(f"Skipped {path}: {len(found)} faces")
    if vectors:
        np.savez(DB_FILE, names=np.array(names), vectors=np.stack(vectors))
        print(f"Stored {len(names)} embeddings, {len(set(names))} user(s).")
    return names, vectors


def load_database():
    if not DB_FILE.exists():
        build_database()
    if not DB_FILE.exists():
        print("No registered users. Register first.")
        return None
    data = np.load(DB_FILE)
    return data["names"], data["vectors"]


def capture(message):
    """Show the webcam. SPACE returns a frame, Q returns None."""
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Cannot open the webcam.")
    result = None
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        view = frame.copy()
        cv2.putText(view, f"{message} | SPACE: capture  Q: cancel", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Camera", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            result = frame
        if key in (ord(" "), ord("q")):
            break
    camera.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return result


def register():
    name = input("New user's name: ").strip()
    if not name or Path(name).name != name or name.lower() == "unknown":
        print("Invalid name.")
        return
    folder = PHOTO_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    saved, number = 0, 0
    while saved < SAMPLES:
        frame = capture(f"Sample {saved + 1}/{SAMPLES}")
        if frame is None:
            break
        if len(get_embeddings(frame)) != 1:
            print("Exactly one face must be visible. Try again.")
            continue
        number += 1
        while (folder / f"{number}.jpg").exists():
            number += 1
        if not cv2.imwrite(str(folder / f"{number}.jpg"), frame):
            print("Could not save the photo.")
            break
        saved += 1
    build_database()


def best_match(vector, names, vectors):
    distances = 1.0 - vectors @ vector      # cosine distance
    i = int(np.argmin(distances))
    return str(names[i]), float(distances[i])


def scan(database):
    """Capture one face. Return (closest name, distance) or None."""
    frame = capture("Look at the camera")
    if frame is None:
        return None
    found = get_embeddings(frame)
    if len(found) != 1:
        print(f"ACCESS DENIED: need exactly one face, found {len(found)}.")
        return None
    return best_match(found[0], *database)


def append_row(path, header, row):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new:
            writer.writerow(header)
        writer.writerow(row)


def authenticate():
    database = load_database()
    result = scan(database) if database else None
    if result is None:
        return
    name, distance = result
    granted = distance <= THRESHOLD
    if granted:
        print(f"ACCESS GRANTED: welcome {name} (distance {distance:.3f})")
    else:
        print(f"ACCESS DENIED: unknown user (distance {distance:.3f})")
    append_row(LOG_FILE, ["time", "user", "distance", "granted"],
               [datetime.now().isoformat(timespec="seconds"),
                name if granted else "Unknown", f"{distance:.3f}", granted])


def record_test():
    database = load_database()
    if not database:
        return
    actual = input("Who is really at the camera? (name or unknown): ").strip()
    if actual.lower() == "unknown":
        actual = "unknown"
    elif actual not in database[0]:
        print("Not a registered name. Check spelling and capitals.")
        return
    result = scan(database)
    if result:
        append_row(TEST_FILE, ["actual", "closest", "distance"],
                   [actual, result[0], f"{result[1]:.4f}"])
        print(f"Recorded: closest={result[0]}, distance={result[1]:.3f}")


def evaluate():
    """Compare thresholds using the recorded test attempts."""
    if not TEST_FILE.exists():
        print("Record some test attempts first.")
        return
    with TEST_FILE.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    print(f"{len(rows)} attempts\nThreshold  Correct  FalseAccept  FalseReject")
    for t in np.arange(0.20, 0.51, 0.05):
        correct = false_accept = false_reject = 0
        for row in rows:
            accepted = float(row["distance"]) <= t
            genuine = row["actual"] != "unknown"
            if accepted and row["closest"] != row["actual"]:
                false_accept += 1      # stranger or wrong identity
            elif genuine and not accepted:
                false_reject += 1
            else:
                correct += 1
        print(f"{t:9.2f}  {correct:7}  {false_accept:11}  {false_reject:11}")


def main():
    actions = {"1": register, "2": authenticate,
               "3": record_test, "4": evaluate}
    while True:
        choice = input("\n1 Register  2 Login  3 Record test  "
                       "4 Threshold report  5 Exit: ").strip()
        if choice == "5":
            break
        if choice in actions:
            actions[choice]()


if __name__ == "__main__":
    main()