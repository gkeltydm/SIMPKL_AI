from fastapi import FastAPI, UploadFile, File, Form
from deepface import DeepFace
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
FACE_DIR = "faces"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FACE_DIR, exist_ok=True)


@app.get("/")
def root():

    return {
        "status": "SIMPKL AI READY"
    }

@app.post("/detect-face")
async def detect_face(
    image: UploadFile = File(...)
):

    image_path = os.path.join(
        UPLOAD_DIR,
        image.filename
    )

    with open(
        image_path,
        "wb"
    ) as buffer:

        shutil.copyfileobj(
            image.file,
            buffer
        )

    try:

        faces = DeepFace.extract_faces(
            img_path=image_path,
            enforce_detection=True
        )

        return {
            "detected": True,
            "message": "Wajah terdeteksi"
        }

    except Exception:

        return {
            "detected": False,
            "message": "Wajah tidak terdeteksi"
        }


@app.post("/verify-face")
async def verify_face(
    selfie: UploadFile = File(...),
    siswa_id: int = Form(...)
):

    selfie_path = os.path.join(
        UPLOAD_DIR,
        selfie.filename
    )

    with open(
        selfie_path,
        "wb"
    ) as buffer:

        shutil.copyfileobj(
            selfie.file,
            buffer
        )

    siswa_folder = os.path.join(
        FACE_DIR,
        f"siswa_{siswa_id}"
    )

    if not os.path.exists(
        siswa_folder
    ):

        return {
            "verified": False,
            "distance": 999,
            "message": "Folder wajah tidak ditemukan"
        }

    try:

        faces = DeepFace.extract_faces(
            img_path=selfie_path,
            enforce_detection=False
        )

        if len(faces) == 0:

            return {
                "verified": False,
                "distance": 999,
                "message": "Wajah tidak terdeteksi"
            }

    except Exception:

        return {
            "verified": False,
            "distance": 999,
            "message": "Wajah tidak terdeteksi"
        }

    verified = False
    best_distance = 999
    best_file = ""

    for file in os.listdir(
        siswa_folder
    ):

        reference_path = os.path.join(
            siswa_folder,
            file
        )

        try:

            result = DeepFace.verify(

                img1_path=selfie_path,

                img2_path=reference_path,

                model_name="Facenet512",

                enforce_detection=False

            )

            distance = float(
                result["distance"]
            )

            print(
                "FILE:",
                file,
                "DISTANCE:",
                distance
            )

            if distance < best_distance:

                best_distance = distance
                best_file = file

            if distance <= 0.30:

                verified = True
                break

        except Exception as e:

            print(
                "ERROR:",
                e
            )

    print(
        "BEST FILE:",
        best_file
    )

    print(
        "BEST DISTANCE:",
        best_distance
    )

    return {

        "verified": verified,

        "distance": float(
            best_distance
        ),

        "matched_file": best_file,

        "message":
            "Wajah cocok"
            if verified
            else
            "Wajah tidak sesuai"

    }