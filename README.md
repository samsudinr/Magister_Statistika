# UTS Object Detection and Recognition - Bagian I

Pengumpulan dan persiapan data untuk klasifikasi tiga kategori makanan Indonesia
(rendang, gado-gado, bakso).

<img width="1796" height="714" alt="Screenshot 2026-11-27 at 20 15 40" src="https://github.com/user-attachments/assets/16b83fd9-d96e-4c55-bd82-e26a9b5d0173" />

<img width="1387" height="756" alt="Screenshot 2026-11-27 at 20 16 10" src="https://github.com/user-attachments/assets/fcc3f34e-4843-4c46-9cc6-6d31fa049ca0" />


<img width="390" height="798" alt="Screenshot 2026-11-27 at 20 16 37" src="https://github.com/user-attachments/assets/5d941e09-45c1-4270-bb93-581c0786b4e0" />


## Dataset
Sumber utama: Indonesian Food Image, Mendeley Data, DOI 10.17632/vtjd68bmwt.1
https://data.mendeley.com/datasets/vtjd68bmwt/1

Unduh berkas ZIP dari halaman tersebut dan letakkan di `data/raw/`. Periksa lisensi pada
halaman dataset sebelum digunakan atau dibagikan ulang.
Foto buatan sendiri (opsional): `data/own/<nama_kelas>/*.jpg`.

## Menjalankan
Python:
    pip install -r requirements.txt
    python prepare_dataset.py --raw-dir data/raw --out-dir data/processed

Streamlit:
    streamlit run app.py

Docker:
    docker compose up --build app                 # Streamlit di http://localhost:8501
    docker compose --profile batch run --rm pipeline
    JUPYTER_TOKEN=rahasia docker compose --profile notebook up notebook

## Keluaran
- data/processed/{train,val,test,unseen,train_aug}/<kelas>/*.jpg
- data/processed/arrays_64x64.npz (untuk ANN), normalization.json
- outputs/dataset_manifest.csv, summary.json, figures/*.png
