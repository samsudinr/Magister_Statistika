# UTS Object Detection and Recognition - Bagian I

Pengumpulan dan persiapan data untuk klasifikasi tiga kategori makanan Indonesia
(rendang, gado-gado, bakso).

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
