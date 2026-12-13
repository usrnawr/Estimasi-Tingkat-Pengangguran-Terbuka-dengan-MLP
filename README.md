# TPT Estimation — Tahap 4

Aplikasi Streamlit untuk menampilkan estimasi TPT kabupaten/kota Indonesia berdasarkan enam fitur: AHH, HLS, RLS, P0, JPM, dan PPK.

## Isi folder
- `app.py`: aplikasi Streamlit.
- `models/`: model MLP-A (utama), Linear Regression, Random Forest, MLP-B (post-hoc), dan konfigurasi.
- `assets/data/`: dataset bersih dan kamus data Tahap 4.
- `assets/results/`: hasil eksperimen resmi Tahap 4 dalam CSV.
- `assets/figures/`: grafik hasil eksperimen Tahap 4.
- `requirements.txt`: kebutuhan aplikasi web dan pustaka penelitian Tahap 4.

## Menjalankan di Windows (PowerShell)
1. Buka folder project ini di VS Code.
2. Buat virtual environment: `python -m venv venv`
3. Aktifkan: `.\venv\Scripts\Activate.ps1`
4. Instal library: `python -m pip install --upgrade pip` lalu `pip install -r requirements.txt`
5. Jalankan: `streamlit run app.py`
6. Buka alamat lokal yang ditampilkan terminal (biasanya `http://localhost:8501`).

## Catatan metodologi
- MLP-A adalah model utama Tahap 4.
- MLP-B adalah eksperimen temporal tambahan berstatus post-hoc, bukan pengganti MLP-A.
- Evaluasi 2024 di tab aplikasi menghitung ulang metrik dari dataset yang sedang dimuat dan model artefak tunggal.
- Tab Hasil Tahap 4 membaca ringkasan eksperimen tersimpan, termasuk rata-rata 10 seed untuk MLP-A dan Random Forest serta GroupKFold. Karena itu, hasil pada dua tab tersebut tidak selalu identik.
- Ridge dan Dummy tersedia pada tabel hasil eksperimen, tetapi tidak ditampilkan sebagai prediktor input manual karena artefak modelnya tidak tersedia di folder `models/`.
- Hasil estimasi merupakan keluaran model dan bukan angka resmi BPS.

Sumber dataset: Badan Pusat Statistik (BPS).
