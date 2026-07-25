"""
database.py
===========
Koneksi ke PostgreSQL + PostGIS dan setup tabel.
Nyimpen hasil deteksi bencana biar bisa dipake heatmap/choropleth
tanpa proses ulang tiap kali buka dashboard.
"""

from sqlalchemy import create_engine, text
import os

# koneksi ke database yang jalan di docker
# format: postgresql://user:password@host:port/nama_db
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_URL = f"postgresql://postgres:flood123@{DB_HOST}:5432/flood_db"

engine = create_engine(DB_URL)


def setup_database():
    """Bikin tabel & aktifin PostGIS. Dijalanin sekali di awal doang."""
    with engine.connect() as conn:
        # aktifin ekstensi PostGIS, ini yang bikin kita bisa nyimpen
        # koordinat sebagai titik geografis, bukan cuma angka biasa
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))

        # tabel utama buat nyimpen semua hasil deteksi
        # dataset_nama ditambahin biar tiap tweet ketauan dia
        # asalnya dari file import yang mana
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS deteksi_bencana (
                id           SERIAL PRIMARY KEY,
                teks         TEXT,
                bencana      VARCHAR(20),
                confidence   FLOAT,
                lokasi_nama  VARCHAR(100),
                lat          FLOAT,
                lon          FLOAT,
                geom         GEOGRAPHY(POINT, 4326),
                dataset_nama VARCHAR(150) DEFAULT 'Tanpa Nama',
                dibuat_pada  TIMESTAMP DEFAULT NOW()
            );
        """))

        # jaga-jaga kalo tabelnya udah kebuat duluan
        # sebelum kolom dataset_nama ada (biar ga perlu drop table
        # terus data lama ilang semua)
        conn.execute(text("""
            ALTER TABLE deteksi_bencana
            ADD COLUMN IF NOT EXISTS dataset_nama VARCHAR(150) DEFAULT 'Tanpa Nama';
        """))

        conn.commit()
    print("Database siap: tabel deteksi_bencana dibuat/diupdate.")


def simpan_hasil(teks, bencana, confidence, lokasi_nama, lat, lon, dataset_nama="Tanpa Nama"):
    """Simpan satu hasil deteksi ke database. Kalo dataset_nama
    ga diisi pas manggil fungsi ini, otomatis kepake 'Tanpa Nama'."""
    with engine.connect() as conn:
        conn.execute(text("""
            INSERT INTO deteksi_bencana
                (teks, bencana, confidence, lokasi_nama, lat, lon, geom, dataset_nama)
            VALUES
                (:teks, :bencana, :conf, :nama, :lat, :lon,
                 ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography, :dataset)
        """), {
            "teks": teks, "bencana": bencana, "conf": confidence,
            "nama": lokasi_nama, "lat": lat, "lon": lon, "dataset": dataset_nama
        })
        conn.commit()


def ambil_semua_titik():
    """Ambil semua titik buat heatmap/choropleth, sekalian teks
    dan confidence-nya biar bisa dipake buat panel detail provinsi."""
    with engine.connect() as conn:
        hasil = conn.execute(text("""
            SELECT teks, bencana, confidence, lokasi_nama, lat, lon
            FROM deteksi_bencana
        """))
        return [dict(row._mapping) for row in hasil]


def hitung_statistik():
    """Hitung sebaran bencana buat ditampilin."""
    with engine.connect() as conn:
        hasil = conn.execute(text("""
            SELECT bencana, COUNT(*) as jumlah
            FROM deteksi_bencana
            GROUP BY bencana
            ORDER BY jumlah DESC
        """))
        return [dict(row._mapping) for row in hasil]


def ambil_daftar_dataset():
    """Ambil semua nama dataset yang pernah diimport, sekalian
    jumlah tweet-nya masing-masing. Diurutin dari yang paling
    baru diimport biar dataset terbaru muncul di atas."""
    with engine.connect() as conn:
        hasil = conn.execute(text("""
            SELECT dataset_nama, COUNT(*) as jumlah,
                   MIN(dibuat_pada) as waktu_import
            FROM deteksi_bencana
            GROUP BY dataset_nama
            ORDER BY waktu_import DESC
        """))
        return [dict(row._mapping) for row in hasil]


def ambil_tweet_dataset(nama_dataset):
    """Ambil semua tweet yang ada di satu dataset tertentu.
    Dipake pas user klik salah satu dataset di sidebar buat
    liat isi tweet-nya satu-satu."""
    with engine.connect() as conn:
        hasil = conn.execute(text("""
            SELECT id, teks, bencana, confidence, lokasi_nama, lat, lon, dibuat_pada
            FROM deteksi_bencana
            WHERE dataset_nama = :nama
            ORDER BY id
        """), {"nama": nama_dataset})
        return [dict(row._mapping) for row in hasil]


# buat tes doang.... jalanin file ini langsung kalo mau ngecek
# koneksi & fungsi-fungsi di atas jalan apa engga
if __name__ == "__main__":
    print("Setup database...")
    setup_database()

    # test simpen satu data dummy
    print("\nTes simpan data...")
    simpan_hasil(
        teks="banjir di medan",
        bencana="banjir",
        confidence=100.0,
        lokasi_nama="KOTA MEDAN",
        lat=3.65, lon=98.66667,
        dataset_nama="Tes Manual"
    )
    print("Data tersimpan.")

    # cek lagi datanya kesimpen bener apa engga
    print("\nStatistik sekarang:")
    for stat in hitung_statistik():
        print(f"  {stat['bencana']}: {stat['jumlah']}")

    print("\nDaftar dataset:")
    for ds in ambil_daftar_dataset():
        print(f"  {ds['dataset_nama']}: {ds['jumlah']} tweet")

    print("\nDatabase jalan dengan benar.")