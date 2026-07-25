// main.go
// Gateway penghubung frontend <-> Python NLP <-> PostgreSQL.
// Frontend manggil sini, sini yang koordinir semuanya.

package main

import (
	"bytes"
	"database/sql"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"

	"github.com/gorilla/mux"
	_ "github.com/lib/pq"
)

// alamat service lain
var (
	nlpURL = getEnv("NLP_URL", "http://localhost:8000")
	dbURL  = getEnv("DB_URL", "postgresql://postgres:flood123@localhost:5432/flood_db?sslmode=disable")
)

func getEnv(key, fallback string) string {
	if val := os.Getenv(key); val != "" {
		return val
	}
	return fallback
}

var db *sql.DB

// bentuk data yang dikirim frontend pas minta prediksi
type PrediksiRequest struct {
	Teks string `json:"teks"`
}

// bentuk hasil dari Python NLP
type Lokasi struct {
	Nama string  `json:"nama"`
	Lat  float64 `json:"lat"`
	Lon  float64 `json:"lon"`
}

type HasilNLP struct {
	Teks       string   `json:"teks"`
	Bencana    string   `json:"bencana"`
	Confidence float64  `json:"confidence"`
	Lokasi     []Lokasi `json:"lokasi"`
}

// cek gateway hidup
func health(w http.ResponseWriter, r *http.Request) {
	json.NewEncoder(w).Encode(map[string]string{
		"status": "ok",
		"pesan":  "Golang gateway jalan",
	})
}

// terima teks dari frontend, teruskan ke Python, simpan ke DB
// deteksi manual (satu tweet) ditandai dataset_nama = "Deteksi Manual"
func prediksi(w http.ResponseWriter, r *http.Request) {
	var req PrediksiRequest
	json.NewDecoder(r.Body).Decode(&req)

	body, _ := json.Marshal(req)
	resp, err := http.Post(nlpURL+"/prediksi", "application/json", bytes.NewBuffer(body))
	if err != nil {
		http.Error(w, "Gagal panggil NLP service: "+err.Error(), 500)
		return
	}
	defer resp.Body.Close()

	var hasil HasilNLP
	json.NewDecoder(resp.Body).Decode(&hasil)

	for _, lok := range hasil.Lokasi {
		_, err := db.Exec(`
			INSERT INTO deteksi_bencana
				(teks, bencana, confidence, lokasi_nama, lat, lon, geom, dataset_nama)
			VALUES ($1, $2, $3, $4, $5, $6,
				ST_SetSRID(ST_MakePoint($6, $5), 4326)::geography, $7)
		`, hasil.Teks, hasil.Bencana, hasil.Confidence, lok.Nama, lok.Lat, lok.Lon, "Deteksi Manual")
		if err != nil {
			log.Println("Gagal simpan:", err)
		}
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(hasil)
}

// ambil semua titik buat heatmap
func heatmap(w http.ResponseWriter, r *http.Request) {
	rows, err := db.Query(`SELECT bencana, lokasi_nama, lat, lon FROM deteksi_bencana`)
	if err != nil {
		http.Error(w, err.Error(), 500)
		return
	}
	defer rows.Close()

	var titik []map[string]interface{}
	for rows.Next() {
		var bencana, nama string
		var lat, lon float64
		rows.Scan(&bencana, &nama, &lat, &lon)
		titik = append(titik, map[string]interface{}{
			"bencana": bencana,
			"lokasi":  nama,
			"lat":     lat,
			"lon":     lon,
		})
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(titik)
}

// ambil sebaran bencana
func statistik(w http.ResponseWriter, r *http.Request) {
	rows, err := db.Query(`
		SELECT bencana, COUNT(*) as jumlah
		FROM deteksi_bencana
		GROUP BY bencana ORDER BY jumlah DESC
	`)
	if err != nil {
		http.Error(w, err.Error(), 500)
		return
	}
	defer rows.Close()

	hasil := make(map[string]int)
	for rows.Next() {
		var bencana string
		var jumlah int
		rows.Scan(&bencana, &jumlah)
		hasil[bencana] = jumlah
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(hasil)
}

// hapus semua data buat reset dashboard
func resetData(w http.ResponseWriter, r *http.Request) {
	_, err := db.Exec(`DELETE FROM deteksi_bencana`)
	if err != nil {
		http.Error(w, "Gagal reset: "+err.Error(), 500)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{
		"status": "ok",
		"pesan":  "Semua data berhasil dihapus",
	})
}

// ambil daftar semua dataset beserta jumlah tweet-nya
func daftarDataset(w http.ResponseWriter, r *http.Request) {
	rows, err := db.Query(`
		SELECT dataset_nama, COUNT(*) as jumlah, MIN(dibuat_pada) as waktu_import
		FROM deteksi_bencana
		GROUP BY dataset_nama
		ORDER BY waktu_import DESC
	`)
	if err != nil {
		http.Error(w, err.Error(), 500)
		return
	}
	defer rows.Close()

	var daftar []map[string]interface{}
	for rows.Next() {
		var nama string
		var jumlah int
		var waktu interface{}
		rows.Scan(&nama, &jumlah, &waktu)
		daftar = append(daftar, map[string]interface{}{
			"nama":   nama,
			"jumlah": jumlah,
		})
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(daftar)
}

// ambil semua tweet dalam satu dataset tertentu
func tweetDataset(w http.ResponseWriter, r *http.Request) {
	vars := mux.Vars(r)
	nama := vars["nama"]

	rows, err := db.Query(`
		SELECT id, teks, bencana, confidence, lokasi_nama, lat, lon
		FROM deteksi_bencana
		WHERE dataset_nama = $1
		ORDER BY id
	`, nama)
	if err != nil {
		http.Error(w, err.Error(), 500)
		return
	}
	defer rows.Close()

	var tweets []map[string]interface{}
	for rows.Next() {
		var id int
		var teks, bencana, lokasiNama string
		var confidence, lat, lon float64
		rows.Scan(&id, &teks, &bencana, &confidence, &lokasiNama, &lat, &lon)
		tweets = append(tweets, map[string]interface{}{
			"id":          id,
			"teks":        teks,
			"bencana":     bencana,
			"confidence":  confidence,
			"lokasi_nama": lokasiNama,
			"lat":         lat,
			"lon":         lon,
		})
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(tweets)
}

// hapus satu dataset spesifik sama seluruh tweet di dalamnya
func hapusDataset(w http.ResponseWriter, r *http.Request) {
	vars := mux.Vars(r)
	nama := vars["nama"]

	_, err := db.Exec(`DELETE FROM deteksi_bencana WHERE dataset_nama = $1`, nama)
	if err != nil {
		http.Error(w, "Gagal hapus dataset: "+err.Error(), 500)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{
		"status": "ok",
		"pesan":  "Dataset '" + nama + "' berhasil dihapus",
	})
}

// biar frontend beda port boleh manggil (CORS)
func corsMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
		if r.Method == "OPTIONS" {
			w.WriteHeader(200)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func main() {
	var err error
	db, err = sql.Open("postgres", dbURL)
	if err != nil {
		log.Fatal("Gagal konek database:", err)
	}
	defer db.Close()

	if err = db.Ping(); err != nil {
		log.Fatal("Database ga bisa dihubungi:", err)
	}
	fmt.Println("Terhubung ke database.")

	r := mux.NewRouter()
	r.HandleFunc("/api/health", health).Methods("GET")
	r.HandleFunc("/api/prediksi", prediksi).Methods("POST")
	r.HandleFunc("/api/heatmap", heatmap).Methods("GET")
	r.HandleFunc("/api/statistik", statistik).Methods("GET")
	r.HandleFunc("/api/reset", resetData).Methods("DELETE")
	r.HandleFunc("/api/datasets", daftarDataset).Methods("GET")
	r.HandleFunc("/api/dataset/{nama}/tweets", tweetDataset).Methods("GET")
	r.HandleFunc("/api/dataset/{nama}", hapusDataset).Methods("DELETE")

	handler := corsMiddleware(r)

	fmt.Println("Gateway jalan di http://localhost:8080")
	log.Fatal(http.ListenAndServe(":8080", handler))
}
