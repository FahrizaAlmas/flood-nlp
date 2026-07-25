"""
buat_heatmap_html.py
====================
Ubah data koordinat jadi file HTML heatmap yang bisa dibuka di browser.
Pake Leaflet.js + plugin heatmap.
"""

import json

# baca data titik yang udah kita proses tadi
with open("../../data/processed/data_heatmap.json", "r", encoding="utf-8") as f:
    titik = json.load(f)

print(f"Total titik: {len(titik)}")

# ubah jadi format [lat, lon, intensitas] buat Leaflet
# intensitas kita set 1 per titik, nanti numpuk sendiri kalo lokasinya sama
titik_js = [[t["lat"], t["lon"], 0.5] for t in titik]

# hitung sebaran buat ditampilin di peta
from collections import Counter
sebaran = Counter(t["bencana"] for t in titik)
sebaran_teks = " | ".join(f"{k}: {v}" for k, v in sebaran.most_common())

# ini template HTML-nya, koordinat titik disisipin ke dalam
html = f"""<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="utf-8">
    <title>Heatmap Bencana Indonesia</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
    <style>
        body {{ margin: 0; font-family: sans-serif; }}
        #map {{ height: 100vh; width: 100%; }}
        .info-box {{
            position: absolute; top: 10px; right: 10px; z-index: 1000;
            background: white; padding: 15px; border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.3); max-width: 300px;
        }}
        .info-box h3 {{ margin: 0 0 8px 0; font-size: 16px; }}
        .info-box p {{ margin: 4px 0; font-size: 13px; color: #555; }}
    </style>
</head>
<body>
    <div id="map"></div>
    <div class="info-box">
        <h3>Heatmap Bencana Alam Indonesia</h3>
        <p>Deteksi dari {len(titik)} titik lokasi tweet</p>
        <p>{sebaran_teks}</p>
        <p style="color:#888; font-size:11px;">Bi-LSTM + Gazetteer Matching</p>
    </div>

    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <script src="https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js"></script>
    <script>
        // bikin peta, fokus ke tengah Indonesia
        var map = L.map('map', {{
            minZoom: 5,
            maxZoom: 9
        }}).setView([-2.5, 118], 5);

        // kasih layer peta dari OpenStreetMap
        L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
            attribution: '© OpenStreetMap',
            maxZoom: 18
        }}).addTo(map);

        // data titik bencananya
        var titikBencana = {json.dumps(titik_js)};

        // bikin heatmap-nya
        L.heatLayer(titikBencana, {{
            radius: 25,
            blur: 20,
            minOpacity: 0.3,
            maxZoom: 8,
            max: 3.0,
            gradient: {{0.2: '#2b83ba', 0.4: '#abdda4', 0.6: '#ffffbf', 0.8: '#fdae61', 1.0: '#d7191c'}}
        }}).addTo(map);
    </script>
</body>
</html>"""

# simpen ke folder frontend
import os
os.makedirs("../../frontend", exist_ok=True)
with open("../../frontend/heatmap.html", "w", encoding="utf-8") as f:
    f.write(html)

print("Tersimpan: frontend/heatmap.html")
print("Buka file itu di browser buat liat heatmap-nya!")