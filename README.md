# CineSense AI

**CineSense AI**, doğal dildeki film tariflerini anlayan veya sevdiğin bir filme benzer yapımları bulan; resmi **IMDb** ve **TMDB** puanlarını birlikte sunan, filtreleme/sıralama seçenekleri ve koyu temalı web arayüzüyle çalışan bir film öneri motorudur.

**Geliştirici:** Necip Batuhan Yıldız — Bilgisayar Mühendisliği Öğrencisi (AI, Backend & Full-Stack)

---

## Ne İşe Yarar?

Klasik aramalar çoğunlukla tam başlık veya tekil anahtar kelime ister. **CineSense AI** ise *"karakter psikolojisi güçlü, karanlık ve gergin gerilim"* gibi atmosfer ve niyet içeren tarifleri veya *"The Prestige"* gibi sevdiğin bir filmi temel alarak öneri üretir.

| Özellik | Açıklama |
| :--- | :--- |
| **Anlam Tabanlı Arama** | `paraphrase-multilingual-MiniLM-L12-v2` ve kalıcı **ChromaDB** ile Türkçe/İngilizce doğal dil sorgularını eşleştirir. |
| **Özet Odaklı Vektör (`semantic_text`)** | Token sınırında film özetlerinin kesilmesini önlemek için özet öncelikli kurgulanmıştır. |
| **İki Arama Modu** | Açılışta **Tarifle Ara** ve **Benzer Film Bul** sekmeleri hazır gelir; kartlardan tek tıkla benzer filmlere geçilebilir. |
| **Kalibre Eşleşme (%)** | Ham benzerlik skorları, arayüzde daha anlaşılır bir **%XX Eşleşme** yüzdesine dönüştürülür. |
| **IMDb + TMDB Puanları** | Kartlarda resmi **IMDb** puanı (varsa) ve **TMDB** puanı ayrı rozetler halinde gösterilir. |
| **Sıralama Modları** | **Akıllı Sıralama**, **IMDb Puanına Göre** ve **Eşleşme Oranına Göre** seçenekleri sunar. |
| **Filtreler ve Çakışma Koruması** | **Min IMDb** (doğrudan IMDb puanına göre), **Min Yıl**, **Min Oy**, **Dahil Tür** ve **Hariç Tür** filtreleri bulunur; çakışan tür seçiminde son seçilen tercih baskın gelir. |
| **Sıfırlama ve Gizleme** | **Filtreleri Sıfırla**, **Aramayı Sıfırla** ve `localStorage` tabanlı **İzledim / Gizle** özellikleri sunar. |

---

## Sistem Nasıl Çalışır?

1. **Veri Hazırlama (`src/data_loader.py`):** Ham TMDB film kayıtları temizlenir ve standartlaştırılır.
2. **IMDb Eşleştirme (`src/imdb_enricher.py`):** Resmi IMDb puan ve oy verileri filmlerle birleştirilir.
3. **Vektör Veritabanı (`src/build_db.py`):** `semantic_text` metinleri gömme vektörlerine çevrilip `chroma_db/` içinde kalıcı olarak saklanır.
4. **Arama ve Skorlama (`src/search_engine.py`):** Sorgu analizi, yazım hatası toleranslı tür çözümleme (`difflib`), filtreleme, birleşik skorlama ve sayfalama (`limit` / `offset`) çalıştırılır.
5. **API ve Arayüz (`src/api.py` & `src/static/index.html`):** FastAPI uç noktaları ve Swagger dokümantasyonu (`/docs`) ile koyu temalı arayüz (`/`) sunulur.

---

## Teknoloji Yığını

* **Backend & API:** Python, FastAPI, Uvicorn
* **AI & Vektör Veritabanı:** `sentence-transformers`, ChromaDB, Pandas
* **Veri Kaynakları:** TMDB film veri seti ve resmi IMDb veri dosyaları
* **Frontend:** HTML5, CSS3, Vanilla JavaScript (`localStorage`)

---

## Kurulum ve Çalıştırma

### 1. Ortamı Hazırla

```powershell
git clone [https://github.com/Batuhan3515/cinesense-ai.git](https://github.com/Batuhan3515/cinesense-ai.git)
cd cinesense-ai
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt