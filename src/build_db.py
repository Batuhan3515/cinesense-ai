import sys
import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer


def veritabani_olustur():
    # 1. Temizlenmiş ve IMDb ile zenginleştirilmiş veriyi oku
    df = pd.read_csv("data/clean_movies.csv")
    df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)

    if "imdb_rating" not in df.columns:
        print("HATA: data/clean_movies.csv içinde IMDb sütunu yok.")
        print("Önce 'python src/imdb_enricher.py' komutunu çalıştırın.")
        sys.exit(1)

    metin_sutunlari = ["title", "genres_text", "director", "cast_text", "overview", "semantic_text"]
    df[metin_sutunlari] = df[metin_sutunlari].fillna("")
    df["imdb_rating"] = pd.to_numeric(df["imdb_rating"], errors="coerce").fillna(0.0)
    df["imdb_votes"] = pd.to_numeric(df["imdb_votes"], errors="coerce").fillna(0).astype(int)
    print(f"Yüklenecek film sayısı: {len(df)}")

    # 2. Çok dilli yapay zeka modelini yükle
    print("Model yükleniyor...")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    # 3. Tüm filmleri anlam vektörlerine dönüştür
    print("Filmler vektöre dönüştürülüyor (1-3 dakika sürebilir)...")
    vektorler = model.encode(
        df["semantic_text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
    )

    # 4. Kalıcı ChromaDB veritabanını sıfırdan temiz kur
    client = chromadb.PersistentClient(path="chroma_db")
    try:
        client.delete_collection(name="movies")
    except Exception:
        pass

    koleksiyon = client.create_collection(
        name="movies",
        metadata={"hnsw:space": "cosine"},
    )

    # 5. Verileri IMDb ve TMDB puanlarıyla birlikte 250'şerlik paketler halinde kaydet
    print("Vektörler ve IMDb puanları veritabanına kaydediliyor...")
    paket_boyutu = 250
    for baslangic in range(0, len(df), paket_boyutu):
        bitis = baslangic + paket_boyutu
        parca = df.iloc[baslangic:bitis]

        ids = [str(x) for x in parca["id"].tolist()]
        dokumanlar = parca["semantic_text"].tolist()
        parca_vektorleri = vektorler[baslangic:bitis].tolist()
        metadatalar = []

        for _, satir in parca.iterrows():
            tmdb_puan = float(satir["vote_average"])
            imdb_puan = float(satir["imdb_rating"])
            efektif_puan = imdb_puan if imdb_puan > 0 else tmdb_puan

            metadatalar.append({
                "title": str(satir["title"]),
                "year": int(satir["year"]),
                "vote_average": tmdb_puan,
                "vote_count": int(satir["vote_count"]),
                "imdb_rating": imdb_puan,
                "imdb_votes": int(satir["imdb_votes"]),
                "effective_rating": efektif_puan,
                "genres": str(satir["genres_text"]),
                "director": str(satir["director"]),
                "cast": str(satir["cast_text"]),
                "overview": str(satir["overview"]),
            })

        koleksiyon.add(
            ids=ids,
            embeddings=parca_vektorleri,
            documents=dokumanlar,
            metadatas=metadatalar,
        )

    print(f"\nTamamlandı! IMDb puanlı toplam film: {koleksiyon.count()}")


if __name__ == "__main__":
    veritabani_olustur()