import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer


def veritabani_olustur():
    # 1. Temizlenmiş film verisini oku ve olası tekrarları temizle
    df = pd.read_csv("data/clean_movies.csv")
    df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)

    # Boş kalabilecek metin sütunlarını güvenli hale getir (NaN -> "")
    metin_sutunlari = ["title", "genres_text", "director", "cast_text", "overview", "semantic_text"]
    df[metin_sutunlari] = df[metin_sutunlari].fillna("")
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

    # 4. Kalıcı ChromaDB veritabanını başlat (chroma_db klasöründe saklanır)
    client = chromadb.PersistentClient(path="chroma_db")

    # Önceden oluşturulmuşsa silip sıfırdan temiz kur
    try:
        client.delete_collection(name="movies")
    except Exception:
        pass

    koleksiyon = client.create_collection(
        name="movies",
        metadata={"hnsw:space": "cosine"},
    )

    # 5. Verileri 250'şerlik paketler (batch) halinde veritabanına kaydet
    print("Vektörler veritabanına kaydediliyor...")
    paket_boyutu = 250
    for baslangic in range(0, len(df), paket_boyutu):
        bitis = baslangic + paket_boyutu
        parca = df.iloc[baslangic:bitis]

        ids = [str(x) for x in parca["id"].tolist()]
        dokumanlar = parca["semantic_text"].tolist()
        parca_vektorleri = vektorler[baslangic:bitis].tolist()
        metadatalar = [
            {
                "title": str(satir["title"]),
                "year": int(satir["year"]),
                "vote_average": float(satir["vote_average"]),
                "vote_count": int(satir["vote_count"]),
                "genres": str(satir["genres_text"]),
                "director": str(satir["director"]),
                "cast": str(satir["cast_text"]),
                "overview": str(satir["overview"]),
            }
            for _, satir in parca.iterrows()
        ]

        koleksiyon.add(
            ids=ids,
            embeddings=parca_vektorleri,
            documents=dokumanlar,
            metadatas=metadatalar,
        )

    print(f"\nTamamlandı! Veritabanındaki toplam film: {koleksiyon.count()}")
if __name__ == "__main__":
    veritabani_olustur()