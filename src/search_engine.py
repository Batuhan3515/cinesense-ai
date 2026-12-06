import chromadb
from sentence_transformers import SentenceTransformer


class CineSenseEngine:
    def __init__(self, db_path="chroma_db"):
        print("Motor başlatılıyor (model ve veritabanı yükleniyor)...")
        self.model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.client = chromadb.PersistentClient(path=db_path)
        self.koleksiyon = self.client.get_collection(name="movies")

    def _where_olustur(self, min_yil=None, min_puan=None):
        kosullar = []
        if min_yil is not None:
            kosullar.append({"year": {"$gte": min_yil}})
        if min_puan is not None:
            kosullar.append({"vote_average": {"$gte": min_puan}})

        if len(kosullar) == 1:
            return kosullar[0]
        if len(kosullar) > 1:
            return {"$and": kosullar}
        return None

    def ara(self, sorgu, limit=5, min_yil=None, min_puan=None, haric_tur=None):
        sorgu_vektoru = self.model.encode(sorgu).tolist()
        where_filtre = self._where_olustur(min_yil, min_puan)

        aday_sayisi = limit * 10 if haric_tur else limit
        ham_sonuc = self.koleksiyon.query(
            query_embeddings=[sorgu_vektoru],
            n_results=aday_sayisi,
            where=where_filtre,
        )

        sonuclar = []
        metadatalar = ham_sonuc["metadatas"][0]
        mesafeler = ham_sonuc["distances"][0]

        for meta, mesafe in zip(metadatalar, mesafeler):
            # İstenmeyen türü kesin kuralla ele (Post-filtering)
            if haric_tur and haric_tur.lower() in meta["genres"].lower():
                continue

            sonuclar.append({
                "title": meta["title"],
                "year": meta["year"],
                "rating": meta["vote_average"],
                "genres": meta["genres"],
                "director": meta["director"],
                "similarity": round(1 - mesafe, 4),
                "overview": meta["overview"],
            })

            if len(sonuclar) == limit:
                break

        return sonuclar

    def benzer_filmler(self, film_adi, limit=5):
        tum_kayitlar = self.koleksiyon.get(include=["metadatas"])
        hedef_id = None
        hedef_baslik = None

        for film_id, meta in zip(tum_kayitlar["ids"], tum_kayitlar["metadatas"]):
            if meta["title"].lower() == film_adi.lower():
                hedef_id = film_id
                hedef_baslik = meta["title"]
                break

        if not hedef_id:
            return None, []

        hedef_veri = self.koleksiyon.get(ids=[hedef_id], include=["embeddings"])
        hedef_vektor = [float(x) for x in hedef_veri["embeddings"][0]]

        ham_sonuc = self.koleksiyon.query(
            query_embeddings=[hedef_vektor],
            n_results=limit + 1,
        )

        sonuclar = []
        for film_id, meta, mesafe in zip(
            ham_sonuc["ids"][0],
            ham_sonuc["metadatas"][0],
            ham_sonuc["distances"][0],
        ):
            if film_id == hedef_id:
                continue
            sonuclar.append({
                "title": meta["title"],
                "year": meta["year"],
                "rating": meta["vote_average"],
                "genres": meta["genres"],
                "director": meta["director"],
                "similarity": round(1 - mesafe, 4),
            })

        return hedef_baslik, sonuclar[:limit]


if __name__ == "__main__":
    motor = CineSenseEngine()

    print("\n--- TEST 1: Türkçe Hibrit Arama (Aksiyon Hariç, Puan >= 7.0) ---")
    sorgu = "karakter psikolojisi güçlü, karanlık ve gergin gerilim"
    for i, film in enumerate(motor.ara(sorgu, limit=5, min_puan=7.0, haric_tur="Action"), 1):
        print(f"{i}. {film['title']} ({film['year']}) | Puan: {film['rating']} | Skor: {film['similarity']}")
        print(f"   Tür: {film['genres']} | Yönetmen: {film['director']}")

    print("\n--- TEST 2: 'The Prestige' Filmine En Yakın Filmler ---")
    baslik, benzerler = motor.benzer_filmler("The Prestige", limit=5)
    if baslik:
        for i, film in enumerate(benzerler, 1):
            print(f"{i}. {film['title']} ({film['year']}) | Puan: {film['rating']} | Skor: {film['similarity']}")
            print(f"   Tür: {film['genres']} | Yönetmen: {film['director']}")